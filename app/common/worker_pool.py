"""Manager-side worker registry and atomic dispatcher.

Workers announce themselves through ``POST /workers/register``.  The manager
health-polls each registered worker's ``/health`` endpoint and keeps a single
in-process reservation flag per worker so concurrent requests cannot be sent to
the same replica.  The protocol is deliberately HTTP-only so workers can later
move to separate containers/hosts with no manager API change.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger("worker_pool")

VALID_SERVICES = {"design", "SequenceDesign"}


class WorkerUnavailable(RuntimeError):
    """Raised when no healthy/idle worker can serve a request in time."""


@dataclass
class WorkerRecord:
    worker_id: str
    service: str
    url: str
    hostname: str = ""
    pid: Optional[int] = None
    devices: str = ""
    state: str = "unknown"
    model_loaded: bool = False
    healthy: bool = False
    reserved: bool = False
    current_task: Optional[str] = None
    served: int = 0
    failed: int = 0
    last_error: str = ""
    registered_at: float = field(default_factory=time.time)
    last_register: float = field(default_factory=time.time)
    last_ok: float = 0.0
    last_seen: Optional[float] = None
    last_assigned: float = 0.0

    def public_snapshot(self) -> Dict[str, Any]:
        now = time.time()
        return {
            "worker_id": self.worker_id,
            "service": self.service,
            "url": self.url,
            "hostname": self.hostname,
            "pid": self.pid,
            "devices": self.devices,
            "state": self.state,
            "model_loaded": self.model_loaded,
            "healthy": self.healthy,
            "reserved": self.reserved,
            "current_task": self.current_task,
            "served": self.served,
            "failed": self.failed,
            "last_error": self.last_error,
            "registered_at": self.registered_at,
            "last_register_age_s": round(now - self.last_register, 3),
            "last_ok_age_s": round(now - self.last_ok, 3) if self.last_ok else None,
            "last_assigned_age_s": (
                round(now - self.last_assigned, 3) if self.last_assigned else None
            ),
        }


class WorkerRegistry:
    """Thread-safe registry with health probing and per-worker reservations."""

    def __init__(
        self,
        *,
        health_interval: float = 2.0,
        health_timeout: float = 1.5,
        ttl: float = 15.0,
        probe_workers: int = 16,
    ) -> None:
        self.health_interval = max(0.5, float(health_interval))
        self.health_timeout = max(0.2, float(health_timeout))
        self.ttl = max(self.health_interval * 2, float(ttl))
        self.probe_workers = max(1, int(probe_workers))
        self._cond = threading.Condition(threading.RLock())
        self._workers: Dict[str, WorkerRecord] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._probe_loop,
            name="worker-registry-health",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------ registration
    def register(self, payload: Dict[str, Any]) -> WorkerRecord:
        if not isinstance(payload, dict):
            raise ValueError("register payload must be a JSON object")

        worker_id = str(payload.get("worker_id") or "").strip()
        service = str(payload.get("service") or "").strip()
        url = str(payload.get("url") or "").strip().rstrip("/")
        if not worker_id:
            raise ValueError("worker_id is required")
        if service not in VALID_SERVICES:
            raise ValueError(f"service must be one of {sorted(VALID_SERVICES)}")
        if not url.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")

        now = time.time()
        with self._cond:
            # A restarted worker may reuse the same URL under a new id.
            duplicates = [
                wid
                for wid, rec in self._workers.items()
                if rec.url == url and wid != worker_id
            ]
            for wid in duplicates:
                self._workers.pop(wid, None)
                logger.info("Replaced worker %s at %s", wid, url)

            record = self._workers.get(worker_id)
            if record is None:
                record = WorkerRecord(
                    worker_id=worker_id,
                    service=service,
                    url=url,
                    hostname=str(payload.get("hostname") or ""),
                    pid=payload.get("pid"),
                    devices=str(payload.get("devices") or ""),
                    state=str(payload.get("state") or "loading"),
                )
                self._workers[worker_id] = record
                logger.info(
                    "Registered worker %s service=%s url=%s devices=%s",
                    worker_id,
                    service,
                    url,
                    record.devices,
                )
            else:
                # Refresh metadata from the heartbeat, but never clear the
                # manager's reservation while a request is in flight.
                record.service = service
                record.url = url
                record.hostname = str(payload.get("hostname") or record.hostname)
                record.pid = payload.get("pid", record.pid)
                record.devices = str(payload.get("devices") or record.devices)
                record.last_register = now
                if not record.reserved:
                    record.state = str(payload.get("state") or record.state)
                if bool(payload.get("model_loaded")):
                    record.model_loaded = True
                if payload.get("current_task") is not None:
                    record.current_task = payload.get("current_task")
                if payload.get("served") is not None:
                    record.served = int(payload.get("served") or 0)
                if payload.get("failed") is not None:
                    record.failed = int(payload.get("failed") or 0)
                if record.healthy:
                    self._cond.notify_all()
            return record

    # ------------------------------------------------------------------ health probes
    def _probe_loop(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                records = [
                    (rec.worker_id, rec.url)
                    for rec in self._workers.values()
                ]
            if records:
                max_workers = min(self.probe_workers, len(records))
                with ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="worker-probe"
                ) as pool:
                    future_map = {
                        pool.submit(self._probe, url): worker_id
                        for worker_id, url in records
                    }
                    for future, worker_id in future_map.items():
                        try:
                            ok, result = future.result()
                        except Exception as exc:  # noqa: BLE001
                            ok, result = False, str(exc)
                        self._apply_probe(worker_id, ok, result)
            self._stop.wait(self.health_interval)

    def _probe(self, url: str):
        response = requests.get(
            f"{url}/health",
            timeout=self.health_timeout,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("health response is not a JSON object")
        return True, data

    def _apply_probe(self, worker_id: str, ok: bool, result: Any) -> None:
        now = time.time()
        with self._cond:
            record = self._workers.get(worker_id)
            if record is None:
                return
            if ok:
                record.last_ok = now
                record.last_seen = now
                record.healthy = True
                record.last_error = ""
                for key in (
                    "state",
                    "model_loaded",
                    "current_task",
                    "served",
                    "failed",
                    "last_error",
                    "devices",
                    "hostname",
                    "pid",
                ):
                    if key in result:
                        setattr(record, key, result[key])
                self._cond.notify_all()
                return
            record.last_error = str(result)
            if now - record.last_ok >= self.ttl:
                if record.healthy:
                    logger.warning(
                        "Worker %s marked unhealthy: %s", worker_id, result
                    )
                record.healthy = False
                self._cond.notify_all()

    # ------------------------------------------------------------------ reservation / dispatch
    def acquire(self, service: str, timeout: float) -> WorkerRecord:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while True:
                service_records = [
                    rec for rec in self._workers.values() if rec.service == service
                ]
                if not service_records:
                    raise WorkerUnavailable(
                        f"No worker registered for service '{service}'"
                    )

                available = [
                    rec
                    for rec in service_records
                    if rec.healthy and not rec.reserved and rec.state == "idle"
                ]
                if available:
                    record = min(
                        available,
                        key=lambda rec: (rec.last_assigned, rec.worker_id),
                    )
                    record.reserved = True
                    record.last_assigned = time.time()
                    return record

                if not any(rec.healthy for rec in service_records):
                    raise WorkerUnavailable(
                        f"No healthy worker available for service '{service}'"
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkerUnavailable(
                        f"All workers busy for service '{service}' "
                        f"(waiters timed out after {timeout:.1f}s)"
                    )
                self._cond.wait(timeout=min(remaining, 1.0))

    def release(self, worker_id: str, state: Optional[str] = None) -> None:
        with self._cond:
            record = self._workers.get(worker_id)
            if record is None:
                return
            record.reserved = False
            if state is not None:
                record.state = state
            self._cond.notify_all()

    def mark_unhealthy(self, worker_id: str, error: str) -> None:
        with self._cond:
            record = self._workers.get(worker_id)
            if record is None:
                return
            record.reserved = False
            record.healthy = False
            record.last_error = error
            self._cond.notify_all()

    # ------------------------------------------------------------------ status
    def snapshot(self) -> Dict[str, Any]:
        with self._cond:
            workers = [
                rec.public_snapshot()
                for rec in sorted(
                    self._workers.values(),
                    key=lambda rec: (rec.service, rec.worker_id),
                )
            ]
        counts = {
            "total": len(workers),
            "healthy": sum(1 for w in workers if w["healthy"]),
            "idle": sum(
                1
                for w in workers
                if w["healthy"] and not w["reserved"] and w["state"] == "idle"
            ),
            "busy": sum(
                1 for w in workers if w["reserved"] or w["state"] == "busy"
            ),
        }
        return {"workers": workers, "counts": counts}
