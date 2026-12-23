"""Worker-side runtime utilities: state tracking, health snapshots, manager registration.

Each inference worker owns one model replica and serves one request at a time.
``WorkerRuntime`` keeps that invariant with a non-blocking task lock and
publishes a snapshot through ``/health``.  ``WorkerRegistrar`` periodically
posts that snapshot to the central manager so workers can later be placed in
other containers or on other hosts without changing the manager protocol.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger("worker_runtime")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class WorkerRuntime:
    """Tracks one worker's readiness/busy state and serves ``/health`` info."""

    def __init__(
        self,
        *,
        service: str,
        host: str,
        port: int,
        worker_id: Optional[str] = None,
        devices: Optional[str] = None,
    ) -> None:
        self.service = service
        self.host = host
        self.port = int(port)
        self.worker_id = (
            worker_id
            or os.environ.get("PINAL_WORKER_ID", "").strip()
            or f"{socket.gethostname()}-{service}-{self.port}"
        )
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        if devices is None:
            devices = (
                os.environ.get("SDAA_VISIBLE_DEVICES")
                or os.environ.get("CUDA_VISIBLE_DEVICES")
                or ""
            )
        self.devices = devices
        self.url = f"http://{host}:{self.port}"
        self.started_at = utc_now_iso()
        self.state = "loading"
        self.model_loaded = False
        self.current_task: Optional[str] = None
        self.served = 0
        self.failed = 0
        self.last_error: Optional[str] = None
        self._lock = threading.RLock()
        self._task_lock = threading.Lock()

    def mark_ready(self) -> None:
        with self._lock:
            self.state = "idle"
            self.model_loaded = True
            self.current_task = None

    def try_begin_task(self, task: Optional[str] = None) -> bool:
        """Reserve the worker for one task. Returns False if busy or loading."""
        if not self._task_lock.acquire(blocking=False):
            return False
        with self._lock:
            if self.state != "idle":
                self._task_lock.release()
                return False
            self.state = "busy"
            self.current_task = task
            self.last_error = None
        return True

    def finish_task(self, *, success: bool, error: Optional[str] = None) -> None:
        with self._lock:
            if success:
                self.served += 1
                self.last_error = None
            else:
                self.failed += 1
                self.last_error = error
            self.current_task = None
            self.state = "idle"
        try:
            self._task_lock.release()
        except RuntimeError:
            pass

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "worker_id": self.worker_id,
                "service": self.service,
                "url": self.url,
                "hostname": self.hostname,
                "pid": self.pid,
                "devices": self.devices,
                "state": self.state,
                "model_loaded": self.model_loaded,
                "current_task": self.current_task,
                "served": self.served,
                "failed": self.failed,
                "last_error": self.last_error,
                "started_at": self.started_at,
                "updated_at": utc_now_iso(),
            }


class WorkerRegistrar:
    """Periodically registers/heartbeats this worker with the central manager."""

    def __init__(
        self,
        runtime: WorkerRuntime,
        manager_url: str,
        interval: float = 5.0,
        timeout: float = 3.0,
    ) -> None:
        self.runtime = runtime
        self.manager_url = manager_url.rstrip("/") if manager_url else ""
        self.interval = max(0.5, float(interval))
        self.timeout = float(timeout)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_warn = 0.0

    def start(self) -> None:
        if not self.manager_url:
            logger.warning(
                "Worker %s has no manager URL; registration disabled.",
                self.runtime.worker_id,
            )
            return
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop,
            name=f"worker-registrar-{self.runtime.worker_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        endpoint = f"{self.manager_url}/workers/register"
        while not self._stop.is_set():
            try:
                response = requests.post(
                    endpoint,
                    json=self.runtime.snapshot(),
                    timeout=self.timeout,
                )
                response.raise_for_status()
            except Exception as exc:  # noqa: BLE001 - heartbeat must never kill worker
                now = time.monotonic()
                if now - self._last_warn >= 30.0:
                    logger.warning(
                        "Failed to register worker with %s: %s", endpoint, exc
                    )
                    self._last_warn = now
            self._stop.wait(self.interval)
