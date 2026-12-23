"""Unified FastAPI server manager routing requests to idle GPU workers.

Architecture:
    Gradio frontend -> this manager -> one idle registered worker

Workers self-register and heartbeat over HTTP.  The manager health-polls each
worker and keeps an in-process reservation per worker, so adding more replicas
(same host or other containers/hosts) requires no frontend change.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import requests
import uvicorn
from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse

from app import config
from app.common.net_utils import get_ip
from app.common.worker_pool import WorkerRegistry, WorkerUnavailable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("server_manager")

REGISTRY = WorkerRegistry(
    health_interval=config.PINAL_WORKER_HEALTH_INTERVAL,
    health_timeout=config.PINAL_WORKER_HEALTH_TIMEOUT,
    ttl=config.PINAL_WORKER_TTL,
)

SERVICE_PATHS = {
    "design": "/design",
    "SequenceDesign": "/SequenceDesign",
}
SERVICE_CACHE_DIRS = {
    "design": config.PINAL_SERVER_DIR / "cache",
    "SequenceDesign": config.SAPROT_SERVER_DIR / "cache",
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    REGISTRY.start()
    try:
        yield
    finally:
        REGISTRY.stop()


app = FastAPI(title="Denovo-Pinal Server Manager", lifespan=lifespan)


def _timestamp() -> str:
    tz = timezone(timedelta(hours=8))
    return datetime.now(tz).strftime("%dD_%mM_%YY_%Hh_%Mm_%Ss")


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)[:80]


def _save_payload(service: str, worker_id: str, payload: Any) -> str:
    cache_dir = SERVICE_CACHE_DIRS[service]
    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp = _timestamp()
    safe_worker = _safe_name(worker_id)
    file_path = cache_dir / f"{stamp}-{safe_worker}.json"
    if file_path.exists():
        file_path = cache_dir / f"{stamp}-{safe_worker}-{uuid4().hex[:8]}.json"
    with file_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return str(file_path)


def _dispatch(service: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Reserve an idle worker, forward one request, and persist its result."""
    wait_timeout = max(0.0, config.PINAL_WORKER_WAIT_TIMEOUT)
    request_timeout = max(1.0, config.PINAL_WORKER_REQUEST_TIMEOUT)
    connect_timeout = max(0.2, config.PINAL_WORKER_CONNECT_TIMEOUT)
    deadline = time.monotonic() + wait_timeout
    last_error = "No idle worker available"

    for attempt in range(3):
        remaining = max(0.0, deadline - time.monotonic())
        try:
            record = REGISTRY.acquire(service, timeout=remaining)
        except WorkerUnavailable as exc:
            return {"error": str(exc)}

        url = f"{record.url}{SERVICE_PATHS[service]}"
        forwarded = dict(params)
        forwarded.setdefault(
            "manager_ip_port", f"{get_ip()}:{config.MANAGER_PORT}"
        )

        try:
            response = requests.get(
                url,
                params=forwarded,
                timeout=(connect_timeout, request_timeout),
            )
        except requests.exceptions.ReadTimeout as exc:
            logger.error(
                "Read timeout from worker %s (attempt %d): %s",
                record.worker_id,
                attempt + 1,
                exc,
            )
            # The worker may still be computing; leave state to health polling
            # and do not immediately dispatch another request to it.
            REGISTRY.mark_unhealthy(record.worker_id, f"read timeout: {exc}")
            return {"error": f"Worker {record.worker_id} timed out"}
        except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError) as exc:
            logger.warning(
                "Worker %s unreachable (attempt %d): %s",
                record.worker_id,
                attempt + 1,
                exc,
            )
            REGISTRY.mark_unhealthy(record.worker_id, str(exc))
            last_error = f"Worker {record.worker_id} unreachable: {exc}"
            continue
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Unexpected error calling worker %s: %s\n%s",
                record.worker_id,
                exc,
                traceback.format_exc(),
            )
            REGISTRY.release(record.worker_id, state="idle")
            return {"error": str(exc)}

        if response.status_code == 409:
            logger.info(
                "Worker %s reported busy (attempt %d); retrying another worker",
                record.worker_id,
                attempt + 1,
            )
            REGISTRY.release(record.worker_id, state="busy")
            last_error = f"Worker {record.worker_id} busy"
            time.sleep(0.05)
            continue

        if response.status_code >= 400:
            detail = response.text[:500]
            logger.error(
                "Worker %s returned HTTP %d: %s",
                record.worker_id,
                response.status_code,
                detail,
            )
            REGISTRY.release(record.worker_id, state="idle")
            if response.status_code >= 500:
                REGISTRY.mark_unhealthy(
                    record.worker_id, f"HTTP {response.status_code}: {detail}"
                )
            return {
                "error": f"Worker {record.worker_id} failed "
                f"(HTTP {response.status_code}): {detail}"
            }

        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Worker %s returned invalid JSON: %s", record.worker_id, exc
            )
            REGISTRY.mark_unhealthy(record.worker_id, f"invalid JSON: {exc}")
            return {"error": f"Worker {record.worker_id} returned invalid JSON"}

        REGISTRY.release(record.worker_id, state="idle")

        if not isinstance(data, dict):
            return {"error": f"Worker {record.worker_id} returned invalid response"}
        if "error" in data:
            logger.warning(
                "Worker %s reported task error: %s",
                record.worker_id,
                data["error"],
            )
            return {"error": data["error"]}
        if "payload" in data:
            file_path = _save_payload(service, record.worker_id, data["payload"])
            logger.info(
                "Saved %s result from worker %s to %s",
                service,
                record.worker_id,
                file_path,
            )
            return {"file_path": file_path, "worker": record.worker_id}
        if "file_path" in data:
            # Backward compatibility with workers that still write a local file.
            return data
        return {"error": f"Worker {record.worker_id} returned no payload"}

    return {"error": last_error}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/workers")
def workers_status():
    """Operational endpoint: show registered workers, health, and busy state."""
    return REGISTRY.snapshot()


@app.post("/workers/register")
def register_worker(payload: Dict[str, Any] = Body(...)):
    try:
        record = REGISTRY.register(payload)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    return {
        "status": "ok",
        "worker_id": record.worker_id,
        "heartbeat_interval": config.PINAL_WORKER_HEARTBEAT_INTERVAL,
        "health_interval": config.PINAL_WORKER_HEALTH_INTERVAL,
    }


@app.get("/design")
def design(input: str, designed_num: int):
    """Forward a Pinal de novo protein design request to an idle worker."""
    try:
        return _dispatch("design", {"input": input, "designed_num": designed_num})
    except Exception as exc:  # noqa: BLE001
        logger.error("design dispatch failed: %s\n%s", exc, traceback.format_exc())
        return {"error": str(exc)}


@app.get("/SequenceDesign")
def sequence_design(
    input: str,
    amino_acid_seq: str,
    foldseek_seq: str,
    designed_num: int,
    sample_temperature: float,
    saprot_type: str = "SaProt-T",
):
    """Forward a SaProt-T/SaProt-O sequence design request to an idle worker."""
    try:
        return _dispatch(
            "SequenceDesign",
            {
                "input": input,
                "amino_acid_seq": amino_acid_seq,
                "foldseek_seq": foldseek_seq,
                "designed_num": designed_num,
                "sample_temperature": sample_temperature,
                "saprot_type": saprot_type,
            },
        )
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "SequenceDesign dispatch failed: %s\n%s", exc, traceback.format_exc()
        )
        return {"error": str(exc)}


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=config.MANAGER_HOST,
        port=config.MANAGER_PORT,
    )
