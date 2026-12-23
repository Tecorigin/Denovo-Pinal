"""GPU inference worker serving Pinal de novo protein design requests."""

import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import config  # noqa: E402, F401 - load app/.env before model imports

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.common.design_service import PinalService
from app.common.evaluate_utils import ProTrekEvaluator
from app.common.net_utils import find_free_port, get_ip
from app.common.worker_runtime import WorkerRegistrar, WorkerRuntime
from utils.design_utils import logger

app = FastAPI(title="Pinal Design Worker")


def _resolve_port(explicit_port: int, start_port: int) -> int:
    if explicit_port > 0:
        return explicit_port
    return find_free_port(start_port)


PORT = _resolve_port(config.PINAL_WORKER_PORT, config.PINAL_WORKER_START_PORT)
ADVERTISE_HOST = config.PINAL_WORKER_ADVERTISE_HOST or get_ip()
BIND_HOST = config.PINAL_WORKER_HOST

runtime = WorkerRuntime(
    service="design",
    host=ADVERTISE_HOST,
    port=PORT,
)
registrar = WorkerRegistrar(
    runtime,
    config.PINAL_WORKER_MANAGER_URL,
    interval=config.PINAL_WORKER_HEARTBEAT_INTERVAL,
)

pinal_service = PinalService()
protrek_evaluator = ProTrekEvaluator()


@app.get("/health")
def health():
    return runtime.snapshot()


@app.get("/design")
def design(input: str, designed_num: int, manager_ip_port: str = ""):
    task = f"design:{input[:48]}"
    if not runtime.try_begin_task(task):
        return JSONResponse(
            status_code=409,
            content={"error": f"Worker {runtime.worker_id} is busy"},
        )

    success = False
    error = None
    try:
        results = pinal_service.design(input, designed_num)
        for item in results:
            item["protrek_score"] = protrek_evaluator.score(item["sequence"], input)

        payload = list(results) + [{"input": input}]
        success = True
        return {"payload": payload, "worker_id": runtime.worker_id}
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
        logger.error(f"Design error: {exc}\n{traceback.format_exc()}")
        return {"error": error}
    finally:
        runtime.finish_task(success=success, error=error)


if __name__ == "__main__":
    logger.info(
        "Starting Pinal Design Worker id=%s at %s (bind %s:%s, devices=%s)",
        runtime.worker_id,
        runtime.url,
        BIND_HOST,
        PORT,
        runtime.devices,
    )

    pinal_service.load()
    protrek_evaluator.load()
    runtime.mark_ready()
    registrar.start()

    uvicorn.run(app, host=BIND_HOST, port=PORT)
