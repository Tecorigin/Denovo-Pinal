"""GPU inference worker serving SaProt-T and SaProt-O sequence design requests."""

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

from app.common.design_service import SaProtService
from app.common.net_utils import find_free_port, get_ip
from app.common.worker_runtime import WorkerRegistrar, WorkerRuntime
from utils.design_utils import logger

app = FastAPI(title="SaProt Sequence Design Worker")


def _resolve_port(explicit_port: int, start_port: int) -> int:
    if explicit_port > 0:
        return explicit_port
    return find_free_port(start_port)


PORT = _resolve_port(config.SAPROT_WORKER_PORT, config.SAPROT_WORKER_START_PORT)
ADVERTISE_HOST = config.PINAL_WORKER_ADVERTISE_HOST or get_ip()
BIND_HOST = config.PINAL_WORKER_HOST

runtime = WorkerRuntime(
    service="SequenceDesign",
    host=ADVERTISE_HOST,
    port=PORT,
)
registrar = WorkerRegistrar(
    runtime,
    config.SAPROT_WORKER_MANAGER_URL,
    interval=config.PINAL_WORKER_HEARTBEAT_INTERVAL,
)

saprot_service = SaProtService()


@app.get("/health")
def health():
    return runtime.snapshot()


@app.get("/SequenceDesign")
def sequence_design(
    input: str,
    amino_acid_seq: str,
    foldseek_seq: str,
    designed_num: int,
    sample_temperature: float,
    saprot_type: str = "SaProt-T",
    manager_ip_port: str = "",
):
    task = f"SequenceDesign:{input[:48]}"
    if not runtime.try_begin_task(task):
        return JSONResponse(
            status_code=409,
            content={"error": f"Worker {runtime.worker_id} is busy"},
        )

    success = False
    error = None
    try:
        if len(foldseek_seq) != len(amino_acid_seq):
            raise ValueError(
                "The length of foldseek_seq and amino_acid_seq should be the same."
            )

        results = saprot_service.design(
            desc=input,
            foldseek_seq=foldseek_seq,
            amino_acid_seq=amino_acid_seq,
            designed_num=designed_num,
            sample_temperature=sample_temperature,
            saprot_type=saprot_type,
        )

        payload = list(results) + [{"input": input, "saprot_type": saprot_type}]
        success = True
        return {"payload": payload, "worker_id": runtime.worker_id}
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
        logger.error(f"SequenceDesign error: {exc}\n{traceback.format_exc()}")
        return {"error": error}
    finally:
        runtime.finish_task(success=success, error=error)


if __name__ == "__main__":
    logger.info(
        "Starting SaProt Sequence Design Worker id=%s at %s "
        "(bind %s:%s, devices=%s)",
        runtime.worker_id,
        runtime.url,
        BIND_HOST,
        PORT,
        runtime.devices,
    )

    saprot_service.load()
    runtime.mark_ready()
    registrar.start()

    uvicorn.run(app, host=BIND_HOST, port=PORT)
