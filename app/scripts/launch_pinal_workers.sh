#!/usr/bin/env bash
# Launch the manager (if needed) plus N Pinal GPU workers on one host.
#
# Defaults target 8 workers x 4 SDAA logical devices (32 logical devices = 8 cards).
# For another device backend, set PINAL_WORKER_DEVICE_ENV=CUDA_VISIBLE_DEVICES.
set -euo pipefail

# shellcheck source=common_env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common_env.sh"

load_app_env
activate_conda_env "${BACKEND_CONDA_ENV:-pinal}"

if [[ -f /opt/tecoai/setvars.sh ]]; then
    # /opt/tecoai/setvars.sh reads LD_LIBRARY_PATH without a default, so
    # relax nounset while sourcing it.
    set +u
    # shellcheck disable=SC1091
    source /opt/tecoai/setvars.sh
    set -u
fi

# Pick a Python that can import the app dependencies.
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if command -v python >/dev/null 2>&1 && python -c 'import fastapi, requests' >/dev/null 2>&1; then
        PYTHON_BIN=python
    elif [[ -x /home/py312/bin/python ]]; then
        PYTHON_BIN=/home/py312/bin/python
    else
        PYTHON_BIN=python
    fi
fi
export PYTHON_BIN

WORKER_COUNT="${PINAL_WORKER_COUNT:-8}"
DEVICES_PER_WORKER="${PINAL_DEVICES_PER_WORKER:-4}"
START_DEVICE="${PINAL_WORKER_START_DEVICE:-0}"
BASE_PORT="${PINAL_WORKER_START_PORT:-7862}"
MANAGER_PORT="${MANAGER_PORT:-7861}"
ADVERTISE_HOST="${PINAL_WORKER_ADVERTISE_HOST:-127.0.0.1}"
MANAGER_URL="${PINAL_WORKER_MANAGER_URL:-http://127.0.0.1:${MANAGER_PORT}}"
STARTUP_TIMEOUT="${PINAL_WORKER_STARTUP_TIMEOUT:-300}"

if [[ -z "${PINAL_WORKER_DEVICE_ENV:-}" ]]; then
    if [[ -n "${SDAA_HOME:-}" || -f /opt/tecoai/setvars.sh ]]; then
        PINAL_WORKER_DEVICE_ENV="SDAA_VISIBLE_DEVICES"
    else
        PINAL_WORKER_DEVICE_ENV="CUDA_VISIBLE_DEVICES"
    fi
fi

start_manager_if_needed
for ((i = 1; i <= 30; i++)); do
    is_port_listening "${MANAGER_PORT}" && break
    sleep 1
done
if ! is_port_listening "${MANAGER_PORT}"; then
    echo "Error: manager failed to listen on port ${MANAGER_PORT}. See ${LOG_DIR}/server_manager_${MANAGER_PORT}.log" >&2
    exit 1
fi

for ((i = 0; i < WORKER_COUNT; i++)); do
    port=$((BASE_PORT + i))
    worker_id="${PINAL_WORKER_ID_PREFIX:-pinal}-${i}"
    log_file="${LOG_DIR}/pinal_worker_${i}.log"
    pid_file="${LOG_DIR}/pinal_worker_${i}.pid"

    if is_port_listening "${port}"; then
        echo "Error: port ${port} is already in use (worker ${i}). Stop old workers first." >&2
        exit 1
    fi

    devices=""
    for ((d = 0; d < DEVICES_PER_WORKER; d++)); do
        dev=$((START_DEVICE + i * DEVICES_PER_WORKER + d))
        if [[ -n "${devices}" ]]; then
            devices+=","
        fi
        devices+="${dev}"
    done

    nohup env \
        "${PINAL_WORKER_DEVICE_ENV}=${devices}" \
        PINAL_WORKER_PORT="${port}" \
        PINAL_WORKER_ID="${worker_id}" \
        PINAL_WORKER_ADVERTISE_HOST="${ADVERTISE_HOST}" \
        PINAL_WORKER_MANAGER_URL="${MANAGER_URL}" \
        "${PYTHON_BIN}" app/backend/workers/pinal_worker.py \
        > "${log_file}" 2>&1 &
    pid=$!
    echo "${pid}" > "${pid_file}"
    echo "Started Pinal worker ${worker_id} (pid ${pid}, port ${port}, devices ${devices}, log ${log_file})."
done

echo "Waiting for ${WORKER_COUNT} healthy Pinal workers (timeout ${STARTUP_TIMEOUT}s)..."
"${PYTHON_BIN}" - "${WORKER_COUNT}" "${MANAGER_URL}" "${STARTUP_TIMEOUT}" <<'PY'
import json
import sys
import time
import urllib.request

expected = int(sys.argv[1])
base_url = sys.argv[2].rstrip("/")
timeout = float(sys.argv[3])
deadline = time.monotonic() + timeout
last_count = -1

while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(f"{base_url}/workers", timeout=2) as response:
            data = json.load(response)
        ready = [
            worker
            for worker in data.get("workers", [])
            if worker.get("service") == "design"
            and worker.get("healthy")
            and worker.get("state") == "idle"
        ]
        count = len(ready)
        if count != last_count:
            print(f"Pinal workers ready: {count}/{expected}", flush=True)
            last_count = count
        if count >= expected:
            sys.exit(0)
    except Exception:
        pass
    time.sleep(2)

print(
    f"Timed out waiting for {expected} healthy Pinal workers. "
    "Check app/logs/pinal_worker_*.log and GET /workers.",
    file=sys.stderr,
)
sys.exit(1)
PY

echo "All ${WORKER_COUNT} Pinal workers are healthy. Status: ${MANAGER_URL}/workers"
