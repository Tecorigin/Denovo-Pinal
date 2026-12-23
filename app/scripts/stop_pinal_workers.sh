#!/usr/bin/env bash
# Stop Pinal workers previously started by launch_pinal_workers.sh.
set -euo pipefail

# shellcheck source=common_env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common_env.sh"

load_app_env

shopt -s nullglob
pid_files=("${LOG_DIR}"/pinal_worker_*.pid)
if [[ ${#pid_files[@]} -eq 0 ]]; then
    echo "No Pinal worker pid files found under ${LOG_DIR}."
    exit 0
fi

for pid_file in "${pid_files[@]}"; do
    pid="$(cat "${pid_file}" 2>/dev/null || true)"
    if [[ -z "${pid}" ]]; then
        rm -f "${pid_file}"
        continue
    fi
    if kill -0 "${pid}" 2>/dev/null; then
        echo "Stopping $(basename "${pid_file}" .pid) (pid ${pid})..."
        kill "${pid}" 2>/dev/null || true
    else
        echo "Worker pid ${pid} is not running."
    fi
    rm -f "${pid_file}"
done
