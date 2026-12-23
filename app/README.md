# Denovo-Pinal Web Apps (Gradio + FastAPI)

This directory contains the Gradio frontends, unified FastAPI dispatcher, and GPU inference workers for both:

1. **Pinal** (`app/frontends/pinal_app.py`): *De novo* functional protein design from natural language instructions.
2. **SaProt-T / SaProt-O** (`app/frontends/saprot_app.py`): Structure- and text-guided protein sequence design and editing.

Both web apps reuse the core models and utilities in `models/`, `utils/design_utils.py`, and `utils/foldseek_utils.py` without duplicating model code.

## Directory Layout

```text
app/
├── .env.example                     # Configuration template (copy to app/.env)
├── config.py                        # Loads app/.env and exposes typed settings
├── requirements.txt                 # Extra dependencies for web frontends/backends
├── common/
│   ├── design_service.py            # PinalService and SaProtService wrappers
│   ├── evaluate_utils.py            # Optional ProTrek scorer (local / api / off)
│   ├── formatting.py                # Markdown tables and per-request TSV export
│   ├── net_utils.py                 # IP/port discovery helpers
│   ├── worker_pool.py               # Manager-side worker registry + health checks
│   └── worker_runtime.py            # Worker state, /health snapshot, registration heartbeat
├── backend/
│   ├── server_manager.py            # Unified FastAPI router (/design & /SequenceDesign)
│   └── workers/
│       ├── pinal_worker.py          # GPU worker for Pinal (+ optional ProTrek)
│       └── saprot_worker.py         # GPU worker for SaProt-T and SaProt-O
├── frontends/
│   ├── pinal_app.py                 # Gradio UI for Pinal (default port 7860)
│   └── saprot_app.py                # Gradio UI for SaProt-T/O (default port 7720)
└── scripts/
    ├── common_env.sh                # Shared .env loader, conda helper, SSH tunnel helper
    ├── launch_pinal_worker.sh       # Launch one Pinal GPU worker
    ├── launch_pinal_workers.sh      # Launch manager + N Pinal workers (multi-GPU pool)
    ├── stop_pinal_workers.sh        # Stop workers started by launch_pinal_workers.sh
    ├── launch_pinal_frontend.sh     # Launch manager + Pinal frontend (+ optional SSH tunnel)
    ├── launch_saprot_worker.sh      # Launch SaProt-T/O GPU worker
    └── launch_saprot_frontend.sh    # Launch manager + SaProt-T/O frontend (+ optional SSH tunnel)
```

## Setup

1. Install base dependencies from the repository root (`pip install -r requirements.txt`) and web app dependencies:

```bash
pip install -r app/requirements.txt
```

2. Create your local environment file from the template (`app/.env` is ignored by git):

```bash
cp app/.env.example app/.env
```

3. Edit `app/.env` to match your environment:
   - **Model weights**: `PINAL_MODEL_ROOT`, `T2struct_NAME`, `DEFAULT_MODEL_T2STRUCT`, `SAPROT_T_NAME`, `SAPROT_O_NAME`
   - **Optional ProTrek scoring**: set `PROTREK_MODE` to `local` (with `PROTREK_REPO_DIR` and `PROTREK_WEIGHT_DIR`), `api`, or `off`
   - **Optional Foldseek / UniRef50 LMDB** (for SaProt-T/O): `FOLDSEEK_EXEC_PATH` and `UNIREF50_LMDB_PATH`
   - **Optional SSH reverse tunnel**: set `SSH_HOST`, `SSH_USER`, `SSH_PASSWORD`, `PINAL_SSH_REMOTE_PORT`, `SAPROT_SSH_REMOTE_PORT` (leave `SSH_HOST` empty for local-only launch)

## Running the Apps

Run all commands from the `Denovo-Pinal` repository root.

### Pinal App

```bash
# 1a. Single worker
bash app/scripts/launch_pinal_worker.sh

# 1b. Or launch the manager + a multi-GPU worker pool (default: 8 workers x 4 SDAA devices)
bash app/scripts/launch_pinal_workers.sh

# 2. Start the FastAPI manager (if needed) + one Gradio frontend (and SSH tunnel if SSH_HOST is set)
bash app/scripts/launch_pinal_frontend.sh

# Optional: inspect worker health / busy state
curl -s http://127.0.0.1:7861/workers

# Stop a pool started by launch_pinal_workers.sh
bash app/scripts/stop_pinal_workers.sh
```

There is still **one frontend entry** (`Pinal` Gradio on port `7860`). It talks to the
single manager on port `7861`; the manager registers, health-checks, and reserves
workers atomically. Workers only need to reach the manager over HTTP, so moving a
worker to another container/host later only requires setting
`PINAL_WORKER_ADVERTISE_HOST` and `PINAL_WORKER_MANAGER_URL`.

#### Pinal frontend task queue

The Pinal Gradio page includes a task queue dashboard:

- Every submission is one named task; the repeat slider runs the same description
  as multiple concurrent batches (e.g. task `Actin` repeated 3 times = 3 queue
  entries under one task name).
- Multiple tasks can be submitted back-to-back; the frontend dispatches at most
  `PINAL_FRONTEND_DISPATCH_CONCURRENCY` requests at a time (default 8, keep equal
  to the number of GPU workers) and shows each entry as 排队中 / 运行中 / 已完成 / 失败,
  including queue position, worker id, elapsed seconds, and sequence count.
- Results are grouped by task name, and all results can be downloaded as TSV.
- `清除选中任务` removes one task (and any not-yet-started jobs); `清除全部` clears the
  whole board. Removing a task that is already running only hides it from the panel;
  its in-flight worker request still finishes into the manager cache.
- `PINAL_FRONTEND_CONCURRENCY` is the Gradio event concurrency limit; the queue
  scheduler pool is controlled by `PINAL_FRONTEND_DISPATCH_CONCURRENCY`.

### SaProt-T / SaProt-O App

```bash
# 1. Start one or more GPU workers
bash app/scripts/launch_saprot_worker.sh

# 2. Start the FastAPI manager + Gradio frontend (and SSH tunnel if SSH_HOST is set)
bash app/scripts/launch_saprot_frontend.sh
```

> Note: Both frontends share `app/backend/server_manager.py` on `MANAGER_PORT` (default `7861`). If a manager is already listening on that port, the second frontend launch script automatically reuses it.
