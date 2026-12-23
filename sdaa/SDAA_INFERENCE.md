# SDAA inference baseline

This branch ports inference support from the T100 deployment at
`/mnt/code/Denovo-Pinal-server`. The web layer keeps one frontend entry and
adds an HTTP worker registry (`POST /workers/register`, `GET /workers`) so the
manager can route requests to one of several idle workers.
T2struct can use the build-64 t2s_ext and TecoBLAS packages for BF16 small-M projections.

## Environment

Use a TECO environment with matching Python, torch and torch_sdaa builds.
On LoongArch, use packages built for that architecture. Preserve the preinstalled
torch and torch_sdaa; install `requirements-sdaa.txt`, and optionally
`app/requirements.txt` for the web services. Source `/opt/tecoai/setvars.sh`
before running Python.

Verify `import torch_sdaa; torch.sdaa.is_available()` first. An explicit
unavailable `PINAL_DEVICE=sdaa` raises an error rather than running on CPU.

## T2struct small-M GEMM on SDAA

Use the paired packages in `packages/sdaa/` in the inference environment
(Loongnix Server 23.1, loongarch64, CPython 3.12). The source deployment
uses PyTorch 2.12.0 and torch_sdaa 4.0.0a3+git11c180c. From the project root,
install the RPM with administrator privileges in the intended runtime, then
install the wheel with that runtime's Python:

```bash
rpm -Uvh packages/sdaa/tecoblas-2026.12.10-1.lns23.loongarch64.rpm
python -m pip install --no-deps --force-reinstall packages/sdaa/t2s_ext-0.1.0-64-cp312-cp312-linux_loongarch64.whl
```

With `T2S_GEMM=padd`, the loader packs eligible frozen GPT-2 Conv1D weights
after device placement. A short startup calibration restores ordinary weights
for range-rejected layers and preserves the generation RNG state.
Leave `TECO_TUNE_LEVEL` unset for this configuration.

## Weights and single-worker inference

Run from the repository root. Copy the complete model directories, including
config.yaml and all weight shards, under a local model root. T2struct-15.5B and
SaProt-T are required for the 15.5B Pinal pipeline. SaProt-O is optional.
The tokenizer/config assets in checkpoints/ are also required.

```bash
source /opt/tecoai/setvars.sh
export SDAA_VISIBLE_DEVICES=0,1,2,3
export PINAL_DEVICE=sdaa
export PINAL_MODEL_ROOT=/path/to/Pinal
export T2struct_NAME=T2struct-15.5B
export PINAL_T2STRUCT_PIPELINE=auto
export T2S_GEMM=padd
export T2S_AUDIT=1 T2S_AUDIT_PERIOD=16
export PROTREK_MODE=off
python app/backend/workers/pinal_worker.py
```

Use the actual logical-device group corresponding to one physical card.
Each worker loads both stages and executes them in order. Device visibility
does not itself partition the model: the loader distributes T5 to logical
device 0 and GPT2 layers across the remaining devices when pipeline mode is
enabled. Auto mode uses model size and device memory; set
PINAL_T2STRUCT_PIPELINE=1 to force it or 0 to disable it. SAPROT_DEVICE can
select SaProt's device independently.

Safetensors weights are loaded shard by shard through CPU for SDAA and assigned
to target devices. Legacy .bin weights are supported but need more host memory.
Split legacy weights are merged without deleting the source parts.

The existing generation/scripts/design.py uses Accelerate for distributed
execution. Start with one worker or one Python process for baseline validation;
eight independent card workers should each have their own visible-device group.

### Multi-worker HTTP pool

Workers register themselves with the manager and expose `GET /health`; the
manager health-polls each worker and reserves at most one in-flight request per
replica. The Gradio frontend still has a single entry (`PINAL_FRONTEND_PORT`,
default 7860) and always calls one manager (`MANAGER_PORT`, default 7861).

```bash
# Manager + 8 workers on 8 cards (4 SDAA logical devices per worker)
bash app/scripts/launch_pinal_workers.sh

# One frontend entry (starts/reuses the manager)
bash app/scripts/launch_pinal_frontend.sh

# Inspect the pool
curl -s http://127.0.0.1:7861/workers
```

Defaults: `PINAL_WORKER_COUNT=8`, `PINAL_DEVICES_PER_WORKER=4`,
`PINAL_WORKER_START_PORT=7862` (workers use 7862..7869),
`PINAL_WORKER_ADVERTISE_HOST=127.0.0.1` for same-host workers. For workers in
another container or host, set `PINAL_WORKER_ADVERTISE_HOST` to the reachable
worker IP and `PINAL_WORKER_MANAGER_URL` to the manager URL; no frontend or
manager protocol change is needed. Requests arriving when all workers are busy
queue in the manager up to `PINAL_WORKER_WAIT_TIMEOUT` seconds (default 600).

## Validation limits

No pretrained weights are bundled. Full protein generation and numerical
agreement require the real weights and must be measured separately.
The repository contains inference/generation and web-service entrypoints;
model forward methods and loss-capable layers are not a training pipeline.

## Checks performed during this port

- All repository Python files passed AST parsing; git diff --check passed.
- Tiny sharded-weight loading, GPT2 forward and SaProt/ESM forward passed on
  SDAA on 10.71.12.64 (torch 2.12.0, torch_sdaa 4.0.0a4, transformers 4.41.2).
- Tiny GPT2 sampling passed on CPU in the source server's transformers 4.39.0
  environment. The target validation container's transformers 4.41.2 uses a
  different generation interface, so it must not be used for this branch's
  generation without installing the pinned 4.39.0 dependencies in an isolated
  environment. Existing container dependencies were not changed.
- Real 15.5B/SaProt weights, full protein generation, multi-device execution and
  eight-card throughput have not been validated by these small-model checks.
