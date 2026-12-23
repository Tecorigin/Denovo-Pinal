"""Loading / sharding helpers for the SDAA tensor-parallel T2struct GPT-2 core."""
import os
import time
import torch
import torch.nn as nn
from safetensors.torch import load_file

from models.gpt2.tp_model import TPShardCore, TPShardedGPT2LMHeadModel


def _tp_dtype(t):
    return torch.bfloat16 if t.is_floating_point() else t.dtype


def map_plm_tensor_to_tp_cpu(key, tensor, config, devices, dtype=torch.bfloat16):
    """Map one full plm state_dict tensor (key relative to plm) to sharded TP tensors on CPU.

    Returns dict: target_tp_key -> CPU tensor (bf16 for floating point).
    Target key encodes rank in second-to-last component (`...<rank>.weight`).
    """
    R = len(devices)
    H = int(config.n_embd)
    n_head = int(config.n_head)
    head_dim = H // n_head
    local_heads = n_head // R
    D = local_heads * head_dim
    inner = getattr(config, "n_inner", None) or 4 * H
    assert inner % R == 0
    LI = inner // R

    def conv_cpu(t):
        if t.is_floating_point() and t.dtype != dtype:
            t = t.to(dtype)
        return t

    out = {}
    if key in ("transformer.wte.weight", "transformer.wpe.weight"):
        t = conv_cpu(tensor)
        for r in range(R):
            out[key.replace(".weight", f".{r}.weight")] = t
        return out
    if key in ("transformer.ln_f.weight", "transformer.ln_f.bias"):
        t = conv_cpu(tensor)
        param = key.split(".")[-1]
        for r in range(R):
            out[f"transformer.ln_f.{r}.{param}"] = t
        return out
    if key == "lm_head.weight":
        out["lm_head.weight"] = conv_cpu(tensor)
        return out

    if not key.startswith("transformer.h."):
        raise KeyError(f"Unsupported plm key for TP sharding: {key}")
    parts = key.split(".")
    layer_i = int(parts[2])
    sub = ".".join(parts[3:])  # e.g. attn.c_attn.weight
    base = f"transformer.h.{layer_i}"

    # replicated LayerNorms
    if sub.startswith("ln_1.") or sub.startswith("ln_cross_attn.") or sub.startswith("ln_2."):
        mod, param = sub.split(".", 1)
        t = conv_cpu(tensor)
        for r in range(R):
            out[f"{base}.{mod}.{r}.{param}"] = t
        return out

    def split_col(t, n_parts, local_n):
        chunks = t.split(local_n * R, dim=-1) if n_parts == R and False else None
        # generic: split into n_parts equal pieces along last dim, then take rank slice
        pieces = torch.chunk(t, n_parts, dim=-1)
        return pieces

    # column-parallel QKV (attn.c_attn): full layout [Q(H) | K(H) | V(H)]
    if sub in ("attn.c_attn.weight", "attn.c_attn.bias"):
        t = conv_cpu(tensor)
        param = sub.split(".")[-1]
        if param == "weight":
            assert t.shape == (H, 3 * H), t.shape
            q, k, v = t.split(H, dim=1)
            for r in range(R):
                h0, h1 = r * D, (r + 1) * D
                w = torch.cat([q[:, h0:h1], k[:, h0:h1], v[:, h0:h1]], dim=1).contiguous()
                out[f"{base}.attn_qkv.{r}.weight"] = w
        else:
            assert t.shape == (3 * H,), t.shape
            q, k, v = t.split(H, dim=0)
            for r in range(R):
                h0, h1 = r * D, (r + 1) * D
                b = torch.cat([q[h0:h1], k[h0:h1], v[h0:h1]], dim=0).contiguous()
                out[f"{base}.attn_qkv.{r}.bias"] = b
        return out

    # row-parallel attn out proj
    if sub in ("attn.c_proj.weight", "attn.c_proj.bias"):
        t = conv_cpu(tensor)
        param = sub.split(".")[-1]
        if param == "weight":
            assert t.shape == (H, H), t.shape
            for r in range(R):
                h0, h1 = r * D, (r + 1) * D
                out[f"{base}.attn_proj.{r}.weight"] = t[h0:h1, :].contiguous()
        else:
            assert t.shape == (H,), t.shape
            out[f"{base}.attn_proj.0.bias"] = t.contiguous()
            for r in range(1, R):
                out[f"{base}.attn_proj.{r}.bias"] = torch.zeros(H, dtype=dtype)
        return out

    # cross-attn Q column parallel
    if sub in ("crossattention.q_attn.weight", "crossattention.q_attn.bias"):
        t = conv_cpu(tensor)
        param = sub.split(".")[-1]
        if param == "weight":
            assert t.shape == (H, H), t.shape
            for r in range(R):
                h0, h1 = r * D, (r + 1) * D
                out[f"{base}.cross_q.{r}.weight"] = t[:, h0:h1].contiguous()
        else:
            assert t.shape == (H,), t.shape
            for r in range(R):
                h0, h1 = r * D, (r + 1) * D
                out[f"{base}.cross_q.{r}.bias"] = t[h0:h1].contiguous()
        return out

    # cross-attn KV column parallel: full layout [K(H) | V(H)]
    if sub in ("crossattention.c_attn.weight", "crossattention.c_attn.bias"):
        t = conv_cpu(tensor)
        param = sub.split(".")[-1]
        if param == "weight":
            assert t.shape == (H, 2 * H), t.shape
            k, v = t.split(H, dim=1)
            for r in range(R):
                h0, h1 = r * D, (r + 1) * D
                w = torch.cat([k[:, h0:h1], v[:, h0:h1]], dim=1).contiguous()
                out[f"{base}.cross_kv.{r}.weight"] = w
        else:
            assert t.shape == (2 * H,), t.shape
            k, v = t.split(H, dim=0)
            for r in range(R):
                h0, h1 = r * D, (r + 1) * D
                b = torch.cat([k[h0:h1], v[h0:h1]], dim=0).contiguous()
                out[f"{base}.cross_kv.{r}.bias"] = b
        return out

    # row-parallel cross out proj
    if sub in ("crossattention.c_proj.weight", "crossattention.c_proj.bias"):
        t = conv_cpu(tensor)
        param = sub.split(".")[-1]
        if param == "weight":
            assert t.shape == (H, H), t.shape
            for r in range(R):
                h0, h1 = r * D, (r + 1) * D
                out[f"{base}.cross_proj.{r}.weight"] = t[h0:h1, :].contiguous()
        else:
            assert t.shape == (H,), t.shape
            out[f"{base}.cross_proj.0.bias"] = t.contiguous()
            for r in range(1, R):
                out[f"{base}.cross_proj.{r}.bias"] = torch.zeros(H, dtype=dtype)
        return out

    # MLP fc column parallel
    if sub in ("mlp.c_fc.weight", "mlp.c_fc.bias"):
        t = conv_cpu(tensor)
        param = sub.split(".")[-1]
        if param == "weight":
            assert t.shape == (H, inner), t.shape
            for r in range(R):
                i0, i1 = r * LI, (r + 1) * LI
                out[f"{base}.mlp_fc.{r}.weight"] = t[:, i0:i1].contiguous()
        else:
            assert t.shape == (inner,), t.shape
            for r in range(R):
                i0, i1 = r * LI, (r + 1) * LI
                out[f"{base}.mlp_fc.{r}.bias"] = t[i0:i1].contiguous()
        return out

    # MLP out proj row parallel
    if sub in ("mlp.c_proj.weight", "mlp.c_proj.bias"):
        t = conv_cpu(tensor)
        param = sub.split(".")[-1]
        if param == "weight":
            assert t.shape == (inner, H), t.shape
            for r in range(R):
                i0, i1 = r * LI, (r + 1) * LI
                out[f"{base}.mlp_proj.{r}.weight"] = t[i0:i1, :].contiguous()
        else:
            assert t.shape == (H,), t.shape
            out[f"{base}.mlp_proj.0.bias"] = t.contiguous()
            for r in range(1, R):
                out[f"{base}.mlp_proj.{r}.bias"] = torch.zeros(H, dtype=dtype)
        return out

    raise KeyError(f"Unsupported plm layer key: {key}")


def _pin_to_device(t, dev, dtype, pinned_keep):
    if t.is_floating_point() and t.dtype != dtype:
        t = t.to(dtype)
    if t.device.type == "cpu":
        t = t.contiguous()
        p = t.pin_memory()
        pinned_keep.append(p)
        return p.to(dev, non_blocking=True)
    return t.to(dev)


def _tp_key_rank(key):
    parts = key.split(".")
    if len(parts) >= 2 and parts[-2].isdigit():
        return int(parts[-2])
    return 0


def load_t2struct_safetensors_tp(cfg, shard_paths, backend, dtype=torch.bfloat16,
                                lm_device=None, tp_degree=None, verbose=True):
    """Load StructureTokenPredictionModel with GPT-2 tensor-parallel across devices."""
    from models import StructureTokenPredictionModel
    from utils.device_utils import device_count, synchronize

    t_start = time.perf_counter()
    R = tp_degree
    if R is None:
        R = int(os.environ.get("PINAL_T2STRUCT_TP_DEGREE", "0") or 0)
    if R <= 0:
        R = min(4, device_count(backend))
    avail = device_count(backend)
    if R > avail:
        R = avail
    if R < 2:
        raise RuntimeError(f"TP requires >=2 devices, got {R}")
    devices = [f"{backend}:{i}" for i in range(R)]
    if lm_device is None:
        # TP maps GPT-2 across all R devices, so the 4.7B-parameter T5 encoder
        # stays on CPU and is only staged onto a device for infer_text().
        lm_device = "cpu"

    with torch.device("meta"):
        model = StructureTokenPredictionModel(cfg.model)
        full_plm = model.plm
        expected_t5 = {k for k in model.state_dict().keys() if k.startswith("lm.")}
        expected_plm = {k for k in model.state_dict().keys() if k.startswith("plm.")}
        gpt_config = full_plm.config
        with torch.device("meta"):
            core = TPShardCore(gpt_config, devices, meta_init=True)
            lm_head = nn.Linear(gpt_config.n_embd, gpt_config.vocab_size, bias=False)
        tp_plm = TPShardedGPT2LMHeadModel(gpt_config, core, lm_head, devices)
        model.plm = tp_plm
        del full_plm
    target_tp_keys = set(tp_plm.state_dict().keys())

    if verbose:
        print(f"[TP] loading {len(shard_paths)} shards -> devices {devices} "
              f"(t5={lm_device}, tp_degree={R})", flush=True)

    lm_sd = {}
    tp_sd = {}
    seen_t5, seen_plm = set(), set()
    unexpected = []
    for si, shard_path in enumerate(shard_paths):
        ts = time.perf_counter()
        raw = load_file(shard_path, device="cpu")
        pinned_keep = []
        for k, v in raw.items():
            if k in expected_t5:
                rel = k[len("lm."):]
                lm_sd[rel] = _pin_to_device(v, lm_device, dtype, pinned_keep)
                seen_t5.add(k)
            elif k in expected_plm:
                rel = k[len("plm."):]
                mapped = map_plm_tensor_to_tp_cpu(rel, v, gpt_config, devices, dtype=dtype)
                for tk, tv in mapped.items():
                    r = _tp_key_rank(tk)
                    tp_sd[tk] = _pin_to_device(tv, devices[r], dtype, pinned_keep)
                seen_plm.add(k)
            else:
                unexpected.append(k)
        del raw
        if pinned_keep:
            for d in devices:
                torch.sdaa.synchronize(d)
            del pinned_keep
        if verbose:
            print(f"[TP] shard {si+1}/{len(shard_paths)} {os.path.basename(shard_path)} "
                  f"{time.perf_counter()-ts:.2f}s", flush=True)

    missing_t5 = expected_t5 - seen_t5
    missing_plm = expected_plm - seen_plm
    if missing_t5 or missing_plm or unexpected:
        raise RuntimeError(
            f"TP load key mismatch: missing_t5={len(missing_t5)} missing_plm={len(missing_plm)} "
            f"unexpected={len(unexpected)} sample_missing={list(missing_plm)[:3]} "
            f"sample_unexpected={unexpected[:3]}"
        )
    missing_tp = target_tp_keys - set(tp_sd.keys())
    extra_tp = set(tp_sd.keys()) - target_tp_keys
    if missing_tp or extra_tp:
        raise RuntimeError(
            f"TP target key mismatch: missing={len(missing_tp)} extra={len(extra_tp)} "
            f"sample_missing={list(missing_tp)[:5]} sample_extra={list(extra_tp)[:5]}"
        )

    t_assign = time.perf_counter()
    model.lm.load_state_dict(lm_sd, strict=True, assign=True)
    del lm_sd
    tp_plm.load_state_dict(tp_sd, strict=True, assign=True)
    del tp_sd

    from utils.design_utils import _materialize_meta_buffers
    for d in devices:
        torch.sdaa.synchronize(d)
    _materialize_meta_buffers(model, device=lm_device, dtype=dtype)
    bad = [n for n, p in model.named_parameters() if p.is_meta]
    if bad:
        raise RuntimeError(f"Meta parameters remain after TP load: {bad[:5]}")
    model.requires_grad_(False)
    model.eval()
    for d in devices:
        torch.sdaa.synchronize(d)
    if verbose:
        print(f"[TP] assign={time.perf_counter()-t_assign:.2f}s "
              f"total_load={time.perf_counter()-t_start:.2f}s "
              f"tp_keys={len(target_tp_keys)}", flush=True)
    return model
