"""Fast offline PADDING_BF16 preparation for SDAA.

The stock ``t2s_ext.prepare_padding`` validates every Conv1D weight by copying it
to CPU and running two full CPU scans (``_within_half`` and ``_max_column_l1``).
For T2struct-15.5B that costs ~40 s on LoongArch.  The packed weights and the
safety certificates are preserved; validation is performed on SDAA using an
exact bf16->fp32 conversion and an fp64 column reduction, then the original CPU
copy is retained for offload exactly as before.  Because direct fp32 keeps tiny
subnormals that the stock fp16 round-trip can drop, its positive column sum is
equal to or slightly more conservative than the stock bound.
"""

from __future__ import annotations

import os
import time
import weakref

import torch

from t2s_ext import _C
from t2s_ext.ops import pack_bf16_b, require_padding
from t2s_ext.patch_conv1d import (
    _Padding,
    _freeze_cpu,
    _max_column_l1,
    _safe_input_word,
    _stamp,
    _storage,
    _targets,
    _within_half,
)


@torch.no_grad()
def _device_check_weight(w: torch.Tensor):
    """Fused within-half + column L1 pass on the weight's accelerator device.

    bf16 -> fp32 is lossless, so this computes the exact same per-column sums
    as the stock CPU path (which also round-trips through fp16; that only
    drops tiny subnormal values, making its positive sum no larger).  NaN is
    caught via ``x == x`` because some accelerated max kernels ignore NaNs.
    """
    k, _n = w.shape
    x = w.detach().to(torch.float32)
    if not bool((x == x).all().item()):
        return False, None
    ax = x.abs()
    if float(ax.amax().item()) >= 65536.0:
        return False, None
    col = ax.sum(dim=0, dtype=torch.float64)
    val = float(col.max().item())
    # Same conservative allowance as the stock implementation, plus a tiny
    # order-of-reduction guard so the device result is never smaller than CPU.
    val *= 1.0 + 4.0 * k * 2.0**-53 + 1e-12
    return True, val


@torch.no_grad()
def prepare_padding_fast(model, *, offload=False):
    """Drop-in optimized replacement for ``t2s_ext.prepare_padding``.

    Only the weight-validation implementation is accelerated.  Eligibility
    checks, shared-storage handling, packed layout, offload replacement and the
    returned accounting dictionary follow the stock implementation.
    """
    if os.environ.get("T2S_GEMM") != "padd":
        raise RuntimeError("prepare_padding requires T2S_GEMM=padd")
    path = require_padding()
    modules = _targets(model)
    if not modules:
        raise RuntimeError("no patched Conv1D found; call patch_conv1d() before prepare_padding")
    if model.training or any(
        m.training
        or m.weight.requires_grad
        or (m.bias is not None and m.bias.requires_grad)
        for m in modules
    ):
        raise RuntimeError("prepare_padding requires model.eval() and frozen Conv1D parameters")

    from collections import Counter

    aliases = (
        Counter(
            _storage(w)
            for m in model.modules()
            for w in m.parameters(recurse=False)
            if w.layout == torch.strided and w.device.type == "sdaa"
        )
        if offload
        else {}
    )
    start = time.perf_counter()
    devices, skipped = {}, Counter()
    for module in modules:
        if getattr(module, "_t2s_padding_restored", False):
            skipped["range_restored"] += 1
            continue
        w, b = module.weight, module.bias
        state = getattr(module, "_t2s_padding", None)
        if b is None:
            skipped["missing_bias"] += 1
            continue
        valid = state is not None and state.matches(w) and state.bo.device == b.device
        if state is not None and state.offloaded != offload:
            raise RuntimeError("reset_padding before changing offload policy")
        dev = b.device
        if (
            dev.type != "sdaa"
            or w.dtype != torch.bfloat16
            or b.dtype != w.dtype
            or not (w.is_contiguous() and b.is_contiguous())
            or w.is_neg()
            or b.is_neg()
            or w.ndim != 2
            or not _C.padding_shape_supported(1, w.shape[0], w.shape[1], dev.index)
            or module.nf != w.shape[1]
            or b.shape != (module.nf,)
        ):
            skipped["shape_dtype_or_device"] += 1
            continue
        if torch.is_inference(b):
            skipped["unversioned_bias"] += 1
            continue
        if not valid or not state.matches_bias(b):
            if not _within_half(b):
                skipped["bias_outside_fp16"] += 1
                continue
            if valid:
                state.max_input_word = _safe_input_word(w.shape[0], state.column_l1, b)
                state.bias_ref = weakref.ref(b)
                state.bias_stamp = (b.data_ptr(), b._version)
        if not valid:
            offloaded_source = state is not None and state.offloaded and w.device.type == "cpu"
            if not offloaded_source and w.device != dev:
                skipped["weight_device"] += 1
                continue
            if offload and not offloaded_source and aliases.get(_storage(w), 0) > 1:
                skipped["shared_storage"] += 1
                continue
            if not offload and torch.is_inference(w):
                skipped["unversioned_weight"] += 1
                continue

            # Validate on-device before the necessary CPU copy for offload.
            if w.device.type == "sdaa" and not offloaded_source:
                ok, column_l1 = _device_check_weight(w)
                if not ok:
                    skipped["weight_outside_fp16"] += 1
                    continue
            else:
                check_weight = w if w.device.type == "cpu" else w.to("cpu")
                if not _within_half(check_weight):
                    skipped["weight_outside_fp16"] += 1
                    continue
                column_l1 = _max_column_l1(check_weight)

            cpu_weight = _freeze_cpu(w) if w.device.type != "cpu" else w
            max_input_word = _safe_input_word(w.shape[0], column_l1, b)
            with torch.sdaa.device(dev):
                source = w.to(dev) if offloaded_source else w
                bo = pack_bf16_b(source)
                stream = torch.sdaa.current_stream(dev)
                stream.synchronize()
                if offload and not offloaded_source:
                    module.weight = cpu_weight
                owner = module.weight
                state = _Padding(
                    bo,
                    weakref.ref(owner),
                    _stamp(owner),
                    offload,
                    stream,
                    weakref.ref(b),
                    (b.data_ptr(), b._version),
                    column_l1,
                    max_input_word,
                    k=w.shape[0],
                    n=w.shape[1],
                    ver=None if torch.is_inference(owner) else owner._version,
                    bias_ver=None if torch.is_inference(b) else b._version,
                )
                module._t2s_padding = state
                del source, w, cpu_weight
        size = state.bo.numel() * state.bo.element_size()
        entry = devices.setdefault(str(dev), {"layers": 0, "bo_bytes": 0, "offloaded_bytes": 0})
        entry["layers"] += 1
        entry["bo_bytes"] += size
        entry["offloaded_bytes"] += size if offload else 0
    return {
        "devices": devices,
        "layers": sum(v["layers"] for v in devices.values()),
        "skipped": dict(skipped),
        "elapsed_s": time.perf_counter() - start,
        "blas": path,
    }


def _bf16_word_to_float(word: int) -> float:
    import struct
    return struct.unpack(">f", struct.pack(">I", word << 16))[0]


def _float_to_bf16_word_down(x: float) -> int:
    import struct
    word = struct.unpack(">I", struct.pack(">f", x))[0] >> 16
    return word - int(_bf16_word_to_float(word) > x)


@torch.no_grad()
def rearm_range_restored_padding(model, *, scale_pow=8):
    """Re-arm packed hgemm for modules demoted by ``restore_padding_fallbacks``.

    The restored modules exceeded the *worst-case* fp16 certificate bound during
    warm-up (no-cancellation column L1 times input max).  Real activations sit
    far above that bound while the true sums stay inside fp16 range, so the
    demotion leaves those projections on slow ``torch.addmm`` (~5.6x slower).

    We repack the restored weights and call ``hgemm_bias_padding`` with a
    power-of-two scaled input and bias (exact in bf16), then scale the result
    back exactly.  The effective certificate bound is raised to ``bound *
    2**scale_pow`` and the same audit / overflow logic as ``_padding_forward``
    is applied on the original (unscaled) input magnitude.
    """
    from t2s_ext.ops import hgemm_bias_padding, pack_bf16_b
    from t2s_ext.patch_conv1d import (
        _AUDIT,
        _STATS,
        _audit_check,
        _max_magnitude_word,
    )

    scale = 2.0 ** (-scale_pow)
    inv = 2.0 ** scale_pow
    started = time.perf_counter()
    stats = {"modules": 0, "bytes": 0, "skipped": {}}
    targets = [m for m in model.modules() if getattr(m, "_t2s_padding_restored", False)]
    for module in targets:
        w, b = module.weight, module.bias
        if b is None:
            stats["skipped"]["missing_bias"] = stats["skipped"].get("missing_bias", 0) + 1
            continue
        dev = b.device
        k, n = w.shape
        if (
            dev.type != "sdaa"
            or w.device != dev
            or w.dtype != torch.bfloat16
            or b.dtype != w.dtype
            or not (w.is_contiguous() and b.is_contiguous())
            or w.is_neg()
            or b.is_neg()
            or w.ndim != 2
            or module.nf != n
            or b.shape != (n,)
            or not _C.padding_shape_supported(1, k, n, dev.index)
        ):
            stats["skipped"]["ineligible"] = stats["skipped"].get("ineligible", 0) + 1
            continue
        ok, column_l1 = _device_check_weight(w)
        if not ok:
            stats["skipped"]["weight_outside_fp16"] = stats["skipped"].get("weight_outside_fp16", 0) + 1
            continue
        with torch.sdaa.device(dev):
            bs = (b * scale).contiguous()
            bound_word_scaled = _safe_input_word(k, column_l1, bs)
            if bound_word_scaled < 0:
                stats["skipped"]["no_bound"] = stats["skipped"].get("no_bound", 0) + 1
                continue
            eff_bound = _bf16_word_to_float(bound_word_scaled) * inv
            thr_word = _float_to_bf16_word_down(eff_bound)
            bo = pack_bf16_b(w)
            stream = torch.sdaa.current_stream(dev)
            stream.synchronize()
            # Keep the weight on device: with a CPU copy a range fallback would
            # trigger a 134MB H2D transfer per call (measured 84ms vs 2.5ms).
            owner = module.weight
            state = _Padding(
                bo,
                weakref.ref(owner),
                _stamp(owner),
                False,
                stream,
                weakref.ref(b),
                (b.data_ptr(), b._version),
                column_l1,
                thr_word,
                k=k,
                n=n,
                ver=None if torch.is_inference(owner) else owner._version,
                bias_ver=None if torch.is_inference(b) else b._version,
            )
            state.audited = _AUDIT
            module._t2s_padding = state
            orig_forward = module._t2s_orig_forward
            module.forward = _make_scaled_padding_forward(
                module, state, orig_forward, bs, scale, inv, k, n
            )
            stats["modules"] += 1
            stats["bytes"] += state.bo.numel() * state.bo.element_size()
    stats["elapsed_s"] = time.perf_counter() - started
    return stats


def _make_scaled_padding_forward(module, state, orig_forward, bs, scale, inv, k, n):
    from t2s_ext.ops import hgemm_bias_padding
    from t2s_ext.patch_conv1d import _STATS, _audit_check, _max_magnitude_word

    def forward(x):
        if getattr(module, "_t2s_padding", None) is not state:
            return orig_forward(x)
        if (
            module.training
            or x.dtype is not torch.bfloat16
            or x.device != state.bo.device
            or x.ndim == 0
            or x.size(-1) != k
            or not x.is_contiguous()
            or x.is_neg()
            or torch.is_autocast_enabled(x.device.type)
            or (torch.is_grad_enabled() and (x.requires_grad or module.weight.requires_grad or bs.requires_grad))
        ):
            return orig_forward(x)
        m = x.numel() // k
        if m <= 0:
            return orig_forward(x)
        if m <= 128 and _C.padding_shape_supported(m, k, n, x.device.index):
            if state.audited:
                if _audit_check(state, x):
                    state.audited = False
                    state.range_fallbacks += 1
                    _STATS["audit_overflow"] += 1
                    return orig_forward(x)
            elif _max_magnitude_word(x) > state.max_input_word:
                state.range_fallbacks += 1
                return orig_forward(x)
            stream2 = torch.sdaa.current_stream(x.device)
            if stream2 != state.stream:
                state.bo.record_stream(stream2)
            xs = x * scale
            y = hgemm_bias_padding(xs.view(m, k), state.bo, bs)
            return (y * inv).view(x.shape[:-1] + (n,))
        return orig_forward(x)

    return forward
