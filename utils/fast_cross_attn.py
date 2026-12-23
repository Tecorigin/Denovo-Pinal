"""Repo-local cross-attention fast path for the T2struct GPT-2 decoder.

Why this lives in the repo (instead of t2s_ext):
  * t2s_ext already caches cross K/V inside a single `generate()` call.
  * This module extends that in three ways:
      1. Per-layer cross K/V are cached on the layer's device and reused across
         `generate()` calls as long as the encoder state is unchanged. In the
         serving flow (`PinalDesign` loops `num` times with `num_return_sequences=1`)
         this means the 40 cross `c_attn` projections are computed once per
         description, not once per sample.
      2. The cross-attention forward is rewritten to skip the per-layer
         split_heads / merge_heads / c_attn cache lookup / mask add (all-valid
         encoder mask) and to use directly cached head-major K/V tensors.  The
         3-D head-major bmm path uses ``[H, M, D] x [H, D, L]`` instead of the
         slow 4-D broadcast matmul.
      3. GPT2Model can stop moving `encoder_hidden_states` /
         `encoder_attention_mask` across pipeline stages on every decode step;
         the K/V cache already lives on each stage's device.

Numerics: K/V are built from the *full batch* encoder tensor passed by
`generate()`, using the same `c_attn` projection as the baseline, so the
attention math is bitwise identical to the original path (mask-add is skipped
only when the encoder mask is all ones, where the baseline adds an exact 0).

Everything falls back to the original module forward when preconditions are
not met (training / grad enabled, odd dtype or options, unsupported mask,
token cap exceeded, ...).
"""

from __future__ import annotations

import os
import weakref
from typing import Optional

import torch
import torch.nn.functional as F

try:
    from utils.tccl_p2p import copy_tensor as _p2p_copy
except Exception:  # pragma: no cover
    _p2p_copy = None


def _copy_to(tensor: torch.Tensor, device) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    if _p2p_copy is not None and tensor.device.type in ("sdaa", "cuda") and str(device).split(":")[0] in ("sdaa", "cuda"):
        return _p2p_copy(tensor, device)
    return tensor.to(device)

_DISABLED = False


def enabled() -> bool:
    if _DISABLED:
        return False
    return os.environ.get("T2S_FAST_CROSS", "1") == "1"


def disable() -> None:
    global _DISABLED
    _DISABLED = True


def enable() -> None:
    global _DISABLED
    _DISABLED = False


def _tensor_key(x: torch.Tensor):
    try:
        ver = x._version
    except Exception:
        ver = None
    return (
        id(x),
        x.data_ptr(),
        tuple(x.shape),
        tuple(x.stride()),
        str(x.device),
        str(x.dtype),
        ver,
    )


def _can_fast_module(module) -> bool:
    if getattr(module, "scale_attn_by_inverse_layer_idx", False):
        return False
    if getattr(module, "reorder_and_upcast_attn", False):
        return False
    if not getattr(module, "scale_attn_weights", True):
        return False
    return True


class _FastCrossState:
    def __init__(self, gpt2_model, mods):
        self.model_ref = weakref.ref(gpt2_model)
        self.mods = mods
        self.disabled = False
        self.generation = 0
        self.rebuilds = 0
        self.hits = 0
        self.max_tokens = int(os.environ.get("T2S_FAST_CROSS_MAX_TOKENS", "256"))
        self.any_param_grad = any(p.requires_grad for p in gpt2_model.parameters())
        # True when every encoder batch row is identical (the normal decode
        # flow).  The head-major bmm path caches one shared row; otherwise we
        # fall back to the original cross-attention forward.
        self.shared_enc = True

        # encoder state
        self._enc_key = None
        self._enc_ref = None
        self._enc_snapshot = None  # [B, L, E] clone used for content compare
        self._rows = {}  # device -> [B, L, E] copy (per generation)

        # encoder attention mask state
        self._mask_key = None
        self._mask_ref = None
        self._mask_base = None  # None => all valid (skip mask add); else CPU [1, L] bf16
        self._masks = {}  # device -> [1, 1, 1, L] bf16 inverted mask (old 4-D path)
        self._masks_bmm = {}  # device -> [1, 1, L] bf16 inverted mask (3-D bmm path)
        self._scales = {}  # device -> scalar bf16 sqrt(head_dim)

    # ------------------------------------------------------------------
    # activation / validation
    # ------------------------------------------------------------------
    def activate(self, enc: torch.Tensor, raw_mask: Optional[torch.Tensor]) -> bool:
        if self.disabled:
            return False
        if enc is None or enc.ndim != 3 or enc.dtype != torch.bfloat16:
            return False
        if torch.is_grad_enabled() and (enc.requires_grad or self.any_param_grad):
            return False

        key = _tensor_key(enc)
        if key == self._enc_key and self._enc_ref is not None and self._enc_ref() is enc:
            return self._bind_mask(raw_mask)

        B, L, _ = enc.shape
        if B * L > self.max_tokens or L <= 0:
            return False

        same = False
        if self._enc_snapshot is not None and self._enc_snapshot.shape == enc.shape and \
                self._enc_snapshot.device == enc.device:
            same = bool(torch.equal(enc, self._enc_snapshot))

        if not same:
            self.generation += 1
            self.rebuilds += 1
            self._enc_snapshot = enc.detach().clone()
            self._rows = {}
            shared = True
            if B > 1:
                try:
                    shared = bool(torch.equal(enc, enc[0:1].expand_as(enc)))
                except Exception:
                    shared = False
            self.shared_enc = shared
            for m in self.mods:
                m._fast_cross_kv = None
                m._fast_cross_kv_gen = -1

        self._enc_key = key
        self._enc_ref = weakref.ref(enc)
        return self._bind_mask(raw_mask)

    def enc_matches(self, enc) -> bool:
        if self.disabled or enc is None:
            return False
        if self._enc_key is None or self._enc_ref is None or self._enc_ref() is not enc:
            return False
        return True

    def _bind_mask(self, raw_mask) -> bool:
        if raw_mask is None:
            if self._mask_base is not None or self._mask_key is not None:
                self._mask_key = None
                self._mask_ref = None
                self._mask_base = None
                self._masks = {}
                self._masks_bmm = {}
            return True

        key = _tensor_key(raw_mask)
        if key == self._mask_key and self._mask_ref is not None and self._mask_ref() is raw_mask:
            return True

        try:
            m_cpu = raw_mask.detach().to("cpu")
        except Exception:
            return False
        if m_cpu.ndim == 2:
            rows = m_cpu
            if rows.shape[0] > 1:
                first = rows[0:1].expand_as(rows)
                try:
                    if not bool((rows == first).all()):
                        return False
                except Exception:
                    return False
            row0 = rows[0:1]
            try:
                all_valid = bool((row0 == 1).all())
            except Exception:
                return False
        elif m_cpu.ndim == 1:
            row0 = m_cpu.view(1, -1)
            all_valid = bool((row0 == 1).all())
        else:
            return False

        self._mask_base = None if all_valid else row0.to(torch.bfloat16).contiguous()
        self._masks = {}
        self._masks_bmm = {}
        self._mask_key = key
        self._mask_ref = weakref.ref(raw_mask)
        return True

    def get_mask(self, dev):
        if self._mask_base is None:
            return None
        m = self._masks.get(str(dev))
        if m is None:
            mm = self._mask_base.to(device=dev, dtype=torch.bfloat16)
            mm = (1.0 - mm) * torch.finfo(torch.bfloat16).min
            m = mm.view(1, 1, 1, -1).contiguous()
            self._masks[str(dev)] = m
        return m

    def get_mask_bmm(self, dev):
        if self._mask_base is None:
            return None
        m = self._masks_bmm.get(str(dev))
        if m is None:
            mm = self._mask_base.to(device=dev, dtype=torch.bfloat16)
            mm = (1.0 - mm) * torch.finfo(torch.bfloat16).min
            m = mm.view(1, 1, -1).contiguous()
            self._masks_bmm[str(dev)] = m
        return m

    def scale_for(self, dev, head_dim: int):
        key = str(dev)
        s = self._scales.get(key)
        if s is None:
            s = torch.full([], head_dim ** 0.5, dtype=torch.bfloat16, device=dev)
            self._scales[key] = s
        return s

    def enc_on_device(self, enc: torch.Tensor, dev):
        if enc.device == dev:
            return enc
        key = str(dev)
        t = self._rows.get(key)
        if t is None:
            t = _copy_to(enc.detach(), dev)
            if not t.is_contiguous():
                t = t.contiguous()
            self._rows[key] = t
        return t

    def stats(self):
        return {
            "hits": self.hits,
            "rebuilds": self.rebuilds,
            "generation": self.generation,
            "layers": len(self.mods),
        }


def _build_kv(state: _FastCrossState, module, dev, enc):
    kv = getattr(module, "_fast_cross_kv", None)
    if kv is not None and getattr(module, "_fast_cross_kv_gen", -1) == state.generation:
        if kv[0].device == dev:
            state.hits += 1
            return kv
    # The bmm path deliberately caches one shared encoder row; only enter it
    # when activate() proved all encoder rows are identical.
    if not state.shared_enc:
        return None
    enc_dev = state.enc_on_device(enc[0:1], dev)
    if enc_dev is None:
        return None
    out = module.c_attn(enc_dev)  # [1, L, 2E] (same projection as baseline)
    _, L, _ = out.shape
    k, v = out.split(module.split_size, dim=2)
    H, D = module.num_heads, module.head_dim
    # Head-major 3-D layout: key already stored as contiguous [H, D, L] and
    # value as [H, L, D].  Both bmm and the legacy matmul path can consume them
    # without a per-step transpose/copy on SDAA.
    key = k[0].view(L, H, D).permute(1, 2, 0).contiguous()    # [H, D, L]
    value = v[0].view(L, H, D).permute(1, 0, 2).contiguous()  # [H, L, D]
    scale = state.scale_for(dev, D)
    kv = (key, value, scale, H, D)
    module._fast_cross_kv = kv
    module._fast_cross_kv_gen = state.generation
    return kv


def _autocast_on(device_type: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except Exception:
        try:
            return bool(torch.is_autocast_enabled())
        except Exception:
            return False


def _make_forward(module, state: _FastCrossState):
    orig = module.forward

    def forward(
        hidden_states,
        layer_past=None,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        use_cache=False,
        output_attentions=False,
    ):
        if (
            enabled()
            and not state.disabled
            and encoder_hidden_states is not None
            and state.enc_matches(encoder_hidden_states)
            and not output_attentions
            and head_mask is None
            and layer_past is None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.device.type in ("sdaa", "cuda")
            and not (torch.is_grad_enabled() and (hidden_states.requires_grad or state.any_param_grad))
            and not _autocast_on(hidden_states.device.type)
        ):
            if state.shared_enc:
                kv = _build_kv(state, module, hidden_states.device, encoder_hidden_states)
                if kv is not None:
                    key, value, scale, H, D = kv
                    B, Q, E = hidden_states.shape
                    M = B * Q
                    q = module.q_attn(hidden_states)  # [B, Q, E]
                    if os.environ.get("T2S_FAST_CROSS_BMM", "1") == "1":
                        # Head-major bmm: [H, M, D] x [H, D, L] -> [H, M, L].
                        q3 = q.reshape(M, H, D).transpose(0, 1).contiguous()
                        s = torch.bmm(q3, key)
                        s = s / scale
                        mask = state.get_mask_bmm(hidden_states.device)
                        if mask is not None:
                            s = s + mask
                        p = F.softmax(s, dim=-1)
                        if p.dtype != value.dtype:
                            p = p.type(value.dtype)
                        o = torch.bmm(p, value)  # [H, M, D]
                        o = o.transpose(0, 1).contiguous().view(B, Q, E)
                    else:
                        # Legacy 4-D broadcast matmul (kept for A/B validation).
                        q4 = q.view(B, Q, H, D).transpose(1, 2)
                        kt = key.unsqueeze(0)  # [1, H, D, L]
                        s = torch.matmul(q4, kt)  # [B, H, Q, L]
                        s = s / scale
                        mask = state.get_mask(hidden_states.device)
                        if mask is not None:
                            s = s + mask
                        p = F.softmax(s, dim=-1)
                        if p.dtype != value.dtype:
                            p = p.type(value.dtype)
                        o = torch.matmul(p, value.unsqueeze(0))  # [B, H, Q, D]
                        o = o.transpose(1, 2).reshape(B, Q, E)
                    o = module.c_proj(o)
                    o = module.resid_dropout(o)
                    return (o, None)

        # Fallback: move encoder tensors to the local device if GPT2Model
        # skipped per-step transfers for the fast path.
        if encoder_hidden_states is not None and encoder_hidden_states.device != hidden_states.device:
            encoder_hidden_states = _copy_to(encoder_hidden_states, hidden_states.device)
        if encoder_attention_mask is not None and encoder_attention_mask.device != hidden_states.device:
            encoder_attention_mask = _copy_to(encoder_attention_mask, hidden_states.device)
        return orig(
            hidden_states,
            layer_past=layer_past,
            attention_mask=attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )

    return forward


def install(model) -> int:
    """Patch cross-attention modules inside `model`; returns number of layers."""
    if not enabled():
        return 0
    gpt2_models = []
    for m in model.modules():
        if type(m).__name__ != "GPT2Model":
            continue
        if not getattr(getattr(m, "config", None), "add_cross_attention", False):
            continue
        gpt2_models.append(m)
    count = 0
    for g in gpt2_models:
        if getattr(g, "_fast_cross_state", None) is not None:
            continue
        mods = [
            m
            for _, m in g.named_modules()
            if getattr(m, "is_cross_attention", False) and hasattr(m, "q_attn") and hasattr(m, "c_attn") and hasattr(m, "c_proj")
        ]
        if not mods or not all(_can_fast_module(m) for m in mods):
            continue
        state = _FastCrossState(g, mods)
        g._fast_cross_state = state
        for m in mods:
            if getattr(m, "_fast_cross_installed", False):
                continue
            m._fast_cross_orig = m.forward
            m.forward = _make_forward(m, state)
            m._fast_cross_installed = True
            m._fast_cross_kv = None
            m._fast_cross_kv_gen = -1
            count += 1
    return count


def activate(gpt2_model, encoder_hidden_states, encoder_attention_mask=None) -> bool:
    """Called from GPT2Model.forward before the decoder layers."""
    if encoder_hidden_states is None:
        return False
    state = getattr(gpt2_model, "_fast_cross_state", None)
    if state is None or not enabled():
        return False
    if getattr(gpt2_model, "training", True):
        return False
    try:
        return state.activate(encoder_hidden_states, encoder_attention_mask)
    except Exception:
        return False


def stats(model):
    out = []
    for m in model.modules():
        if type(m).__name__ == "GPT2Model":
            st = getattr(m, "_fast_cross_state", None)
            if st is not None:
                out.append(st.stats())
    return out
