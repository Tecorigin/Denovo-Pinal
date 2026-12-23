"""Static self-attention KV cache + lean single-token decode for GPT-2.

This is the generic PyTorch counterpart to the cross-attention fast path:

* Each self-attention module owns one preallocated ``[B, H, cap, D]`` K/V
  buffer per layer.  Prefill and decode write into that buffer in place and
  return slices of it, so decoding no longer calls ``torch.cat`` or allocates
  a new cache every token.  The same buffer is reused by the next request.
* For the single-token decode step the causal mask is unnecessary (all cached
  keys are at or before the query position), so the full ``torch.where`` causal
  mask construction is skipped.  A padding mask is still applied when present.
* Anything outside the supported inference path (training, gradients, autocast,
  head masks, output_attentions, foreign/beam-reordered past key values) falls
  back to the original module forward.

The attention math is intentionally kept identical to ``GPT2Attention._attn``:
the same Q/K/V projection, scaling, softmax and output projection are used.
"""

from __future__ import annotations

import os
import weakref
from typing import Optional

import torch
import torch.nn.functional as F

_DISABLED = False


def enabled() -> bool:
    if _DISABLED:
        return False
    return os.environ.get("T2S_FAST_SELF", "1") == "1"


def disable() -> None:
    global _DISABLED
    _DISABLED = True


def enable() -> None:
    global _DISABLED
    _DISABLED = False


def _autocast_on(device_type: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except Exception:
        try:
            return bool(torch.is_autocast_enabled())
        except Exception:
            return False


def _can_fast_module(module) -> bool:
    if getattr(module, "is_cross_attention", True):
        return False
    if not (hasattr(module, "c_attn") and hasattr(module, "c_proj")):
        return False
    if getattr(module, "scale_attn_by_inverse_layer_idx", False):
        return False
    if getattr(module, "reorder_and_upcast_attn", False):
        return False
    if not getattr(module, "scale_attn_weights", True):
        return False
    return True


class _StaticKVState:
    """Per-layer preallocated self-attention KV cache."""

    def __init__(self, max_len: int, any_param_grad: bool = False):
        self.max_len = max(1, int(max_len))
        self.any_param_grad = bool(any_param_grad)
        self.k: Optional[torch.Tensor] = None
        self.v: Optional[torch.Tensor] = None
        self.cap = 0
        self._key = None  # (B, H, D, dtype, device)
        self._scales = {}
        self.appends = 0
        self.reuses = 0
        self.reallocs = 0
        self.fallbacks = 0

    def _matches(self, B, H, D, dtype, device) -> bool:
        key = self._key
        return (
            key is not None
            and key[0] == B
            and key[1] == H
            and key[2] == D
            and key[3] is dtype
            and key[4] == device
            and self.k is not None
            and self.v is not None
        )

    def _alloc(self, B, H, D, dtype, device, need: int) -> None:
        cap = max(self.max_len, int(need))
        # Grow in 64-token chunks (the same granularity as the t2s_ext cache)
        # so capacity stays close to the live length and does not inflate the
        # batch stride seen by the attention GEMMs.
        cap = ((cap + 63) // 64) * 64
        self.k = torch.empty((B, H, cap, D), dtype=dtype, device=device)
        self.v = torch.empty((B, H, cap, D), dtype=dtype, device=device)
        self.cap = cap
        self._key = (B, H, D, dtype, device)
        self.reallocs += 1

    def _owns(self, tensor: Optional[torch.Tensor], buf: Optional[torch.Tensor]) -> bool:
        if buf is None or tensor is None:
            return False
        try:
            return tensor.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
        except Exception:
            return False

    def append(self, k: torch.Tensor, v: torch.Tensor, past):
        B, H, Q, D = k.shape
        if past is None:
            if not self._matches(B, H, D, k.dtype, k.device) or self.cap < Q:
                self._alloc(B, H, D, k.dtype, k.device, Q)
            self.k[:, :, :Q].copy_(k)
            self.v[:, :, :Q].copy_(v)
            self.appends += 1
            return self.k[:, :, :Q], self.v[:, :, :Q]

        try:
            past_k, past_v = past
        except Exception:
            self.fallbacks += 1
            return None
        if not (self._owns(past_k, self.k) and self._owns(past_v, self.v)):
            self.fallbacks += 1
            return None
        if past_k.shape[-2] != past_v.shape[-2]:
            self.fallbacks += 1
            return None

        start = int(past_k.shape[-2])
        need = start + Q
        if not self._matches(B, H, D, k.dtype, k.device) or self.cap < need:
            old_k, old_v = self.k, self.v
            self._alloc(B, H, D, k.dtype, k.device, need)
            if start and old_k is not None:
                self.k[:, :, :start].copy_(old_k[:, :, :start])
                self.v[:, :, :start].copy_(old_v[:, :, :start])

        self.k[:, :, start:need].copy_(k)
        self.v[:, :, start:need].copy_(v)
        self.reuses += 1
        return self.k[:, :, :need], self.v[:, :, :need]

    def scale_for(self, dev, head_dim: int):
        key = str(dev)
        s = self._scales.get(key)
        if s is None:
            s = torch.full([], head_dim ** 0.5, dtype=torch.bfloat16, device=dev)
            self._scales[key] = s
        return s

    def stats(self):
        return {
            "appends": self.appends,
            "reuses": self.reuses,
            "reallocs": self.reallocs,
            "fallbacks": self.fallbacks,
            "capacity": self.cap,
        }


def _make_forward(module, state: _StaticKVState):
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
        can_fast = (
            enabled()
            and hidden_states is not None
            and hidden_states.ndim == 3
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.device.type in ("sdaa", "cuda")
            and use_cache is True
            and not output_attentions
            and head_mask is None
            and encoder_hidden_states is None
            and not module.training
            and not (
                torch.is_grad_enabled()
                and (hidden_states.requires_grad or state.any_param_grad)
            )
            and not _autocast_on(hidden_states.device.type)
        )

        if can_fast:
            B, Q, E = hidden_states.shape
            qkv = module.c_attn(hidden_states)
            q, k, v = qkv.split(module.split_size, dim=2)
            H, D = module.num_heads, module.head_dim
            q = q.view(B, Q, H, D).transpose(1, 2)
            k = k.view(B, Q, H, D).transpose(1, 2)
            v = v.view(B, Q, H, D).transpose(1, 2)

            kv = state.append(k, v, layer_past)
            if kv is not None:
                key, value = kv
                if Q == 1:
                    # All cached positions are valid for the last query token:
                    # skip the causal-mask where() that the generic path builds.
                    scores = torch.matmul(q, key.transpose(-1, -2))
                    scores = scores / state.scale_for(hidden_states.device, D)
                    if attention_mask is not None:
                        scores = scores + attention_mask
                    probs = F.softmax(scores, dim=-1)
                    if probs.dtype != value.dtype:
                        probs = probs.type(value.dtype)
                    attn_output = torch.matmul(probs, value)
                else:
                    attn_output, _ = module._attn(q, key, value, attention_mask, None)

                attn_output = module._merge_heads(attn_output, H, D)
                attn_output = module.c_proj(attn_output)
                attn_output = module.resid_dropout(attn_output)
                return (attn_output, (key, value))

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
    """Install the static self-attention cache on GPT-2 self-attention layers."""
    try:
        max_len = int(os.environ.get("T2S_KV_MAX_LEN", "0") or 0) or 64
    except ValueError:
        max_len = 64
    count = 0
    for g in model.modules():
        if type(g).__name__ != "GPT2Model":
            continue
        if getattr(g, "_fast_self_states", None) is not None:
            continue
        mods = []
        for _, m in g.named_modules():
            if getattr(m, "is_cross_attention", None) is False and _can_fast_module(m) and not hasattr(m, "q_attn"):
                mods.append(m)
        if not mods:
            continue
        states = []
        any_param_grad = any(p.requires_grad for p in g.parameters())
        for m in mods:
            if getattr(m, "_fast_self_installed", False):
                continue
            state = _StaticKVState(max_len, any_param_grad=any_param_grad)
            m._fast_self_orig = m.forward
            m.forward = _make_forward(m, state)
            m._fast_self_installed = True
            m._fast_self_state = state
            states.append(state)
            count += 1
        g._fast_self_states = states
    return count


def stats(model):
    out = []
    for m in model.modules():
        if type(m).__name__ != "GPT2Model":
            continue
        states = getattr(m, "_fast_self_states", None)
        if not states:
            continue
        out.append(
            {
                "layers": len(states),
                "appends": sum(s.appends for s in states),
                "reuses": sum(s.reuses for s in states),
                "reallocs": sum(s.reallocs for s in states),
                "fallbacks": sum(s.fallbacks for s in states),
                "capacity": states[0].cap if states else 0,
            }
        )
    return out
