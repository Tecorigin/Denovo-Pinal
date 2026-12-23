"""Graph-replayed fixed-shape decode path for T2struct GPT-2.

The generic greedy loop launches hundreds of small kernels per decoded token.
On SDAA that host launch cost dominates.  This module captures each pipeline
stage of the GPT-2 decoder into one SDAAGraph and replays it per token with
fixed-size self/cross KV buffers.  Sampling stays in Python (outside the
graph), so generation semantics match the reference HF loop.

Design:
  * Only decoder steps are captured; the first step is just position 0 (the
    BOS token), identical to the original prefill of length one.
  * Self KV caches are fixed capacity (default 1024) and valid keys are
    selected with a fixed additive mask updated before replay.
  * Cross attention uses pre-projected per-layer KV buffers padded to the
    nearest encoder-length bucket (default 64 / 128).
  * Graphs are captured lazily per (batch bucket, encoder-length bucket).
    Anything unsupported or not captured falls back to the eager loop.
"""

from __future__ import annotations

import logging
import math
import os
import time
import traceback
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import torch_sdaa
    from torch_sdaa.backend import SDAAGraph
except Exception:  # pragma: no cover - only relevant on non-SDAA builds
    torch_sdaa = None
    SDAAGraph = None

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _parse_int_list(name: str, default: str) -> List[int]:
    raw = os.environ.get(name, default)
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            out.append(int(item))
        except ValueError:
            pass
    return sorted(set(out))


def _device_str(device) -> str:
    return str(torch.device(device))


def _graph_supported() -> bool:
    if not _env_flag("T2S_GRAPH_DECODE", "1"):
        return False
    try:
        return bool(
            torch_sdaa is not None
            and hasattr(torch, "sdaa")
            and torch.sdaa.is_available()
            and SDAAGraph is not None
        )
    except Exception:
        return False


class _StageGraph:
    """One decoder stage (a subset of GPT-2 layers on one SDAA device)."""

    def __init__(self, engine, stage_idx: int, layer_indices: Sequence[int],
                 device: torch.device, batch: int, l_bucket: int, cap: int):
        self.engine = engine
        self.stage_idx = stage_idx
        self.device = torch.device(device)
        self.batch = batch
        self.l_bucket = l_bucket
        self.cap = cap
        self.is_first = stage_idx == 0
        self.is_last = stage_idx == len(engine.stage_layer_indices) - 1

        tr = engine.transformer
        self.layers = [tr.h[i] for i in layer_indices]
        first_attn = self.layers[0].attn
        self.embed_dim = int(first_attn.embed_dim)
        self.heads = int(first_attn.num_heads)
        self.head_dim = int(first_attn.head_dim)
        self.split_size = int(first_attn.split_size)
        self.mask_bh = self.batch * self.heads
        self.dtype = tr.wte.weight.dtype

        dev = self.device
        # Per-stage static I/O and orchestration buffers.
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.token = torch.zeros(self.batch, dtype=torch.long, device=dev)
        self.hidden_in = torch.zeros(self.batch, 1, self.embed_dim, dtype=self.dtype, device=dev)
        self.output = torch.empty(self.batch, 1, self.embed_dim, dtype=self.dtype, device=dev)

        # Precomputed additive self-attention masks, one row per decode position.
        idx = torch.arange(cap, device=dev)
        valid = idx.unsqueeze(0) <= idx.unsqueeze(1)  # [pos, slot]
        zero = torch.zeros(1, dtype=self.dtype, device=dev)
        neg = torch.full((1,), torch.finfo(self.dtype).min, dtype=self.dtype, device=dev)
        self.mask_table = torch.where(valid, zero.expand(cap, cap), neg.expand(cap, cap)).contiguous()
        self.self_mask = self.mask_table[0].clone().view(1, 1, cap)

        # Position-major [cap, B*H, D] caches: one decode step writes one
        # contiguous row per tensor (index_copy_ on dim 0).  On SDAA the old
        # [B*H, D, cap] layout needed a strided dim-2 index_copy_ that measured
        # 2.78 ms/layer at cap=1024 vs 0.016 ms/layer for the row write.
        self.self_k = [
            torch.zeros(cap, self.mask_bh, self.head_dim, dtype=self.dtype, device=dev)
            for _ in self.layers
        ]
        self.self_v = [
            torch.zeros(cap, self.mask_bh, self.head_dim, dtype=self.dtype, device=dev)
            for _ in self.layers
        ]

        # Cross KV buffers.  K/V are shared across the batch (T2struct uses
        # one encoder output for every sampled sequence).
        self.cross_k = [
            torch.zeros(self.heads, self.head_dim, l_bucket, dtype=self.dtype, device=dev)
            for _ in self.layers
        ]
        self.cross_v = [
            torch.zeros(self.heads, l_bucket, self.head_dim, dtype=self.dtype, device=dev)
            for _ in self.layers
        ]
        self.cross_mask = torch.zeros(1, 1, l_bucket, dtype=self.dtype, device=dev)

        self.scale = torch.full((), math.sqrt(self.head_dim), dtype=self.dtype, device=dev)
        self.graph = None
        self.stream = None
        self.capture_s = 0.0

    def prepare_cross(self, enc_row: torch.Tensor, cross_mask_cpu: torch.Tensor, enc_len: int) -> None:
        """Project the shared encoder row into this stage's fixed cross KV buffers."""
        dev = self.device
        first_cross = self.layers[0].crossattention
        target_dtype = first_cross.c_attn.weight.dtype
        enc_dev = enc_row.to(dev)
        if enc_dev.dtype != target_dtype:
            enc_dev = enc_dev.to(target_dtype)
        if not enc_dev.is_contiguous():
            enc_dev = enc_dev.contiguous()
        self.cross_mask.copy_(cross_mask_cpu.to(dev))
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                cross = layer.crossattention
                kv = cross.c_attn(enc_dev)  # [1, L, 2E]
                k, v = kv.split(cross.split_size, dim=2)
                h = cross.num_heads
                d = cross.head_dim
                # [1, L, H, D] -> [H, D, L] / [H, L, D]
                kk = k[0].view(enc_len, h, d).permute(1, 2, 0).contiguous()
                vv = v[0].view(enc_len, h, d).permute(1, 0, 2).contiguous()
                ck = self.cross_k[i]
                cv = self.cross_v[i]
                ck.zero_()
                cv.zero_()
                ck[:, :, :enc_len].copy_(kk)
                cv[:, :enc_len, :].copy_(vv)
        torch.sdaa.synchronize(dev)

    def _self_attention(self, block, hidden, k_cache, v_cache):
        attn = block.attn
        residual = hidden
        x = block.ln_1(hidden)
        qkv = attn.c_attn(x)
        q, k, v = qkv.split(attn.split_size, dim=2)
        b = q.shape[0]
        e = q.shape[2]
        h = attn.num_heads
        d = attn.head_dim

        # Q is 1 during decode, so [B, 1, E] flattens to [B*H, D].
        q2 = q.reshape(b * h, 1, d)
        k2 = k.reshape(1, b * h, d)
        v2 = v.reshape(1, b * h, d)

        k_cache.index_copy_(0, self.pos, k2)
        v_cache.index_copy_(0, self.pos, v2)

        # k_cache [cap, B*H, D] -> [B*H, D, cap]; v_cache -> [B*H, cap, D].
        scores = torch.bmm(q2, k_cache.permute(1, 2, 0))
        scores = scores / self.scale
        scores = scores + self.self_mask
        probs = F.softmax(scores, dim=-1).to(v_cache.dtype)
        out = torch.bmm(probs, v_cache.permute(1, 0, 2))
        # Q is 1, so [B*H, 1, D] already has B-major (b, h, d) order.
        out = out.view(b, 1, e)
        out = attn.c_proj(out)
        return residual + out

    def _cross_attention(self, block, hidden, cross_k, cross_v):
        attn = block.crossattention
        residual = hidden
        x = block.ln_cross_attn(hidden)
        q = attn.q_attn(x)  # [B, 1, E]
        b = q.shape[0]
        h = attn.num_heads
        d = attn.head_dim
        e = attn.embed_dim
        q3 = q.view(b, h, d).transpose(0, 1).contiguous()  # [H, B, D]
        scores = torch.bmm(q3, cross_k)
        scores = scores / self.scale
        scores = scores + self.cross_mask
        probs = F.softmax(scores, dim=-1).to(cross_v.dtype)
        out = torch.bmm(probs, cross_v)  # [H, B, D]
        out = out.transpose(0, 1).contiguous().view(b, 1, e)
        out = attn.c_proj(out)
        return residual + out

    def _forward_capture(self):
        with torch.sdaa.device(self.device):
            if self.is_first:
                hidden = (self.engine.transformer.wte(self.token)
                          + self.engine.transformer.wpe(self.pos)).view(self.batch, 1, self.embed_dim)
            else:
                hidden = self.hidden_in

            for i, block in enumerate(self.layers):
                hidden = self._self_attention(block, hidden, self.self_k[i], self.self_v[i])
                hidden = self._cross_attention(block, hidden, self.cross_k[i], self.cross_v[i])
                residual = hidden
                x = block.ln_2(hidden)
                hidden = residual + block.mlp(x)

            if self.is_last:
                hidden = self.engine.transformer.ln_f(hidden)
            self.output.copy_(hidden)
            return self.output

    def capture(self) -> None:
        t0 = time.time()
        dev = self.device
        torch.sdaa.synchronize(dev)
        # Capture must not observe mutable audit state: if a prior request let a
        # module's audit counter reach the probe period (or demoted a module),
        # Python control flow inside the capture would run a host sync / pick a
        # fallback branch and freeze it into the graph.  Force the audited fast
        # path during capture, then restore the original state for eager calls.
        saved_states = []
        seen = set()
        for layer in self.layers:
            for m in layer.modules():
                st = getattr(m, "_t2s_padding", None)
                if st is not None and id(st) not in seen:
                    seen.add(id(st))
                    saved_states.append((st, st.audited, st.audit_calls))
                    st.audited = True
                    st.audit_calls = 0
        graph = SDAAGraph()
        stream = torch.sdaa.Stream(device=dev)
        stream.wait_stream(torch.sdaa.current_stream(dev))
        try:
            with torch.sdaa.device(dev), torch_sdaa.backend.graph(graph, stream=stream):
                self._forward_capture()
            torch.sdaa.current_stream(dev).wait_stream(stream)
            torch.sdaa.synchronize(dev)
        finally:
            for st, audited, audit_calls in saved_states:
                st.audited = audited
                st.audit_calls = audit_calls
        self.graph = graph
        self.stream = stream
        self.capture_s = time.time() - t0


class GraphDecodeEngine:
    def __init__(self, model, cap: Optional[int] = None):
        self.model = model
        self.transformer = model.transformer
        self.cap_buckets = _parse_int_list("T2S_GRAPH_CAP_BUCKETS", "128,256,512,1024")
        if not self.cap_buckets:
            self.cap_buckets = [128, 256, 512, 1024]
        self.cap = int(cap) if cap else self.cap_buckets[0]
        self.dtype = self.transformer.wte.weight.dtype
        self.lm_head = model.lm_head
        self.lm_head_device = self.lm_head.weight.device
        self.input_device = torch.device(self.transformer.first_device) if getattr(
            self.transformer, "model_parallel", False
        ) else next(self.transformer.parameters()).device

        device_map = getattr(self.transformer, "device_map", None)
        if device_map:
            items = sorted(device_map.items(), key=lambda kv: int(kv[0]))
            self.stage_layer_indices = [list(v) for _, v in items]
            self.stage_devices = []
            for layers in self.stage_layer_indices:
                self.stage_devices.append(self.transformer.h[layers[0]].ln_1.weight.device)
        else:
            self.stage_layer_indices = [list(range(len(self.transformer.h)))]
            self.stage_devices = [self.transformer.wte.weight.device]

        self.sets = {}
        self.n_steps = 0
        self.n_captures = 0
        self.n_grows = 0

    def _zero_self_kv(self, stages: List[_StageGraph]) -> None:
        # Fresh K/V contents for every request: masked slots past the current
        # position must not hold stale values from a previous request.
        for sg in stages:
            with torch.sdaa.device(sg.device), torch.sdaa.stream(sg.stream):
                for k, v in zip(sg.self_k, sg.self_v):
                    k.zero_()
                    v.zero_()

    def ensure_request(self, enc_row: torch.Tensor, cross_mask_cpu: torch.Tensor,
                       enc_len: int, batch: int, l_bucket: int,
                       cap: Optional[int] = None) -> List[_StageGraph]:
        cap = int(cap) if cap else self.cap
        key = (batch, l_bucket, cap)
        stages = self.sets.get(key)
        if stages is None:
            stages = []
            for idx, (layer_ids, dev) in enumerate(zip(self.stage_layer_indices, self.stage_devices)):
                stages.append(_StageGraph(self, idx, layer_ids, dev, batch, l_bucket, cap))
            self.sets[key] = stages
            for sg in stages:
                sg.prepare_cross(enc_row, cross_mask_cpu, enc_len)
            for sg in stages:
                sg.capture()
                self.n_captures += 1
            logger.info(
                "Graph decode captured %d stages for B=%d L_bucket=%d cap=%d in %.2fs",
                len(stages), batch, l_bucket, cap, sum(s.capture_s for s in stages),
            )
            return stages

        for sg in stages:
            sg.prepare_cross(enc_row, cross_mask_cpu, enc_len)
        self._zero_self_kv(stages)
        return stages

    def grow(self, stages: List[_StageGraph], batch: int, l_bucket: int) -> List[_StageGraph]:
        """Return stage graphs for the next larger cap bucket, carrying over KV."""
        old_cap = stages[0].cap
        new_cap = None
        for b in self.cap_buckets:
            if b > old_cap:
                new_cap = b
                break
        if new_cap is None:
            raise RuntimeError(f"no graph cap bucket above {old_cap}")
        key = (batch, l_bucket, new_cap)
        new_stages = self.sets.get(key)
        created = new_stages is None
        if created:
            new_stages = [
                _StageGraph(self, idx, layer_ids, dev, batch, l_bucket, new_cap)
                for idx, (layer_ids, dev) in enumerate(zip(self.stage_layer_indices, self.stage_devices))
            ]
            self.sets[key] = new_stages
        # Carry over the KV of the request in flight into the larger set.  This
        # must run for cached sets too: their self KV still holds the previous
        # request's tokens, which would corrupt this request's attention.
        for old_sg, new_sg in zip(stages, new_stages):
            with torch.sdaa.device(new_sg.device):
                n = min(old_sg.cap, new_sg.cap)
                for i in range(len(old_sg.layers)):
                    new_sg.self_k[i][:n].copy_(old_sg.self_k[i][:n])
                    new_sg.self_v[i][:n].copy_(old_sg.self_v[i][:n])
                    new_sg.cross_k[i].copy_(old_sg.cross_k[i])
                    new_sg.cross_v[i].copy_(old_sg.cross_v[i])
                new_sg.cross_mask.copy_(old_sg.cross_mask)
        if created:
            for new_sg in new_stages:
                new_sg.capture()
                self.n_captures += 1
            self.n_grows += 1
            logger.info(
                "Graph decode grew cap %d -> %d for B=%d L_bucket=%d in %.2fs",
                old_cap, new_cap, batch, l_bucket, sum(s.capture_s for s in new_stages),
            )
        return new_stages

    def run_step(self, stages: List[_StageGraph], token: torch.Tensor, pos: int) -> torch.Tensor:
        """Replay all stages for one token at position ``pos`` and return logits."""
        first = stages[0]
        # Prepare every graph input on the caller's stream first, THEN record
        # the event so the replay stream waits for all of it (including the
        # cross-device token transfer).  Recording before the transfer raced
        # the replay against token_dev and produced garbage tokens / NaN.
        with torch.sdaa.device(first.device):
            token_dev = token.to(first.device, non_blocking=False)
            if not token_dev.is_contiguous():
                token_dev = token_dev.contiguous()
            first.pos.fill_(pos)
            first.self_mask.copy_(first.mask_table[pos])
            first.token.copy_(token_dev)
            ev = torch.sdaa.Event()
            ev.record(torch.sdaa.current_stream(first.device))
        with torch.sdaa.device(first.device), torch.sdaa.stream(first.stream):
            first.stream.wait_event(ev)
            first.graph.replay()

        hidden = first.output
        for stage in stages[1:]:
            torch.sdaa.synchronize(hidden.device)
            with torch.sdaa.device(stage.device), torch.sdaa.stream(stage.stream):
                stage.pos.fill_(pos)
                stage.self_mask.copy_(stage.mask_table[pos])
                stage.hidden_in.copy_(hidden)
                stage.graph.replay()
            hidden = stage.output

        last = stages[-1]
        torch.sdaa.synchronize(last.device)
        if last.device != self.lm_head_device:
            norm = hidden.to(self.lm_head_device)
        else:
            norm = hidden
        with torch.sdaa.device(self.lm_head_device):
            logits = self.lm_head(norm)[:, -1, :]
        self.n_steps += 1
        return logits


def _get_engine(model, cap: Optional[int] = None) -> GraphDecodeEngine:
    engine = getattr(model, "_fast_decode_graph_engine", None)
    if engine is None:
        engine = GraphDecodeEngine(model, cap)
        model._fast_decode_graph_engine = engine
    return engine


def _build_cross_mask_cpu(mask_row: Optional[torch.Tensor], enc_len: int,
                          l_bucket: int, dtype: torch.dtype) -> torch.Tensor:
    if mask_row is None:
        valid = torch.ones(enc_len, dtype=torch.bool)
    else:
        valid = mask_row.detach().to("cpu").reshape(-1)[:enc_len] != 0
    full = torch.zeros(l_bucket, dtype=torch.bool)
    full[:enc_len] = valid
    min_val = torch.tensor(torch.finfo(dtype).min, dtype=dtype)
    zero = torch.tensor(0, dtype=dtype)
    out = torch.where(full, zero, min_val).to(dtype).view(1, 1, l_bucket)
    return out


def maybe_graph_sample(
    model,
    input_ids,
    logits_processor,
    logits_warper,
    stopping_criteria,
    pad_token_id,
    eos_token_id,
    output_attentions,
    output_hidden_states,
    output_scores,
    output_logits,
    return_dict_in_generate,
    synced_gpus,
    streamer,
    output_cls,
    **model_kwargs,
):
    """Run the HF sampling loop with graph-replayed decoder steps.

    Returns None when this request is not eligible, so the caller falls back
    to the original eager loop without changing state.
    """
    if not _graph_supported():
        return None
    if streamer is not None or synced_gpus:
        return None
    if output_attentions or output_hidden_states:
        return None
    if getattr(model, "training", False):
        return None

    tr = getattr(model, "transformer", None)
    lm_head = getattr(model, "lm_head", None)
    if tr is None or lm_head is None:
        return None

    if input_ids.ndim != 2 or input_ids.shape[1] != 1:
        return None
    batch = int(input_ids.shape[0])
    b_buckets = _parse_int_list("T2S_GRAPH_DECODE_B", "1,5")
    if batch not in b_buckets:
        return None
    if input_ids.device.type != "sdaa":
        return None

    if model_kwargs.get("past_key_values") is not None:
        return None
    if model_kwargs.get("inputs_embeds") is not None:
        return None
    if model_kwargs.get("token_type_ids") is not None:
        return None

    # Only pure unpadded prompts are captured.
    attn_mask = model_kwargs.get("attention_mask")
    if attn_mask is not None:
        if attn_mask.ndim != 2 or attn_mask.shape != input_ids.shape:
            return None
        if not bool(attn_mask.bool().all().item()):
            return None

    enc = model_kwargs.get("encoder_hidden_states")
    if enc is None or enc.ndim != 3:
        return None
    if enc.shape[0] not in (1, batch):
        return None
    if batch > 1 and enc.shape[0] == batch:
        if not torch.equal(enc, enc[0:1].expand_as(enc)):
            return None
    enc_row = enc[0:1]
    enc_len = int(enc_row.shape[1])

    l_buckets = _parse_int_list("T2S_GRAPH_L_BUCKETS", "64,128")
    l_bucket = None
    for b in l_buckets:
        if enc_len <= b:
            l_bucket = b
            break
    if l_bucket is None:
        return None

    enc_mask = model_kwargs.get("encoder_attention_mask")
    mask_row = None
    if enc_mask is not None:
        if enc_mask.ndim != 2 or enc_mask.shape[1] < enc_len:
            return None
        if enc_mask.shape[0] not in (1, batch):
            return None
        if batch > 1 and enc_mask.shape[0] == batch:
            if not torch.equal(enc_mask, enc_mask[0:1].expand_as(enc_mask)):
                return None
        mask_row = enc_mask[0]

    max_len = getattr(stopping_criteria, "max_length", None)
    if max_len is None:
        return None
    max_len = int(max_len)
    cap_limit = int(os.environ.get("T2S_GRAPH_MAX_LEN", "1024"))
    if max_len < 2 or max_len > cap_limit:
        return None
    if input_ids.device != (torch.device(tr.first_device) if getattr(tr, "model_parallel", False)
                            else next(tr.parameters()).device):
        return None
    if model.lm_head.weight.device != input_ids.device:
        # Logits are copied back, but keep the fast path conservative.
        return None

    try:
        engine = _get_engine(model)
    except Exception:
        logger.warning("Graph decode engine init failed, falling back:\n%s", traceback.format_exc())
        return None
    if max_len > engine.cap_buckets[-1]:
        return None

    dtype = engine.dtype
    try:
        cross_mask_cpu = _build_cross_mask_cpu(mask_row, enc_len, l_bucket, dtype)
    except Exception:
        return None

    try:
        stages = engine.ensure_request(enc_row, cross_mask_cpu, enc_len, batch, l_bucket)
    except Exception as exc:
        logger.warning("Graph decode capture failed, falling back to eager: %s\n%s",
                       exc, traceback.format_exc())
        return None

    if eos_token_id is not None and isinstance(eos_token_id, int):
        eos_token_id_list = [eos_token_id]
    else:
        eos_token_id_list = eos_token_id
    eos_token_id_tensor = (
        torch.tensor(eos_token_id_list).to(input_ids.device)
        if eos_token_id_list is not None else None
    )

    batch_size = batch
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
    if return_dict_in_generate and output_scores:
        scores_out = []
    else:
        scores_out = None
    if return_dict_in_generate and output_logits:
        logits_out = []
    else:
        logits_out = None
    log_p = torch.zeros((batch_size, max_len), device=input_ids.device)
    this_peer_finished = False
    token_in = input_ids[:, 0]

    while not this_peer_finished:
        pos = int(input_ids.shape[1] - 1)
        if pos >= stages[0].cap:
            try:
                stages = engine.grow(stages, batch, l_bucket)
            except Exception as exc:
                logger.warning("Graph decode grow failed, falling back to eager: %s\n%s",
                               exc, traceback.format_exc())
                return None
        try:
            next_token_logits = engine.run_step(stages, token_in, pos)
        except Exception as exc:
            logger.warning("Graph decode step failed, falling back to eager: %s\n%s",
                           exc, traceback.format_exc())
            return None

        next_token_scores = logits_processor(input_ids, next_token_logits)
        next_token_scores = logits_warper(input_ids, next_token_scores)

        if return_dict_in_generate:
            if output_scores:
                scores_out.append(next_token_scores)
            if output_logits:
                logits_out.append(next_token_logits)

        probs = F.softmax(next_token_scores, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)

        next_token_probabilities = probs[range(batch_size), next_tokens]
        log_p[:, input_ids.shape[1] - 1] = next_token_probabilities.log() * unfinished_sequences

        if eos_token_id_list is not None:
            if pad_token_id is None:
                # Match HF behavior: let the original path raise if needed.
                return None
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)

        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1)
                .ne(eos_token_id_tensor.unsqueeze(1))
                .prod(dim=0)
            )

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores_out)
        this_peer_finished = unfinished_sequences.max() == 0
        token_in = next_tokens

    if return_dict_in_generate:
        return output_cls(
            sequences=input_ids,
            scores=tuple(scores_out) if scores_out is not None else None,
            logits=tuple(logits_out) if logits_out is not None else None,
            attentions=None,
            hidden_states=None,
            past_key_values=None,
            log_p=log_p[:, : input_ids.shape[1]],
        )
    return input_ids


def stats(model):
    engine = getattr(model, "_fast_decode_graph_engine", None)
    if engine is None:
        return {}
    return {
        "sets": sorted(list(engine.sets.keys())),
        "steps": engine.n_steps,
        "captures": engine.n_captures,
        "grows": engine.n_grows,
        "capture_s": sum(st.capture_s for stages in engine.sets.values() for st in stages),
    }


def reset(model):
    try:
        delattr(model, "_fast_decode_graph_engine")
    except Exception:
        pass
