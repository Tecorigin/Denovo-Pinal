"""Tensor-parallel GPT-2 core for SDAA (single process, multi-device TCCL collectives).

Layout (Megatron-style tensor parallel, R = len(devices)):
  * embeddings, LayerNorms, lm_head: replicated (lm_head only used on rank 0)
  * self-attn QKV: column parallel   (heads split across ranks)
  * self-attn out proj: row parallel (input dim split across ranks, bias on rank 0)
  * cross-attn Q: column parallel, cross-attn KV: column parallel (K and V heads split)
  * cross-attn out proj: row parallel
  * MLP c_fc: column parallel, MLP c_proj: row parallel
All-reduce (SUM) is issued on the partial outputs of row-parallel projections.

Cross-attention K/V projections are computed once per request (encoder states are
constant during decoding) and reused for every decode step.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
from transformers.pytorch_utils import Conv1D

import torch_sdaa.distributed as tdist

from .configuration_gpt2 import GPT2Config
from .modeling_gpt2 import GPT2PreTrainedModel, GPT2LMHeadModel


class TPConv1D(Conv1D):
    """Conv1D with the original HF forward, bypassing the padded-GEMM runtime patch.

    The t2s_ext padded GEMM monitors every small-M input with a device reduction
    plus host sync, which dominates a TP shard's tiny per-rank projections.
    """

    _t2s_padding_mode = False
    _t2s_padding_restored = True

    def forward(self, x):
        size_out = x.size()[:-1] + (self.nf,)
        x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        x = x.view(size_out)
        return x


def _ctx(meta_init, dev):
    return torch.device("meta") if meta_init else torch.device(dev)


class TPShardLayer(nn.Module):
    def __init__(self, config, devices, meta_init=False):
        super().__init__()
        self.devices = [str(d) for d in devices]
        self.R = len(self.devices)
        self.hidden = int(getattr(config, "hidden_size", config.n_embd))
        self.num_heads = int(config.n_head)
        assert self.num_heads % self.R == 0, f"n_head {self.num_heads} not divisible by TP {self.R}"
        self.head_dim = self.hidden // self.num_heads
        self.local_heads = self.num_heads // self.R
        self.local_dim = self.local_heads * self.head_dim
        inner = getattr(config, "n_inner", None) or 4 * self.hidden
        assert inner % self.R == 0, f"inner {inner} not divisible by TP {self.R}"
        self.local_inner = inner // self.R
        self.cross_dim = int(getattr(config, "cross_attention_dim", self.hidden))
        assert self.cross_dim == self.hidden, (
            f"TP core expects cross_attention_dim == hidden_size, got {self.cross_dim} vs {self.hidden}"
        )
        self.scale_attn_weights = bool(getattr(config, "scale_attn_weights", True))
        self.scale_attn_by_inverse_layer_idx = bool(getattr(config, "scale_attn_by_inverse_layer_idx", False))
        self.layer_idx = 0
        act_name = getattr(config, "activation_function", "gelu_new")
        self.act = ACT2FN[act_name]

        self.ln_1 = nn.ModuleList()
        self.ln_2 = nn.ModuleList()
        self.ln_cross_attn = nn.ModuleList()
        self.attn_qkv = nn.ModuleList()
        self.attn_proj = nn.ModuleList()
        self.cross_q = nn.ModuleList()
        self.cross_kv = nn.ModuleList()
        self.cross_proj = nn.ModuleList()
        self.mlp_fc = nn.ModuleList()
        self.mlp_proj = nn.ModuleList()
        H, D, I = self.hidden, self.local_dim, self.local_inner
        for r, dev in enumerate(self.devices):
            with _ctx(meta_init, dev):
                self.ln_1.append(nn.LayerNorm(H, eps=config.layer_norm_epsilon))
                self.ln_2.append(nn.LayerNorm(H, eps=config.layer_norm_epsilon))
                self.ln_cross_attn.append(nn.LayerNorm(H, eps=config.layer_norm_epsilon))
                self.attn_qkv.append(TPConv1D(3 * D, H))
                self.attn_proj.append(TPConv1D(H, D))
                self.cross_q.append(TPConv1D(D, H))
                self.cross_kv.append(TPConv1D(2 * D, H))
                self.cross_proj.append(TPConv1D(H, D))
                self.mlp_fc.append(TPConv1D(I, H))
                self.mlp_proj.append(TPConv1D(H, I))

    def _attn_local(self, q, k_view, v_view, scale_t, min_t, causal_keep, additive_mask):
        scores = torch.matmul(q, k_view.transpose(-1, -2))
        if self.scale_attn_weights:
            scores = scores / scale_t
        if self.scale_attn_by_inverse_layer_idx:
            scores = scores / float(self.layer_idx + 1)
        if causal_keep is not None:
            scores = torch.where(causal_keep, scores, min_t)
        if additive_mask is not None:
            scores = scores + additive_mask
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v_view)

    def forward(
        self,
        h_list,
        kbufs,
        vbufs,
        past_len,
        cur_len,
        causal_keep_list,
        am_list,
        cross_k_list,
        cross_v_list,
        enc_mask_list,
        scale_t_list,
        min_t_list,
    ):
        B, q_len, _ = h_list[0].shape
        lh, hd, D, R = self.local_heads, self.head_dim, self.local_dim, self.R

        # ---- self attention ----
        attn_outs = []
        for r in range(R):
            h1 = self.ln_1[r](h_list[r])
            qkv = self.attn_qkv[r](h1)
            q, k, v = qkv.split(D, dim=2)
            q = q.view(B, q_len, lh, hd).permute(0, 2, 1, 3)
            k = k.view(B, q_len, lh, hd).permute(0, 2, 1, 3)
            v = v.view(B, q_len, lh, hd).permute(0, 2, 1, 3)
            k_view = kbufs[r][:, :, :cur_len, :]
            v_view = vbufs[r][:, :, :cur_len, :]
            k_view[:, :, past_len:cur_len, :] = k
            v_view[:, :, past_len:cur_len, :] = v
            out = self._attn_local(
                q, k_view, v_view, scale_t_list[r], min_t_list[r],
                None if causal_keep_list is None else causal_keep_list[r],
                None if am_list is None else am_list[r],
            )
            attn_outs.append(out.permute(0, 2, 1, 3).contiguous().view(B, q_len, D))

        partials = [self.attn_proj[r](attn_outs[r]) for r in range(R)]
        tdist.all_reduce(partials)
        h_mid = [h_list[r] + partials[r] for r in range(R)]

        # ---- cross attention (K/V cached per request) ----
        cross_outs = []
        for r in range(R):
            h2 = self.ln_cross_attn[r](h_mid[r])
            q = self.cross_q[r](h2).view(B, q_len, lh, hd).permute(0, 2, 1, 3)
            out = self._attn_local(
                q, cross_k_list[r], cross_v_list[r], scale_t_list[r], min_t_list[r],
                None, None if enc_mask_list is None else enc_mask_list[r],
            )
            cross_outs.append(out.permute(0, 2, 1, 3).contiguous().view(B, q_len, D))

        partials = [self.cross_proj[r](cross_outs[r]) for r in range(R)]
        tdist.all_reduce(partials)
        h_mid = [h_mid[r] + partials[r] for r in range(R)]

        # ---- MLP ----
        f = []
        for r in range(R):
            x = self.ln_2[r](h_mid[r])
            x = self.mlp_fc[r](x)
            x = self.act(x)
            f.append(x)
        partials = [self.mlp_proj[r](f[r]) for r in range(R)]
        tdist.all_reduce(partials)
        return [h_mid[r] + partials[r] for r in range(R)]


class TPShardCore(nn.Module):
    def __init__(self, config, devices, meta_init=False):
        super().__init__()
        self.config = config
        self.devices = [str(d) for d in devices]
        self.R = len(self.devices)
        self.first_device = self.devices[0]
        self.last_device = self.devices[-1]
        self.hidden = int(getattr(config, "hidden_size", config.n_embd))
        self.num_heads = int(config.n_head)
        self.head_dim = self.hidden // self.num_heads
        self.local_heads = self.num_heads // self.R
        self.max_positions = int(getattr(config, "n_positions", 1024))
        self.device_map = {}
        dtype = torch.bfloat16

        self.wte = nn.ModuleList()
        self.wpe = nn.ModuleList()
        self.ln_f = nn.ModuleList()
        for dev in self.devices:
            with _ctx(meta_init, dev):
                emb = nn.Embedding(config.vocab_size, self.hidden)
                pos = nn.Embedding(self.max_positions, self.hidden)
                lnf = nn.LayerNorm(self.hidden, eps=config.layer_norm_epsilon)
                self.wte.append(emb)
                self.wpe.append(pos)
                self.ln_f.append(lnf)

        self.h = nn.ModuleList()
        for i in range(int(config.n_layer)):
            layer = TPShardLayer(config, self.devices, meta_init=meta_init)
            layer.layer_idx = i
            self.h.append(layer)

        self._kbufs = None
        self._vbufs = None
        self._kv_batch = None
        self._cross_k = None
        self._cross_v = None
        self._cross_mask = None

    # ---------- helpers ----------
    def _ensure_kv(self, B):
        if self._kbufs is not None and self._kv_batch == B:
            return
        self._kbufs = None
        self._vbufs = None
        lh, hd, maxp = self.local_heads, self.head_dim, self.max_positions
        self._kbufs = []
        self._vbufs = []
        for layer_i in range(len(self.h)):
            kb_layer = []
            vb_layer = []
            for r, dev in enumerate(self.devices):
                kv = torch.empty((B, lh, maxp, hd), dtype=torch.bfloat16, device=dev)
                vv = torch.empty((B, lh, maxp, hd), dtype=torch.bfloat16, device=dev)
                kb_layer.append(kv)
                vb_layer.append(vv)
            self._kbufs.append(kb_layer)
            self._vbufs.append(vb_layer)
        self._kv_batch = B

    def _to_rank0_list(self, x0):
        x0 = x0.contiguous()
        outs = [x0]
        for dev in self.devices[1:]:
            outs.append(torch.empty_like(x0, device=dev))
        tdist.broadcast(outs, root=0)
        return outs

    def _build_cross_kv(self, encoder_hidden_states, encoder_attention_mask, B):
        if encoder_hidden_states is None:
            raise ValueError("TP GPT2 core requires encoder_hidden_states for cross attention")
        if encoder_hidden_states.device != torch.device(self.devices[0]):
            encoder_hidden_states = encoder_hidden_states.to(self.devices[0])
        enc_list = self._to_rank0_list(encoder_hidden_states)
        Lenc = enc_list[0].shape[1]

        if encoder_attention_mask is None:
            em_list = None
        else:
            em = encoder_attention_mask
            if em.device != torch.device(self.devices[0]):
                em = em.to(self.devices[0])
            em = em.to(dtype=torch.bfloat16)
            if em.dim() == 2:
                em = (1.0 - em) * torch.finfo(torch.bfloat16).min
                em = em[:, None, None, :]
            elif em.dim() == 3:
                em = (1.0 - em) * torch.finfo(torch.bfloat16).min
                em = em[:, None, :, :]
            em_list = self._to_rank0_list(em)

        lh, hd, D = self.local_heads, self.head_dim, self.local_heads * self.head_dim
        self._cross_k = []
        self._cross_v = []
        for layer in self.h:
            kl, vl = [], []
            for r in range(self.R):
                kv = layer.cross_kv[r](enc_list[r])
                k, v = kv.split(D, dim=2)
                k = k.view(B, Lenc, lh, hd).permute(0, 2, 1, 3).contiguous()
                v = v.view(B, Lenc, lh, hd).permute(0, 2, 1, 3).contiguous()
                kl.append(k)
                vl.append(v)
            self._cross_k.append(kl)
            self._cross_v.append(vl)
        self._cross_mask = em_list
        del enc_list, em_list

    # ---------- forward ----------
    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        if use_cache is None:
            use_cache = getattr(self.config, "use_cache", True)
        if input_ids is None:
            raise ValueError("TP core currently only supports input_ids")
        dev0 = self.devices[0]
        if input_ids.device != torch.device(dev0):
            input_ids = input_ids.to(dev0)
        B, q_len = input_ids.shape
        if past_key_values is not None and past_key_values[0] is not None:
            past_len = past_key_values[0][0].shape[2]
        else:
            past_len = 0
        cur_len = past_len + q_len

        if position_ids is None:
            position_ids = torch.arange(past_len, cur_len, dtype=torch.long, device=dev0).unsqueeze(0)
        else:
            position_ids = position_ids.to(dev0)
            if position_ids.dim() == 1:
                position_ids = position_ids.unsqueeze(0)
            if position_ids.shape[0] == 1 and B > 1:
                position_ids = position_ids.expand(B, -1)

        self._ensure_kv(B)

        # hidden states: rank 0 embeds, broadcast
        h0 = self.wte[0](input_ids) + self.wpe[0](position_ids)
        h_list = self._to_rank0_list(h0)

        # additive attention mask (self-attn), broadcast once per step
        if attention_mask is not None:
            am = attention_mask
            if am.device != torch.device(dev0):
                am = am.to(dev0)
            am = am.view(B, -1).to(dtype=torch.bfloat16)
            am = (1.0 - am) * torch.finfo(torch.bfloat16).min
            am0 = am[:, None, None, :]
            am_list = self._to_rank0_list(am0)
        else:
            am_list = None

        # causal keep mask only when q_len > 1 (decode has q_len == 1: all visible)
        if q_len > 1:
            base = torch.ones((q_len, cur_len), dtype=torch.bool, device=dev0)
            base = base.tril(diagonal=past_len)
            causal_keep_list = [base.to(dev) for dev in self.devices]
        else:
            causal_keep_list = None

        scale_t_list = [
            torch.full([], self.head_dim ** 0.5, dtype=torch.bfloat16, device=dev)
            for dev in self.devices
        ]
        min_t_list = [
            torch.full([], torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=dev)
            for dev in self.devices
        ]

        # cross K/V cache: computed once at the first step of each request
        if past_len == 0 or self._cross_k is None:
            self._build_cross_kv(encoder_hidden_states, encoder_attention_mask, B)

        if output_hidden_states:
            all_hidden_states = ()
        else:
            all_hidden_states = None

        for i, layer in enumerate(self.h):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (h_list[0],)
            h_list = layer(
                h_list,
                self._kbufs[i],
                self._vbufs[i],
                past_len,
                cur_len,
                causal_keep_list,
                am_list,
                self._cross_k[i],
                self._cross_v[i],
                self._cross_mask,
                scale_t_list,
                min_t_list,
            )

        last_hidden = self.ln_f[0](h_list[0])
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (last_hidden,)

        presents = None
        if use_cache:
            presents = tuple(
                (
                    self._kbufs[i][0][:, :, :cur_len, :],
                    self._vbufs[i][0][:, :, :cur_len, :],
                )
                for i in range(len(self.h))
            )
        return {
            "last_hidden_state": last_hidden,
            "past_key_values": presents,
            "hidden_states": all_hidden_states if output_hidden_states else None,
            "attentions": None,
            "cross_attentions": None,
        }


class TPShardedGPT2LMHeadModel(GPT2LMHeadModel):
    def __init__(self, config, core, lm_head, devices):
        GPT2PreTrainedModel.__init__(self, config)
        self.transformer = core
        self.lm_head = lm_head
        self.model_parallel = True
        self.devices = [str(d) for d in devices]
        self.tp_devices = list(self.devices)
        self._tp_first_device = self.devices[0]
        self._tp_dtype = torch.bfloat16
        core.model_parallel = True
        core._devices_for_bc = self.devices[1:]

    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        out = self.transformer(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        hidden = out["last_hidden_state"]
        if hidden.device != self.lm_head.weight.device:
            hidden = hidden.to(self.lm_head.weight.device)
        logits = self.lm_head(hidden)
        return CausalLMOutputWithCrossAttentions(
            loss=None,
            logits=logits,
            past_key_values=out["past_key_values"],
            hidden_states=out["hidden_states"],
            attentions=None,
            cross_attentions=None,
        )
