"""
DC (Dynamic Connection) attention for local layers in vLLM.

Uses model-internal KV cache (not vLLM's PagedAttention).
Implements the full DC weight projection (cross-head mixing) on attention
logits and probs.

Faithfully replicates the original DynamicWeightProjection parameter
structure for checkpoint loading compatibility.

Integration with VLLM_COMPILE:
  - DCLocalAttention registers itself in static_forward_context
  - The core DC attention is wrapped as a custom op (opaque to torch.compile)
  - QKV projection, RoPE, norms live outside the custom op and ARE compiled
"""

import math

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import get_current_vllm_config
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.utils.torch_utils import direct_register_custom_op

from .kv_shift import KVShiftVLLM
from .triton_dc_attention import (
    _dc_logits_kernel,
    _dc_mix_softmax_kernel,
    _dc_v_output_kernel,
)
from .mudd import RMSnormVLLM


# ---------------------------------------------------------------------------
# Original helper modules
# ---------------------------------------------------------------------------
class DCRMSNorm(nn.Module):
    """RMSNorm without learned scale (matches original RMSnorm(use_scale=False))."""

    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.epsilon)


class CrossHeadProjection(nn.Module):
    """Placeholder for weight compatibility. use_sw=False means no parameters."""

    def __init__(self, mode, num_heads=32, use_sw=False, dtype=None):
        super().__init__()
        self.mode = mode
        self.use_sw = use_sw
        self.num_heads = num_heads
        if self.use_sw:
            self.w = nn.Parameter(
                torch.zeros(1, num_heads, num_heads, dtype=dtype))


# ---------------------------------------------------------------------------
# Exact DynamicWeightProjection from original DCFormer
# ---------------------------------------------------------------------------
class DynamicWeightProjection(nn.Module):
    """Faithfully replicates the original DynamicWeightProjection.

    Parameter names and shapes match the original checkpoint exactly.
    """

    def __init__(
        self,
        num_heads=32,
        num_groups=1,
        query_input_dim=2048,
        dynamic_squeeze_ratio=16,
        dynamic_w_hidden_dim=128,
        dtype=None,
        use_sw=False,
        dc_share_prepost_dw_hidden=True,
        query_wise=True,
        key_wise=False,
        qk_separate=True,
        use_dd_bias=False,
        use_qkw_bias=True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_groups = num_groups
        self.query_input_dim = query_input_dim
        self.dynamic_squeeze_ratio = dynamic_squeeze_ratio
        self.dynamic_w_hidden_dim = dynamic_w_hidden_dim
        self.dw_hidden_activation = nn.GELU()
        self.num_heads_per_group = num_heads // num_groups
        self.dw_activation = nn.Tanh()
        self.dw1_norm = DCRMSNorm()
        self.use_sw = use_sw
        self.dc_share_prepost_dw_hidden = dc_share_prepost_dw_hidden
        self.pre_proj = CrossHeadProjection('pre', num_heads=num_heads,
                                            use_sw=use_sw, dtype=dtype)
        self.post_proj = CrossHeadProjection('post', num_heads=num_heads,
                                             use_sw=use_sw, dtype=dtype)

        dynamic_hidden_dim = self.num_heads_per_group // dynamic_squeeze_ratio
        self.dynamic_hidden_dim = dynamic_hidden_dim

        self.qk_separate = qk_separate
        self.key_wise = key_wise
        self.query_wise = query_wise
        self.C = 2 if qk_separate else 4
        self.qk = sum([key_wise, query_wise]) if qk_separate else 1
        self.use_dd_bias = use_dd_bias
        self.use_qkw_bias = use_qkw_bias

        G = num_groups
        K = dynamic_w_hidden_dim
        M = self.num_heads_per_group
        I = dynamic_hidden_dim * 2
        self.P = 2 if dc_share_prepost_dw_hidden else 1

        self.dw1 = nn.Parameter(
            torch.zeros(query_input_dim, G * self.qk, self.C, K, dtype=dtype))
        self.qkw = nn.Parameter(
            torch.zeros(G * self.qk, self.C // self.P,
                        K * self.P, I * self.P, M, dtype=dtype))
        self.dd = nn.Parameter(
            torch.zeros(query_input_dim, G * self.qk,
                        self.num_heads_per_group * self.C, dtype=dtype))
        if use_dd_bias:
            self.dd_bias = nn.Parameter(
                torch.zeros(self.num_heads_per_group * self.C))
        if use_qkw_bias:
            self.w1_bias = nn.Parameter(torch.zeros(1, I, M))
            self.w2_bias = nn.Parameter(torch.zeros(1, I, M))

        self._dw_m: Optional[torch.Tensor] = None
        self._qkw_m: Optional[torch.Tensor] = None
        self._qkw_bias: Optional[torch.Tensor] = None
        self._sw: Optional[torch.Tensor] = None
        self._cached_dtype: Optional[torch.dtype] = None

    def _apply(self, fn):
        """Invalidate cached merged weights when module is moved/cast."""
        self._dw_m = None
        self._qkw_m = None
        self._qkw_bias = None
        self._sw = None
        self._cached_dtype = None
        return super()._apply(fn)

    def merge_weights(self):
        """Merge weights into fused projections for efficient decode."""
        D = self.query_input_dim
        device = self.dw1.device
        dtype = self.dw1.dtype

        self._dw_m = torch.cat(
            [self.dw1.reshape(D, -1), self.dd.reshape(D, -1)], dim=-1
        ).to(device)

        self._qkw_m = self.qkw.reshape(
            self.C // self.P * self.qk,
            self.dynamic_w_hidden_dim * self.P, -1
        ).to(device)

        if self.use_qkw_bias:
            self._qkw_bias = torch.cat(
                [self.w1_bias, self.w2_bias], dim=0
            ).reshape(-1, self.w1_bias.shape[-1]).to(device)

        if self.use_sw:
            self._sw = (
                torch.stack([self.pre_proj.w, self.post_proj.w]).squeeze(1)
                + torch.eye(self.num_heads, dtype=dtype, device=device)
            )
        else:
            self._sw = torch.eye(
                self.num_heads, dtype=dtype, device=device
            ).unsqueeze(0).expand(2, -1, -1).contiguous()

    def compute_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Compute DC cross-head mixing matrices.

        Precision note: the original model computes all DC weight projections
        in the model dtype (float16/bfloat16), NOT float32.  We match that
        here for exact alignment.

        Args:
            x: [B, T, D] hidden states

        Returns:
            qw: [B, T, 2, N, N] (pre, post) mixing matrices
        """
        if self._dw_m is None:
            self.merge_weights()

        B, T, D = x.shape
        N = self.num_heads
        I = self.dynamic_hidden_dim
        qk = self.qk
        dt = x.dtype

        if self._cached_dtype != dt:
            self._dw_m_c = self._dw_m.to(dt)
            self._qkw_m_c = self._qkw_m.to(dt)
            self._sw_c = self._sw.to(dt)
            if self.use_qkw_bias:
                self._qkw_bias_c = self._qkw_bias.to(dt).reshape(-1)
            if self.use_dd_bias:
                self._dd_bias_c = self.dd_bias[None, None].to(dt)
            self._cached_dtype = dt
        dw_m = self._dw_m_c
        qkw_m = self._qkw_m_c
        sw = self._sw_c

        dwdd = torch.matmul(x, dw_m)

        dw_hidden_size = qk * 2 * N * (2 * I)
        dd_size = qk * 2 * N * 1
        dw_hidden, dd = dwdd.split([dw_hidden_size, dd_size], dim=-1)

        if self.use_dd_bias:
            dd = dd + self._dd_bias_c

        dw_hidden = dw_hidden.view(
            B, T, qk if self.dc_share_prepost_dw_hidden else 2 * qk, -1)

        dw = torch.einsum(
            'BTCK,CKM->BTCM',
            self.dw_hidden_activation(dw_hidden),
            qkw_m)

        if self.use_qkw_bias:
            dw = dw + self._qkw_bias_c

        P = self.P
        if self.dc_share_prepost_dw_hidden:
            # einops: 'B T G (C P I N) -> B T P G (C I) N'
            dw = dw.view(B, T, qk, 2, P, I, N)
            dw = dw.permute(0, 1, 4, 2, 3, 5, 6).contiguous()
            dw = dw.reshape(B, T, P, qk, 2 * I, N)
        else:
            # einops: 'B T (P G) (I N) -> B T P G I N'
            dw = dw.view(B, T, P, qk, 2 * I, N)

        w1, w2 = dw.split(I, dim=-2)
        w1 = self.dw1_norm(w1)

        qkdd = self.dw_activation(dd.view(B, T, 2, qk, N))

        # Original applies qw via transposed multiplication: new[m]=sum_n(qw[n,m]*old[n])
        # i.e. qw^T @ old.  Since vLLM applies qw directly (qw @ old), we build
        # the transposed matrix here by swapping w1↔w2 index roles.
        qkw = (torch.einsum('BTPJIM,BTPJIN->BTPJNM', w1, w2)
               + torch.diag_embed(qkdd))

        if self.query_wise and self.key_wise:
            qw, _ = qkw.unbind(3)
        elif self.query_wise:
            qw = qkw.squeeze(3)
        else:
            qw = qkw.squeeze(3)

        qw = qw + sw

        return qw


# ---------------------------------------------------------------------------
# DC Local Attention with custom op integration
# ---------------------------------------------------------------------------
class DCLocalAttention(nn.Module):
    """DC attention for local layers.

    Key properties:
    - Local layers have num_kv_heads == num_q_heads (no GQA)
    - Cross-head mixing via DynamicWeightProjection
    - Model-internal KV cache (ring buffer, not PagedAttention)
    - Registered in static_forward_context as custom op for VLLM_COMPILE
    - Supports separate wq/wk/wv for MUDD layers
    - Supports KVShift for token-level K,V mixing
    """

    def __init__(self, config, layer_idx, prefix="",
                 max_num_seqs=256, max_seq_len=512):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.prefix = prefix

        num_heads = config.num_attention_heads
        head_dim = config.head_dim
        hidden_size = config.hidden_size
        window_size = config.window_size

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.window_size = window_size
        self.max_seq_len = min(max_seq_len, 2 * window_size)
        self.max_num_seqs = max_num_seqs
        self.head_size = num_heads * head_dim
        self.scaling = head_dim ** -0.5

        # QKV projection — separate wq/wk/wv for MUDD layers, fused wqkv otherwise
        self.use_mudd = getattr(config, 'dense_conn', False) and config.use_mudds[layer_idx]
        if self.use_mudd:
            self.wq = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
            self.wk = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
            self.wv = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        else:
            total_head_dim = 3 * num_heads * head_dim
            self.wqkv = nn.Linear(hidden_size, total_head_dim, bias=False)
        self.wo = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        # RoPE — maxtext with rope_half rotates only the first D/2 dims.
        # maxtext computes freq = base^(-2i/D) using full head_dim D,
        # but vLLM's partial_rotary_factor halves D to rotary_dim and
        # computes freq = theta^(-2i/rotary_dim).  To compensate:
        #   sqrt(base)^(-2i/rotary_dim) == base^(-2i/D)   (since rotary_dim = D/2)
        theta = getattr(config, "rope_theta", 10000.0)
        rope_cfg = {
            "rope_type": "default",
            "factor": 1.0,
            "rope_theta": theta,
        }
        if getattr(config, "rope_half", False):
            rope_cfg["partial_rotary_factor"] = 0.5
            rope_cfg["rope_theta"] = theta ** 0.5
        self.rotary_emb = get_rope(
            head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=rope_cfg,
            is_neox_style=True,
        )

        # QK norm — original uses RMSnorm (lowercase) which stays in input dtype.
        # Weights already have +1 applied by load_weights, so direct_scale=True.
        self.q_norm = RMSnormVLLM(
            hid_dim=head_dim, epsilon=config.rms_norm_eps,
            direct_scale=True,
        )
        self.k_norm = RMSnormVLLM(
            hid_dim=head_dim, epsilon=config.rms_norm_eps,
            direct_scale=True,
        )

        # Exact original DynamicWeightProjection
        self.dyn_w_proj = DynamicWeightProjection(
            num_heads=num_heads,
            num_groups=1,
            query_input_dim=hidden_size,
            dynamic_squeeze_ratio=num_heads // 2,
            dynamic_w_hidden_dim=num_heads * 4,
            use_sw=getattr(config, 'use_sw', False),
            dc_share_prepost_dw_hidden=getattr(
                config, 'dc_share_prepost_dw_hidden', True),
            query_wise=getattr(config, 'query_wise', True),
            key_wise=getattr(config, 'key_wise', False),
            qk_separate=getattr(config, 'qk_separate', True),
            use_dd_bias=getattr(config, 'use_dd_bias', False),
            use_qkw_bias=getattr(config, 'use_qkw_bias', True),
        )

        # Dummy buffer for custom op arguments (stable address for CUDA graphs)
        self.register_buffer(
            '_empty_sentinel', torch.empty(0), persistent=False)

        # KV shift (applied after projection, before QK norm / RoPE)
        self.kv_shift = None
        self._kv_shift_prefix = ""
        if getattr(config, 'use_kv_shift', False):
            self.kv_shift = KVShiftVLLM(
                config, layer_idx,
                max_num_seqs=max_num_seqs,
                num_kv_heads=num_heads,
                head_dim=head_dim,
            )
            self._kv_shift_prefix = f"{prefix}.kv_shift"

        # Fixed-size sliding window KV cache — independent of vLLM's paged
        # cache management.  Using register_buffer so addresses are stable
        # across CUDA Graph captures (reduce-overhead / max-autotune).
        self.register_buffer('k_cache', torch.zeros(
            max_num_seqs, num_heads, self.max_seq_len, head_dim),
            persistent=False)
        self.register_buffer('v_cache', torch.zeros(
            max_num_seqs, num_heads, self.max_seq_len, head_dim),
            persistent=False)

        self.register_buffer('_pos_k', torch.arange(
            self.max_seq_len, dtype=torch.long,
        ).view(1, 1, 1, self.max_seq_len), persistent=False)
        self.register_buffer('_max_batch_idx', torch.arange(
            max_num_seqs, dtype=torch.long), persistent=False)

        # Workspace buffers for Triton attention kernels
        self.register_buffer('_logits_buf', torch.zeros(
            max_num_seqs, num_heads, self.max_seq_len, dtype=torch.float16),
            persistent=False)
        self.register_buffer('_mixed_buf', torch.zeros(
            max_num_seqs, num_heads, self.max_seq_len, dtype=torch.float16),
            persistent=False)
        self._triton_block_s = 128

        # Register in static_forward_context for custom op access.
        # Determine `use_direct_call`: in eager mode (no compile) we bypass
        # the dispatcher to skip ~10–30 µs/layer of overhead per call.
        # In compile mode we keep going through `torch.ops.vllm.dc_attn_core`
        # so Inductor sees the opaque boundary.
        self.use_direct_call = True
        if prefix:
            vllm_config = get_current_vllm_config()
            compilation_config = vllm_config.compilation_config
            if prefix in compilation_config.static_forward_context:
                raise ValueError(f"Duplicate layer name: {prefix}")
            compilation_config.static_forward_context[prefix] = self
            if self.kv_shift is not None:
                compilation_config.static_forward_context[
                    self._kv_shift_prefix] = self.kv_shift
            from vllm.config import CompilationMode
            self.use_direct_call = (
                compilation_config.mode == CompilationMode.NONE
            )

    def _get_batch_info(self, attn_metadata, num_tokens, device):
        """Extract batch structure from attn_metadata, or use graph buffers."""
        if getattr(self, '_graph_active', False):
            return self._graph_qsl, self._graph_seq_lens

        if attn_metadata is None:
            return (torch.tensor([0, num_tokens], device=device),
                    torch.tensor([num_tokens], device=device))

        if isinstance(attn_metadata, dict):
            for v in attn_metadata.values():
                if hasattr(v, 'query_start_loc') and v.query_start_loc is not None:
                    return v.query_start_loc, v.seq_lens
            return (torch.tensor([0, num_tokens], device=device),
                    torch.tensor([num_tokens], device=device))

        if hasattr(attn_metadata, 'query_start_loc') and attn_metadata.query_start_loc is not None:
            return attn_metadata.query_start_loc, attn_metadata.seq_lens

        return (torch.tensor([0, num_tokens], device=device),
                torch.tensor([num_tokens], device=device))

    def _decode_triton_core(self, positions, q, k, v, pre_w, post_w,
                            seq_lens, num_reqs, out):
        """Decode path: cache writes + 3 Triton kernels.

        Writes attention output into the pre-allocated ``out`` buffer (shape
        ``[num_tokens, N*D]``).  ``out`` is allocated by the caller so its
        address is stable for CUDA Graph capture and Inductor can fuse
        the downstream ``self.wo(out)`` in the compiled graph.
        """
        B = min(num_reqs, self.max_num_seqs)
        N = self.num_heads
        D = self.head_dim
        S = self.max_seq_len

        pos_wrapped = positions[:B] % S

        # NOTE: cache writes are fused into the Triton kernels below.
        # _dc_logits_kernel writes k into k_cache[b,n,pos_wrapped,:] before
        # reading; _dc_v_output_kernel writes v into v_cache the same way.
        k_cache = self.k_cache  # full [max_B, N, S, D]
        v_cache = self.v_cache

        BS = self._triton_block_s
        q_b = q[:B]
        k_b = k[:B]
        v_b = v[:B]
        positions_b = positions[:B]
        seq_lens_b = seq_lens[:B]
        out_b = out[:B]

        _dc_logits_kernel[(B * N,)](
            q_b, k_b, pos_wrapped, k_cache, self._logits_buf,
            self.scaling,
            N=N, S=S, D=D,
            stride_kv_b=k_cache.stride(0),
            stride_kv_n=k_cache.stride(1),
            BLOCK_S=BS,
            num_warps=4,
        )

        _dc_mix_softmax_kernel[(B,)](
            self._logits_buf, pre_w[:B], post_w[:B], self._mixed_buf,
            positions_b, seq_lens_b,
            N=N, S=S, WINDOW=self.window_size,
            BLOCK_S=BS,
            num_warps=16,
        )

        _dc_v_output_kernel[(B * N,)](
            self._mixed_buf, v_b, pos_wrapped, v_cache, out_b,
            N=N, S=S, D=D,
            stride_kv_b=v_cache.stride(0),
            stride_kv_n=v_cache.stride(1),
            BLOCK_S=BS,
            num_warps=4,
        )

    def _prefill_loop_core(self, positions, hidden_states, q, k, v,
                           pre_w_all, post_w_all,
                           query_start_loc, seq_lens, num_reqs, out):
        """Prefill/mixed path: for-loop per request (not perf critical).

        Writes attention output into ``out[start:end]`` for each request,
        avoiding any allocation inside the op.

        pre_w_all/post_w_all: [num_tokens, N, N] per-token mixing matrices
        pre-computed outside this op so compute_weights gets compiled.
        """
        N = self.num_heads
        D = self.head_dim
        S = self.max_seq_len
        dt = hidden_states.dtype

        for i in range(num_reqs):
            start = int(query_start_loc[i].item())
            end = int(query_start_loc[i + 1].item())
            q_len = end - start
            total_len = int(seq_lens[i].item())
            context_len = total_len - q_len

            req_slot = i % self.max_num_seqs
            if context_len == 0:
                self.k_cache[req_slot].zero_()
                self.v_cache[req_slot].zero_()

            pos_i = positions[start:end]
            pos_wrapped = pos_i % S
            self.k_cache[req_slot, :, pos_wrapped] = (
                k[start:end].transpose(0, 1).to(self.k_cache.dtype))
            self.v_cache[req_slot, :, pos_wrapped] = (
                v[start:end].transpose(0, 1).to(self.v_cache.dtype))

            kv_len = min(total_len, S)
            k_full = self.k_cache[req_slot, :, :kv_len].to(dt)
            v_full = self.v_cache[req_slot, :, :kv_len].to(dt)

            pre_w = pre_w_all[start:end]   # [q_len, N, N]
            post_w = post_w_all[start:end]  # [q_len, N, N]

            q_t = q[start:end].transpose(0, 1)
            logits = torch.matmul(q_t, k_full.transpose(-1, -2)) * self.scaling

            pos_q = pos_i.unsqueeze(-1)
            pos_k = torch.arange(kv_len, device=pos_q.device).unsqueeze(0)
            mask = ((pos_k <= pos_q) &
                    ((pos_q - pos_k) < self.window_size)).unsqueeze(0)

            min_val = torch.finfo(dt).min

            logits = torch.bmm(pre_w,
                               logits.permute(1, 0, 2)).permute(1, 0, 2)
            logits = logits.masked_fill(~mask, min_val)
            probs = F.softmax(logits, dim=-1)

            probs = torch.bmm(post_w,
                              probs.permute(1, 0, 2)).permute(1, 0, 2)

            attn_out = torch.matmul(probs, v_full)
            attn_out = attn_out.transpose(0, 1).reshape(q_len, -1)
            out[start:end].copy_(attn_out.to(dt))

    def dc_attn_core_impl(self, positions, q, k, v, pre_w, post_w, out):
        """Core DC attention dispatched by custom op.

        Reads batch info from forward_context, handles decode/prefill.
        Writes the result into the pre-allocated ``out`` buffer; allocation
        of ``out`` happens in the compiled graph so Inductor can fuse it
        with downstream ops (``self.wo``, residual, norm).

        pre_w/post_w: [num_tokens, N, N] per-token mixing matrices
        (pre-computed by compute_weights in the compiled graph).
        """
        num_tokens = positions.shape[0]

        forward_context: ForwardContext = get_forward_context()
        attn_metadata = (forward_context.attn_metadata
                         if forward_context else None)
        query_start_loc, seq_lens = self._get_batch_info(
            attn_metadata, num_tokens, q.device)
        num_reqs = seq_lens.shape[0]

        is_pure_decode = (num_tokens == num_reqs)

        if is_pure_decode:
            self._decode_triton_core(
                positions, q, k, v, pre_w, post_w, seq_lens, num_reqs, out)
        else:
            self._prefill_loop_core(
                positions, q, q, k, v, pre_w, post_w,
                query_start_loc, seq_lens,
                min(num_reqs, self.max_num_seqs), out)

    def forward(self, positions, hidden_states, xq=None, xk=None, xv=None):
        """Forward pass.

        Pipeline order (matching original):
          1. QKV projection
          2. KV shift (gates from pre-projection hidden states)
          3. QK norm
          4. RoPE
          5. compute_weights (compiled by Inductor — ~15 ops fused)
          6. dc_attn_core custom op (cache + Triton or prefill loop)
          7. wo (compiled by Inductor — fused with residual/norm)
        """
        num_tokens = hidden_states.shape[0]
        N = self.num_heads
        D = self.head_dim

        if self.use_mudd and xq is not None:
            q = self.wq(xq)
            k = self.wk(xk if xk is not None else xq)
            v = self.wv(xv if xv is not None else (xk if xk is not None else xq))
            dc_hidden = xq
            shift_hidden_k = xk if xk is not None else xq
            shift_hidden_v = xv if xv is not None else shift_hidden_k
        else:
            qkv = self.wqkv(hidden_states)
            q, k, v = qkv.split([self.head_size] * 3, dim=-1)
            dc_hidden = hidden_states
            shift_hidden_k = hidden_states
            shift_hidden_v = hidden_states

        # KV shift: after projection, before QK norm and RoPE (matches original)
        if self.kv_shift is not None:
            k_r = k.view(num_tokens, N, D)
            v_r = v.view(num_tokens, N, D)
            if self._kv_shift_prefix:
                k_r, v_r = torch.ops.vllm.kv_shift(
                    k_r, v_r, shift_hidden_k, shift_hidden_v,
                    self._empty_sentinel, self._empty_sentinel,
                    self._kv_shift_prefix)
            else:
                forward_context: ForwardContext = get_forward_context()
                attn_metadata = forward_context.attn_metadata if forward_context else None
                qsl, sl = self._get_batch_info(attn_metadata, num_tokens, k.device)
                k_r, v_r = self.kv_shift(
                    k_r, v_r, shift_hidden_k, qsl, sl,
                    hidden_v=shift_hidden_v,
                )
            k = k_r.view(num_tokens, self.head_size)
            v = v_r.view(num_tokens, self.head_size)

        # QK norm
        q = q.view(num_tokens, N, D)
        k = k.view(num_tokens, N, D)
        q = self.q_norm(q).view(num_tokens, self.head_size)
        k = self.k_norm(k).view(num_tokens, self.head_size)

        # RoPE
        q, k = self.rotary_emb(positions, q, k)

        q = q.view(num_tokens, N, D)
        k = k.view(num_tokens, N, D)
        v = v.view(num_tokens, N, D)

        # compute_weights — in the compiled subgraph, fused by Inductor
        qw = self.dyn_w_proj.compute_weights(dc_hidden.unsqueeze(1))
        pre_w = qw[:, 0, 0].contiguous()   # [num_tokens, N, N]
        post_w = qw[:, 0, 1].contiguous()  # [num_tokens, N, N]

        # Pre-allocate output OUTSIDE the custom op, like vLLM does for
        # `unified_attention_with_output`.  Inductor can then schedule
        # this `empty` together with the downstream `self.wo(attn_out)`,
        # and the address is stable across CUDA Graph captures.
        attn_out = torch.empty(num_tokens, N * D,
                               device=q.device, dtype=q.dtype)

        # Core attention as a single cudagraph_unsafe custom op.
        #   - eager mode (use_direct_call=True): skip the dispatcher to
        #     save ~10–30 µs/layer of overhead.
        #   - compile mode: route through `torch.ops.vllm.dc_attn_core` so
        #     Inductor sees an opaque boundary and partitions only there.
        if self.use_direct_call or not self.prefix:
            self.dc_attn_core_impl(
                positions, q, k, v, pre_w, post_w, attn_out)
        else:
            torch.ops.vllm.dc_attn_core(
                positions, q, k, v, pre_w, post_w, attn_out, self.prefix)

        # wo — in the compiled subgraph, fused with residual/norm
        return self.wo(attn_out)


# ---------------------------------------------------------------------------
# Core DC attention custom op: batch dispatch + cache + Triton kernels.
#
# Design notes (mirrors vLLM's `unified_attention_with_output`):
#   * The output buffer ``attn_out`` is allocated by the caller and passed
#     in via ``mutates_args=["attn_out"]``.  Inductor can therefore fuse
#     the allocation with downstream ops (``self.wo(attn_out)``) instead
#     of treating the op as the producer of a fresh tensor.
#   * The op is tagged with ``torch._C.Tag.cudagraph_unsafe`` so when
#     ``use_inductor_graph_partition=True`` Inductor sees the entire model
#     graph for fusion and only carves out this op at codegen time.
#   * compute_weights() and wo() live OUTSIDE this op and ARE compiled.
# ---------------------------------------------------------------------------
def _dc_attn_core_op(
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pre_w: torch.Tensor,
    post_w: torch.Tensor,
    attn_out: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context: ForwardContext = get_forward_context()
    layer: DCLocalAttention = forward_context.no_compile_layers[layer_name]
    layer.dc_attn_core_impl(positions, q, k, v, pre_w, post_w, attn_out)


def _dc_attn_core_fake(
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pre_w: torch.Tensor,
    post_w: torch.Tensor,
    attn_out: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="dc_attn_core",
    op_func=_dc_attn_core_op,
    mutates_args=["attn_out"],
    fake_impl=_dc_attn_core_fake,
    tags=(torch._C.Tag.cudagraph_unsafe,),
)
