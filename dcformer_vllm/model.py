"""
DCFormer model for vLLM with MUDD, KVShift, and ME support.

Global layers: standard vLLM Attention (FlashAttention with GQA) + KVShift.
Local layers: custom DCLocalAttention with DC cross-head mixing + KVShift.
MUDD: Cross-layer dense connections with C=4 pathways (qkvr).
ME: DeepEmbeddingForMudd providing extra hidden states for MUDD.
"""

from collections.abc import Iterable
from typing import Optional

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.sequence import IntermediateTensors

from .config import DCFormerConfig
from .dc_attention import DCLocalAttention
from .kv_shift import KVShiftVLLM
from .mudd import (
    LayerCache,
    MultiwayDynamicDenseBlock,
    RMSnormVLLM,
)


# ---------------------------------------------------------------------------
# MLP (SwiGLU, same as Llama)
# ---------------------------------------------------------------------------
class DCFormerMLP(nn.Module):

    def __init__(self, hidden_size, intermediate_size, quant_config=None,
                 prefix=""):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


# ---------------------------------------------------------------------------
# Attention (Global layers — standard vLLM FlashAttention with GQA)
# ---------------------------------------------------------------------------
class DCFormerAttention(nn.Module):

    def __init__(self, config: DCFormerConfig, layer_idx: int,
                 cache_config=None, quant_config=None, prefix="",
                 max_num_seqs: int = 256):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        self.is_global = config.is_global_layer(layer_idx)
        self.use_mudd = config.dense_conn and config.use_mudds[layer_idx]

        num_q_heads, num_kv_heads, head_dim = config.get_layer_head_config(layer_idx)
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.hidden_size = config.hidden_size
        self.q_size = num_q_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.scaling = head_dim ** -0.5

        if self.use_mudd:
            self.wq = nn.Linear(config.hidden_size, self.q_size, bias=False)
            self.wk = nn.Linear(config.hidden_size, self.kv_size, bias=False)
            self.wv = nn.Linear(config.hidden_size, self.kv_size, bias=False)
        else:
            self.qkv_proj = QKVParallelLinear(
                hidden_size=config.hidden_size,
                head_size=head_dim,
                total_num_heads=num_q_heads,
                total_num_kv_heads=num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
        self.o_proj = RowParallelLinear(
            input_size=config.hidden_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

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

        self.use_qk_norm = config.use_qk_norm
        if self.use_qk_norm:
            self.q_norm = RMSnormVLLM(
                hid_dim=head_dim, epsilon=config.rms_norm_eps,
                direct_scale=True,
            )
            self.k_norm = RMSnormVLLM(
                hid_dim=head_dim, epsilon=config.rms_norm_eps,
                direct_scale=True,
            )

        sliding_window = None
        if not self.is_global:
            sliding_window = config.window_size * 2

        self.attn = Attention(
            num_q_heads,
            head_dim,
            self.scaling,
            num_kv_heads=num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )

        self.kv_shift = None
        self._kv_shift_prefix = ""
        if config.use_kv_shift:
            self.kv_shift = KVShiftVLLM(
                config, layer_idx,
                max_num_seqs=max_num_seqs,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
            self._kv_shift_prefix = f"{prefix}.kv_shift"
            self.register_buffer(
                '_empty_sentinel', torch.empty(0), persistent=False)
            if prefix:
                vllm_config = get_current_vllm_config()
                compilation_config = vllm_config.compilation_config
                compilation_config.static_forward_context[
                    self._kv_shift_prefix] = self.kv_shift

    def forward(self, positions, hidden_states, xq=None, xk=None, xv=None):
        num_tokens = hidden_states.shape[0]

        if self.use_mudd and xq is not None:
            q = self.wq(xq)
            k = self.wk(xk if xk is not None else xq)
            v = self.wv(xv if xv is not None else (xk if xk is not None else xq))
            shift_hidden_k = xk if xk is not None else xq
            shift_hidden_v = xv if xv is not None else shift_hidden_k
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            shift_hidden_k = hidden_states
            shift_hidden_v = hidden_states

        if self.kv_shift is not None:
            k_r = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            v_r = v.view(num_tokens, self.num_kv_heads, self.head_dim)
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
            k = k_r.view(num_tokens, self.kv_size)
            v = v_r.view(num_tokens, self.kv_size)

        if self.use_qk_norm:
            q = q.view(-1, self.num_q_heads, self.head_dim)
            k = k.view(-1, self.num_kv_heads, self.head_dim)
            q = self.q_norm(q).view(-1, self.q_size)
            k = self.k_norm(k).view(-1, self.kv_size)

        q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output

    def _get_batch_info(self, attn_metadata, num_tokens, device):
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


# ---------------------------------------------------------------------------
# Decoder Layer
# ---------------------------------------------------------------------------
class DCFormerDecoderLayer(nn.Module):

    def __init__(self, vllm_config: VllmConfig, layer_idx: int, prefix=""):
        super().__init__()
        config: DCFormerConfig = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs

        self.layer_idx = layer_idx
        self.is_global = config.is_global_layer(layer_idx)
        self.use_mudd = config.dense_conn and config.use_mudds[layer_idx]
        self.C = len(config.dynamic_dense_type) if config.dense_conn else 1
        self.use_dcmha = getattr(config, 'use_dcmha', True)

        if self.is_global or not self.use_dcmha:
            self.self_attn = DCFormerAttention(
                config,
                layer_idx=layer_idx,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                max_num_seqs=max_num_seqs,
            )
        else:
            self.self_attn = DCLocalAttention(
                config,
                layer_idx=layer_idx,
                prefix=f"{prefix}.self_attn",
                max_num_seqs=max_num_seqs,
                max_seq_len=min(512, config.window_size * 2),
            )

        self.mlp = DCFormerMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

        if self.use_mudd:
            self.input_layernorm = nn.ModuleList([
                RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                for _ in range(self.C - 1)
            ])
        else:
            self.input_layernorm = RMSNorm(config.hidden_size,
                                           eps=config.rms_norm_eps)

        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, residual,
                mudd_pathways=None):
        """Forward pass.

        Args:
            positions: [num_tokens] position ids
            hidden_states: [num_tokens, D]
            residual: [num_tokens, D] or None
            mudd_pathways: tuple of C tensors each [num_tokens, D] when MUDD enabled
        """
        if self.use_mudd and mudd_pathways is not None:
            res = mudd_pathways[-1]
            if residual is not None:
                res = res + residual

            normed_xs = []
            for i, norm_fn in enumerate(self.input_layernorm):
                nx = norm_fn(mudd_pathways[i])
                normed_xs.append(nx)

            xq = normed_xs[0] if len(normed_xs) > 0 else res
            xk = normed_xs[1] if len(normed_xs) > 1 else xq
            xv = normed_xs[2] if len(normed_xs) > 2 else xk
            attn_out = self.self_attn(positions, xq, xq=xq, xk=xk, xv=xv)

            h = res + attn_out
            mlp_in = self.post_attention_layernorm(h)
            mlp_out = self.mlp(mlp_in)
            out = h + mlp_out
            return out, None
        else:
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(
                    hidden_states, residual)

            if self.is_global:
                hidden_states = self.self_attn(positions, hidden_states)
            else:
                hidden_states = self.self_attn(positions, hidden_states)

            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual)
            hidden_states = self.mlp(hidden_states)
            return hidden_states, residual


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    },
)
class DCFormerModel(nn.Module):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: DCFormerConfig = vllm_config.model_config.hf_config
        self.config = config

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size)
        else:
            from vllm.model_executor.models.utils import PPMissingLayer
            self.embed_tokens = PPMissingLayer()

        self.layers = nn.ModuleList([
            DCFormerDecoderLayer(
                vllm_config,
                layer_idx=i,
                prefix=f"{prefix}.layers.{i}",
            )
            for i in range(config.num_hidden_layers)
        ])

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            from vllm.model_executor.models.utils import PPMissingLayer
            self.norm = PPMissingLayer()

        # MUDD components
        self.dense_conn = config.dense_conn
        self.use_mudds = config.use_mudds
        self.C = len(config.dynamic_dense_type) if config.dense_conn else 1

        if self.dense_conn:
            self.dynamic_dense = nn.ModuleList()
            layer_num = 1
            for lidx in range(config.num_hidden_layers + 1):
                mtp_layer = False
                embed_per_group = config.embed_per_group if config.de_mudd_enable else 0
                if mtp_layer:
                    layer_num -= 1
                if self.use_mudds[lidx]:
                    layer_num += 1
                    self.dynamic_dense.append(
                        MultiwayDynamicDenseBlock(
                            config,
                            l=layer_num + embed_per_group,
                            last_layer=(lidx == config.num_hidden_layers),
                            mtp_layer=mtp_layer,
                        )
                    )
                else:
                    self.dynamic_dense.append(None)

            if config.mudd_prenorm:
                self.prenorm = nn.ModuleList([
                    RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                    if self.use_mudds[i] else None
                    for i in range(config.num_hidden_layers + 1)
                ])
            else:
                self.prenorm = None

            if config.mudd_postnorm:
                self.postnorm = nn.ModuleList([
                    RMSnormVLLM(
                        hid_dim=config.hidden_size,
                        epsilon=config.rms_norm_eps,
                        direct_scale=True,
                        norm_in_float32=True,
                    )
                    if self.use_mudds[i] else None
                    for i in range(config.num_hidden_layers + 1)
                ])
            else:
                self.postnorm = None

        # ME (DeepEmbeddingForMudd) — CPU-offloaded with CUDA graph support
        # Weights live on CPU (pinned). Lookup happens on CPU, results are
        # transferred to GPU registered buffers at fixed addresses so CUDA
        # graph replay can read updated values without re-recording.
        self.de_mudd_enable = config.de_mudd_enable
        self.mudd_num_extra_emb = config.mudd_num_extra_emb
        self.embed_per_group = config.embed_per_group
        self.group_indexes = config.group_indexes

        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
            or vllm_config.model_config.max_model_len
        )
        me_buf_dim0 = max(max_num_seqs, max_num_batched_tokens)

        # CPU pinned weights — populated by load_weights().
        self._de_cpu_weights: list[Optional[torch.Tensor]] = (
            [None] * self.mudd_num_extra_emb
            if self.de_mudd_enable and self.mudd_num_extra_emb > 0
            else []
        )

        # GPU result buffers — fixed addresses for CUDA graph compatibility.
        # Shape: [me_buf_dim0, hidden_size] per embedding.
        # me_buf_dim0 >= max(max_num_seqs, max_num_batched_tokens) to cover
        # both prefill (many tokens) and decode (many requests).
        for i in range(self.mudd_num_extra_emb if self.de_mudd_enable else 0):
            self.register_buffer(
                f'_me_buf_{i}',
                torch.zeros(me_buf_dim0, config.hidden_size),
                persistent=False,
            )
        self._me_buf_count = (
            self.mudd_num_extra_emb if self.de_mudd_enable else 0
        )

        # LayerCache for decode mode
        self._layer_cache: Optional[LayerCache] = None
        self._max_num_seqs = max_num_seqs

        # Compute max hidden count for MUDD tensor buffer
        if self.dense_conn:
            _mudd_hidden_count = 0
            for i in range(config.num_hidden_layers):
                if i == 0 or self.use_mudds[i]:
                    _mudd_hidden_count += 1
            self._max_mudd_L = _mudd_hidden_count + 1
        else:
            self._max_mudd_L = 0

        # Register in static_forward_context for custom op access
        self._layer_name = f"{prefix}.mudd_model" if prefix else "mudd_model"
        compilation_config = vllm_config.compilation_config
        compilation_config.static_forward_context[self._layer_name] = self

        # Add our custom ops as splitting ops for piecewise compilation.
        #
        # When `use_inductor_graph_partition=True` (preferred), Inductor sees
        # the full graph for fusion across layers and only partitions at
        # ops tagged `cudagraph_unsafe` (or listed here).  This is much
        # better for cross-layer kernel fusion than FX-level splitting.
        if compilation_config.splitting_ops is not None:
            for op_name in [
                "vllm::mudd_prepare",
                "vllm::mudd_mix",
                "vllm::mudd_state_update",
                "vllm::kv_shift",
                "vllm::dc_attn_core",
            ]:
                if op_name not in compilation_config.splitting_ops:
                    compilation_config.splitting_ops.append(op_name)

        # Prefer Inductor-driven graph partitioning so that surrounding ops
        # (qkv_proj, RMSNorm, residuals, compute_weights, wo, MLP) can be
        # fused across the cudagraph_unsafe attention/mudd/kv_shift ops.
        # vLLM's platform defaults force this to False, so we explicitly
        # enable it here for DCFormer.  Requires torch>=2.9.0.dev.
        from vllm.utils.torch_utils import is_torch_equal_or_newer
        if (not compilation_config.use_inductor_graph_partition
                and is_torch_equal_or_newer("2.9.0.dev")):
            compilation_config.use_inductor_graph_partition = True

    def _init_dummy_me_weights(self) -> None:
        """Create random CPU ME weights for dummy/benchmark mode."""
        if not self.de_mudd_enable or self.mudd_num_extra_emb == 0:
            return
        if any(w is not None for w in self._de_cpu_weights):
            return
        vocab = self.config.mudd_vocab_size or self.config.vocab_size
        D = self.config.hidden_size
        for i in range(self.mudd_num_extra_emb):
            w = torch.randn(vocab, D, dtype=torch.float32)
            try:
                w = w.pin_memory()
            except Exception:
                pass
            self._de_cpu_weights[i] = w

    def _get_me_bufs(self, num_tokens: int,
                     dtype: torch.dtype) -> Optional[list[torch.Tensor]]:
        """Return ME result buffers sliced to num_tokens.

        Buffers are allocated at the model's default dtype (vLLM wraps
        ``initialize_model`` with ``set_default_torch_dtype(model_config.dtype)``),
        so they already match the consumer dtype.  We only insert a cast
        when the dtype actually differs to avoid an unnecessary alloc/copy
        every decode step.
        """
        if self._me_buf_count == 0:
            return None
        results: list[torch.Tensor] = []
        for i in range(self._me_buf_count):
            buf = getattr(self, f'_me_buf_{i}')
            view = buf[:num_tokens]
            if view.dtype != dtype:
                view = view.to(dtype)
            results.append(view)
        return results

    def update_me_buffers(self, input_ids: torch.Tensor) -> None:
        """Compute ME embeddings on CPU and copy results into GPU buffers.

        Called OUTSIDE the CUDA graph context — either during eager forward
        or by the CudaGraphWrapper pre-replay hook.  Mirrors the minimal
        ``build_de_mudd_embeds`` pattern used in the standalone deploy script:
        a plain F.embedding lookup on the pinned CPU weight followed by a
        small H2D copy.  We deliberately avoid per-step ``pin_memory()``,
        side-stream allocation and stream context-switching: at decode batch
        sizes the result tensor is only a few KB and a blocking ``copy_``
        on the current stream is dominated by a single PCIe RTT (~5us).
        The previous "optimised" version paid ~50us per ME for pin_memory
        plus a Python stream context switch, which together added ~1-2 ms
        per step — large enough to cost ~1 token/s during decode.
        """
        if (not self._de_cpu_weights or not self.de_mudd_enable
                or not any(w is not None for w in self._de_cpu_weights)):
            return

        num = len(self._de_cpu_weights)
        num_tokens = input_ids.shape[0]

        ids_cpu = input_ids.cpu()

        for i in range(num):
            embed = torch.nn.functional.embedding(
                ids_cpu, self._de_cpu_weights[i])
            buf = getattr(self, f'_me_buf_{i}')
            # Blocking H2D from pageable memory: tiny (<= 2*hidden_size bytes
            # for batch=1 decode), and copy_ already handles dtype mismatch.
            buf[:num_tokens].copy_(embed)

    def _compute_me_embeddings(
        self,
        input_ids: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Optional[list[torch.Tensor]]:
        """Get ME embeddings — CUDA-graph-aware.

        During normal execution: runs CPU lookup and fills GPU buffers.
        During CUDA graph capture: skips CPU ops, returns pre-filled buffers
        so the graph records reads from fixed buffer addresses.
        """
        if self._me_buf_count == 0 or not self.de_mudd_enable:
            return None

        num_tokens = input_ids.shape[0]

        if torch.cuda.is_current_stream_capturing():
            return self._get_me_bufs(num_tokens, dtype)

        self.update_me_buffers(input_ids)
        return self._get_me_bufs(num_tokens, dtype)

    def _ensure_layer_cache(self, device, dtype):
        if self._layer_cache is None and self.dense_conn:
            self._layer_cache = LayerCache(
                max_num_seqs=self._max_num_seqs,
                num_hidden_layers=self.config.num_hidden_layers,
                model_dim=self.config.hidden_size,
                dilation=self.config.dilation_mudd,
                dtype=dtype,
                device=device,
            )


    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = (self.embed_tokens(input_ids)
                             if inputs_embeds is None else inputs_embeds)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        if not self.dense_conn:
            for layer in self.layers:
                hidden_states, residual = layer(positions, hidden_states, residual)
            if not get_pp_group().is_last_rank:
                return IntermediateTensors(
                    {"hidden_states": hidden_states, "residual": residual})
            hidden_states, _ = self.norm(hidden_states, residual)
            return hidden_states

        # MUDD-enabled path — restructured for torch.compile compatibility.
        # Non-compilable operations (ME, batch info, LayerCache) are inside
        # custom ops; compilable operations (norms, MLPs, projections) stay
        # in the Inductor-optimized graph.
        num_tokens = hidden_states.shape[0]
        D = hidden_states.shape[1]

        # ME + hiddens buffer via custom op (tensor creation is opaque to compiler)
        me_stacked, hiddens_buf = torch.ops.vllm.mudd_prepare(
            input_ids, hidden_states, self._me_buf_count, self._max_mudd_L,
            self._layer_name)

        x = hidden_states
        mudd_layer_count = 0

        # Initial hidden: embedding output (prenormed if needed)
        x_normed = (self.prenorm[0](x)
                     if (self.prenorm is not None and self.use_mudds[0])
                     else x)
        # Clone to prevent in-place corruption from fused_add_rms_norm
        hiddens_buf = torch.ops.vllm.mudd_state_update(
            x_normed.clone(), hiddens_buf, 0, self._layer_name)

        for i, layer in enumerate(self.layers):
            if residual is not None and (self.use_mudds[i] or i == 0):
                x = x + residual
                residual = None

            mudd_pathways = None
            if self.use_mudds[i]:
                # ME slice for this group (tensor slicing — compilable)
                group_idx = self.group_indexes[i]
                if group_idx != -1 and self.embed_per_group > 0:
                    start_me = group_idx * self.embed_per_group
                    end_me = start_me + self.embed_per_group
                    me_part = me_stacked[start_me:end_me]
                else:
                    me_part = me_stacked[:0]

                # Compute MUDD weights (compilable: norm + MLP)
                dd_block = self.dynamic_dense[i]
                dw = dd_block(x).to(x.dtype)

                # Mix + pathway construction via custom op
                pw_stacked = torch.ops.vllm.mudd_mix(
                    x, dw, hiddens_buf, me_part,
                    mudd_layer_count, i, self._layer_name)
                C_actual = self.C
                mudd_pathways = [pw_stacked[j] for j in range(C_actual)]

            x, residual = layer(positions, x, residual,
                                mudd_pathways=mudd_pathways)

            # Accumulate hidden for future MUDD blocks
            if i == 0 or self.use_mudds[i]:
                x_full = (x + residual) if residual is not None else x.clone()
                x_normed = (self.prenorm[i](x_full)
                            if (self.prenorm is not None
                                and self.use_mudds[i]
                                and self.prenorm[i] is not None)
                            else x_full)
                mudd_layer_count += 1
                hiddens_buf = torch.ops.vllm.mudd_state_update(
                    x_normed, hiddens_buf, mudd_layer_count,
                    self._layer_name)

        # Fold any remaining deferred residual
        if residual is not None:
            x = x + residual
            residual = None

        # Final MUDD block (after all layers)
        if self.embed_per_group > 0:
            me_final = me_stacked[-self.embed_per_group:]
        else:
            me_final = me_stacked[:0]

        dd_block_final = self.dynamic_dense[self.config.num_hidden_layers]
        dw_final = dd_block_final(x).to(x.dtype)

        pw_final = torch.ops.vllm.mudd_mix(
            x, dw_final, hiddens_buf, me_final,
            mudd_layer_count, self.config.num_hidden_layers,
            self._layer_name)
        C_final = dd_block_final.C
        x = pw_final[C_final - 1]

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": x, "residual": None})

        x = self.norm(x)
        return x

    def _get_batch_info(self, attn_metadata, num_tokens, device):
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


# ---------------------------------------------------------------------------
# MUDD custom ops — opaque to torch.compile, keep non-compilable logic here
# ---------------------------------------------------------------------------

def _mudd_get_batch_info(num_tokens: int, device: torch.device):
    """Extract batch info from forward_context (for use inside custom ops)."""
    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata if forward_context else None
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


def _mudd_prepare_op(
    input_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    num_me: int,
    max_mudd_L: int,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ME computation + one-time init + hiddens buffer allocation.

    Returns (me_stacked [num_me, T, D], hiddens_buf [max_mudd_L, T, D]).
    """
    forward_context: ForwardContext = get_forward_context()
    model: DCFormerModel = forward_context.no_compile_layers[layer_name]

    model._ensure_layer_cache(hidden_states.device, hidden_states.dtype)
    model._init_dummy_me_weights()

    num_tokens = hidden_states.shape[0]
    D = hidden_states.shape[1]
    dtype = hidden_states.dtype
    device = hidden_states.device

    hiddens_buf = torch.zeros(
        max_mudd_L, num_tokens, D, device=device, dtype=dtype)

    if model._me_buf_count == 0 or not model.de_mudd_enable or num_me == 0:
        me = torch.empty(0, num_tokens, D, device=device, dtype=dtype)
        return me, hiddens_buf

    if not torch.cuda.is_current_stream_capturing():
        model.update_me_buffers(input_ids)

    bufs = []
    for i in range(model._me_buf_count):
        buf = getattr(model, f'_me_buf_{i}')
        view = buf[:num_tokens]
        if view.dtype != dtype:
            view = view.to(dtype)
        bufs.append(view)
    return torch.stack(bufs), hiddens_buf


def _mudd_prepare_fake(
    input_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    num_me: int,
    max_mudd_L: int,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = input_ids.shape[0]
    D = hidden_states.shape[1]
    me = torch.empty(
        num_me, T, D, device=hidden_states.device, dtype=hidden_states.dtype)
    hbuf = torch.empty(
        max_mudd_L, T, D, device=hidden_states.device,
        dtype=hidden_states.dtype)
    return me, hbuf


direct_register_custom_op(
    op_name="mudd_prepare",
    op_func=_mudd_prepare_op,
    mutates_args=[],
    fake_impl=_mudd_prepare_fake,
)


def _mudd_mix_op(
    x: torch.Tensor,
    dw: torch.Tensor,
    hiddens_buf: torch.Tensor,
    me_part: torch.Tensor,
    mudd_count: int,
    layer_idx: int,
    layer_name: str,
) -> torch.Tensor:
    """History mix + pathway construction. Returns [C, T, D] pathways."""
    forward_context: ForwardContext = get_forward_context()
    model: DCFormerModel = forward_context.no_compile_layers[layer_name]

    num_tokens = x.shape[0]
    _, seq_lens = _mudd_get_batch_info(num_tokens, x.device)
    num_reqs = len(seq_lens)
    is_decode = (num_tokens == num_reqs)

    if is_decode and model._layer_cache is not None:
        batch_indexes = torch.arange(num_reqs, device=x.device)
        _hidden = model._layer_cache.read(
            mudd_count, batch_indexes).squeeze(2)
    else:
        _hidden = hiddens_buf[:mudd_count + 1]

    if me_part.shape[0] > 0:
        _hidden = torch.cat([me_part.to(_hidden.dtype), _hidden], dim=0)

    _hidden = _hidden.to(x.dtype)

    config = model.config
    postnorm_list = model.postnorm if (config.mudd_postnorm
                                       and model.postnorm is not None) else None
    postnorm_weight = None
    add_residual = postnorm_list is not None
    if postnorm_list is not None:
        postnorm_fn = postnorm_list[layer_idx]
        if postnorm_fn is not None and hasattr(postnorm_fn, 'weight'):
            w = postnorm_fn.weight.to(x.dtype)
            postnorm_weight = w if postnorm_fn.direct_scale else 1 + w

    from .triton_mudd import triton_mudd_mix
    eps = config.rms_norm_eps
    return triton_mudd_mix(x, _hidden, dw, postnorm_weight, eps=eps,
                           add_residual=add_residual)


def _mudd_mix_fake(
    x: torch.Tensor,
    dw: torch.Tensor,
    hiddens_buf: torch.Tensor,
    me_part: torch.Tensor,
    mudd_count: int,
    layer_idx: int,
    layer_name: str,
) -> torch.Tensor:
    C = dw.shape[0]
    return torch.empty(
        C, x.shape[0], x.shape[1], device=x.device, dtype=x.dtype)


direct_register_custom_op(
    op_name="mudd_mix",
    op_func=_mudd_mix_op,
    mutates_args=[],
    fake_impl=_mudd_mix_fake,
)


def _mudd_state_update_op(
    x_normed: torch.Tensor,
    hiddens_buf: torch.Tensor,
    mudd_count: int,
    layer_name: str,
) -> torch.Tensor:
    """Update hidden state accumulation buffer or LayerCache.

    Returns hiddens_buf so the compiler sees an explicit data dependency
    (prevents Inductor from reusing the buffer memory as scratch space).
    """
    forward_context: ForwardContext = get_forward_context()
    model: DCFormerModel = forward_context.no_compile_layers[layer_name]

    num_tokens = x_normed.shape[0]
    _, seq_lens = _mudd_get_batch_info(num_tokens, x_normed.device)
    num_reqs = len(seq_lens)
    is_decode = (num_tokens == num_reqs)

    if is_decode and model._layer_cache is not None:
        batch_indexes = torch.arange(num_reqs, device=x_normed.device)
        model._layer_cache.update(x_normed, mudd_count, batch_indexes)
    else:
        hiddens_buf[mudd_count].copy_(x_normed)
    return hiddens_buf


def _mudd_state_update_fake(
    x_normed: torch.Tensor,
    hiddens_buf: torch.Tensor,
    mudd_count: int,
    layer_name: str,
) -> torch.Tensor:
    return hiddens_buf


direct_register_custom_op(
    op_name="mudd_state_update",
    op_func=_mudd_state_update_op,
    mutates_args=["hiddens_buf"],
    fake_impl=_mudd_state_update_fake,
)


# ---------------------------------------------------------------------------
# CUDA graph hook — update ME buffers before graph replay
# ---------------------------------------------------------------------------
_me_hook_installed = False


def _install_me_cudagraph_hook():
    """Monkey-patch CudaGraphWrapper.__call__ to update ME buffers before replay.

    During CUDA graph capture the ME computation is skipped (it contains CPU
    ops that are illegal while the stream is capturing).  Instead, the graph
    records reads from pre-filled registered buffers.  Before each subsequent
    graph *replay*, we must fill those buffers with the correct ME embeddings
    for the current ``input_ids``.  This hook does exactly that.
    """
    global _me_hook_installed
    if _me_hook_installed:
        return
    _me_hook_installed = True

    from vllm.compilation.cuda_graph import CUDAGraphWrapper

    _orig_call = CUDAGraphWrapper.__call__
    # Sentinel: ``None`` means "not resolved yet"; ``False`` means "no
    # DCFormerModel beneath this wrapper, skip forever".
    _NOT_RESOLVED = object()

    def _hooked_call(self, *args, **kwargs):
        # Cache the DCFormerModel lookup on the wrapper instance so we
        # don't walk ``self.runnable`` on every decode step.
        dcf = getattr(self, '_dcformer_me_owner', _NOT_RESOLVED)
        if dcf is _NOT_RESOLVED:
            dcf = _find_dcformer_model(getattr(self, 'runnable', None))
            if dcf is None or dcf._me_buf_count == 0:
                dcf = False  # cache "no work to do"
            self._dcformer_me_owner = dcf

        if dcf is not False:
            input_ids = kwargs.get('input_ids')
            if input_ids is None and len(args) > 0:
                input_ids = args[0]
            if (input_ids is not None
                    and isinstance(input_ids, torch.Tensor)
                    # Skip during capture/warmup — the normal forward path
                    # via ``_compute_me_embeddings`` handles those.
                    and not torch.cuda.is_current_stream_capturing()):
                dcf.update_me_buffers(input_ids)

        return _orig_call(self, *args, **kwargs)

    CUDAGraphWrapper.__call__ = _hooked_call


def _find_dcformer_model(obj) -> Optional["DCFormerModel"]:
    """Recursively unwrap to find the DCFormerModel instance."""
    if obj is None:
        return None
    if isinstance(obj, DCFormerModel):
        return obj
    for attr in ('model', 'module'):
        child = getattr(obj, attr, None)
        if child is not None:
            found = _find_dcformer_model(child)
            if found is not None:
                return found
    return None


# ---------------------------------------------------------------------------
# Causal LM Wrapper
# ---------------------------------------------------------------------------
class DCFormerForCausalLM(nn.Module):

    _cudagraph_patched = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: DCFormerConfig = vllm_config.model_config.hf_config
        self.config = config

        self.model = DCFormerModel(
            vllm_config=vllm_config,
            prefix=f"{prefix}.model" if prefix else "model",
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.lm_head" if prefix else "lm_head",
            )
            self.logits_processor = LogitsProcessor(config.vocab_size)
        else:
            from vllm.model_executor.models.utils import PPMissingLayer
            self.lm_head = PPMissingLayer()

        # Patch CudaGraphWrapper to update ME buffers before graph replay.
        # The patch is idempotent (applied once at the class level).
        if self.model._me_buf_count > 0:
            _install_me_cudagraph_hook()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None):
        hidden_states = self.model(input_ids, positions,
                                   intermediate_tensors, inputs_embeds)
        return hidden_states

    def compute_logits(self, hidden_states):
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    @staticmethod
    def _needs_one_plus_weight(name: str) -> bool:
        """The original DCFormer uses ``1 + weight`` convention for most
        RMSNorm layers (direct_scale=False).  vLLM's RMSNorm applies
        ``weight`` directly, so we must add 1 to the checkpoint values.

        Excluded: postnorm (direct_scale=True) and dynamic_dense norms
        (handled by RMSnormVLLM which already applies 1+w).
        """
        if "postnorm" in name:
            return False
        if "dynamic_dense" in name:
            return False
        if not name.endswith((".weight", ".scale")):
            return False
        # Keyword-based matching handles both plain norms
        # (e.g. attention_norm.weight) and indexed MUDD norms
        # (e.g. attention_norm.0.weight, attention_norm.1.weight).
        norm_keywords = (
            "attention_norm", "input_layernorm",
            "ffn_norm", "post_attention_layernorm",
            "q_norm", "k_norm",
            "prenorm",
        )
        if any(kw in name for kw in norm_keywords):
            return True
        # Final model norm (model.norm.weight / norm.weight)
        if name.endswith("norm.weight"):
            return True
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        config = self.config

        stacked_params_mapping = [
            (".qkv_proj", ".wq", "q"),
            (".qkv_proj", ".wk", "k"),
            (".qkv_proj", ".wv", "v"),
            (".gate_up_proj", ".w1", 0),
            (".gate_up_proj", ".w3", 1),
        ]

        name_mapping = {
            "tok_embeddings.weight": "model.embed_tokens.weight",
            "norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight",
        }

        layer_name_mapping = {
            ".ffn_norm.weight": ".post_attention_layernorm.weight",
            ".feed_forward.w2.weight": ".mlp.down_proj.weight",
            ".feed_forward.w1.weight": ".mlp.w1.weight",
            ".feed_forward.w3.weight": ".mlp.w3.weight",
        }

        global_attn_mapping = {
            ".attention.wo.weight": ".self_attn.o_proj.weight",
            ".attention.q_norm.scale": ".self_attn.q_norm.weight",
            ".attention.k_norm.scale": ".self_attn.k_norm.weight",
        }
        local_attn_mapping = {
            ".attention.wo.weight": ".self_attn.wo.weight",
            ".attention.q_norm.scale": ".self_attn.q_norm.weight",
            ".attention.k_norm.scale": ".self_attn.k_norm.weight",
        }
        dc_passthrough = ".attention.dyn_w_proj."
        dc_remap = ".self_attn.dyn_w_proj."

        # KVShift passthrough
        kvshift_passthrough = ".attention.kv_shift."
        kvshift_remap = ".self_attn.kv_shift."

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            orig_name = name

            # Original DCFormer uses ``1 + weight`` for most RMSNorm layers.
            # vLLM's RMSNorm applies weight directly, so offset here.
            if self._needs_one_plus_weight(name):
                loaded_weight = loaded_weight + 1

            if name in name_mapping:
                name = name_mapping[name]

            # MUDD: dynamic_dense.{idx}.* -> model.dynamic_dense.{idx}.*
            if name.startswith("dynamic_dense."):
                name = "model." + name
                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue

            # MUDD prenorm/postnorm
            if name.startswith("prenorm.") or name.startswith("postnorm."):
                name = "model." + name
                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue

            # ME: de_embeddings.{idx}.narrow_embedding.weight -> CPU pinned
            if name.startswith("de_embeddings."):
                parts = name.split(".")
                idx = int(parts[1])
                cpu_w = loaded_weight.cpu()
                if cpu_w.is_contiguous():
                    cpu_w = cpu_w.pin_memory()
                self.model._de_cpu_weights[idx] = cpu_w
                loaded_params.add("model." + name)
                continue

            # Skip MTP / engram / layer_cache weights
            if "mtp" in name or "engram" in name or "layer_cache" in name:
                continue
            if "deep_embed" in name and "de_embeddings" not in name:
                continue

            if name.startswith("layers."):
                name = "model." + name

                parts = name.split(".")
                layer_idx = int(parts[2]) if len(parts) > 2 else 0
                is_global = config.is_global_layer(layer_idx)
                use_mudd = config.dense_conn and config.use_mudds[layer_idx]

                # Handle attention_norm (different structure with MUDD)
                if ".attention_norm." in name or name.endswith(".attention_norm.weight"):
                    if use_mudd:
                        name = name.replace(".attention_norm.", ".input_layernorm.")
                    else:
                        name = name.replace(".attention_norm.weight",
                                            ".input_layernorm.weight")
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight)
                        loaded_params.add(name)
                    continue

                # DC attention passthrough
                if dc_passthrough in name:
                    if is_global:
                        continue
                    name = name.replace(dc_passthrough, dc_remap)
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight)
                        loaded_params.add(name)
                    continue

                # KVShift passthrough
                if kvshift_passthrough in name:
                    name = name.replace(kvshift_passthrough, kvshift_remap)
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight)
                        loaded_params.add(name)
                    continue

                # Non-MUDD local layers: fused wqkv → load directly.
                # Must handle before stacked_params_mapping because ".wq" is
                # a substring of ".wqkv" and would cause a false match.
                if not use_mudd and not is_global and ".attention.wqkv.weight" in name:
                    name = name.replace(".attention.wqkv.weight",
                                        ".self_attn.wqkv.weight")
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight)
                        loaded_params.add(name)
                    continue

                # MUDD layers (both local and global): separate wq/wk/wv.
                # Load directly — do NOT fall through to stacked_params_mapping.
                if use_mudd:
                    _matched_qkv = False
                    for src in [".attention.wq.weight", ".attention.wk.weight",
                                ".attention.wv.weight"]:
                        if src not in name:
                            continue
                        dst = src.replace(".attention.", ".self_attn.")
                        name = name.replace(src, dst)
                        if name in params_dict:
                            param = params_dict[name]
                            weight_loader = getattr(
                                param, "weight_loader", default_weight_loader)
                            weight_loader(param, loaded_weight)
                            loaded_params.add(name)
                        _matched_qkv = True
                        break
                    if _matched_qkv:
                        continue

                # Non-MUDD global layers: separate wq/wk/wv → rename, then let
                # stacked_params_mapping fuse them into qkv_proj.
                if not use_mudd and is_global:
                    for src in [".attention.wq.weight", ".attention.wk.weight",
                                ".attention.wv.weight"]:
                        if src in name:
                            dst = src.replace(".attention.", ".self_attn.")
                            name = name.replace(src, dst)
                            break

                # wo and other attention mappings
                attn_map = global_attn_mapping if is_global else local_attn_mapping
                for old_suffix, new_suffix in {**layer_name_mapping, **attn_map}.items():
                    if name.endswith(old_suffix):
                        name = name[: -len(old_suffix)] + new_suffix
                        break

            # Stacked params mapping (for non-MUDD QKV and gate_up)
            mapped = False
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                mapped = True
                break

            if mapped:
                continue

            if name not in params_dict:
                continue

            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader",
                                    default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

        return loaded_params
