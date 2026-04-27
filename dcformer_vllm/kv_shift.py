"""
Token-level K/V shift for DCFormer in vLLM: mix current K,V with the previous
token's K,V using learned sigmoid gates.

Tensor layout is vLLM-flat: [total_tokens, num_kv_heads, head_dim], plus
per-request boundaries via query_start_loc and seq_lens.

Cache layout (register_buffer, persistent=False — stable addresses for CUDA graphs):
  k_cache, v_cache: [max_num_seqs, 2, num_kv_heads, head_dim]
  Slot 0: previous token (or first-token slot) for shift-at-t=0.
  Slot 1: last written raw K/V before the end-of-forward roll (slot 1 → slot 0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn as nn

from vllm.forward_context import ForwardContext, get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from .config import DCFormerConfig


def compute_kv_heads(config: "DCFormerConfig", layer_idx: int) -> int:
    """Match original: global layers (idx % 4 == 1) use compressed KV head count."""
    if layer_idx % 4 == 1:
        scale = config.global_head_dim // config.head_dim
        return config.num_key_value_heads // scale
    return config.num_attention_heads


class KVShiftVLLM(nn.Module):
    """KV shift with checkpoint-compatible parameter names (dw_proj_*, dw_*_proj_*)."""

    def __init__(
        self,
        config: "DCFormerConfig",
        layer_idx: int,
        max_num_seqs: int = 256,
        *,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.lidx = layer_idx
        self.dim = config.hidden_size
        self.max_num_seqs = max_num_seqs

        n_kv, _, hd = config.get_layer_head_config(layer_idx)
        if num_kv_heads is None:
            num_kv_heads = n_kv
        if head_dim is None:
            head_dim = hd

        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kv_heads = compute_kv_heads(config, layer_idx)

        self.kv_shift_mlp = getattr(config, "kv_shift_mlp", False)
        if self.kv_shift_mlp:
            self.dw_up_proj_k = nn.Parameter(
                torch.empty(self.dim, self.kv_heads, dtype=dtype))
            self.dw_up_proj_v = nn.Parameter(
                torch.empty(self.dim, self.kv_heads, dtype=dtype))
            self.dw_down_proj_k = nn.Parameter(
                torch.empty(self.kv_heads, self.kv_heads, 1, dtype=dtype))
            self.dw_down_proj_v = nn.Parameter(
                torch.empty(self.kv_heads, self.kv_heads, 1, dtype=dtype))
            self.inner_act = nn.GELU()
        else:
            self.dw_proj_k = nn.Parameter(
                torch.empty(self.dim, self.kv_heads, 1, dtype=dtype))
            self.dw_proj_v = nn.Parameter(
                torch.empty(self.dim, self.kv_heads, 1, dtype=dtype))

        self.outter_act = nn.Sigmoid()

        self.register_buffer('k_cache', torch.zeros(
            max_num_seqs, 2, num_kv_heads, head_dim, dtype=dtype),
            persistent=False)
        self.register_buffer('v_cache', torch.zeros(
            max_num_seqs, 2, num_kv_heads, head_dim, dtype=dtype),
            persistent=False)
        self.register_buffer('_batch_idx', torch.arange(
            max_num_seqs, dtype=torch.long), persistent=False)

    def _gates_simple(
        self, hidden_k: torch.Tensor, hidden_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """hidden_k/v: [T, dim] -> kg, vg each [T, kv_heads, 1]."""
        kg = self.outter_act(
            torch.einsum("td,dmp->tmp", hidden_k, self.dw_proj_k))
        vg = self.outter_act(
            torch.einsum("td,dmp->tmp", hidden_v, self.dw_proj_v))
        return kg, vg

    def _gates_mlp(
        self, hidden_k: torch.Tensor, hidden_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """hidden_k/v: [T, dim] -> kg, vg each [T, kv_heads, 1]."""
        h_k = self.inner_act(
            torch.einsum("td,dn->tn", hidden_k, self.dw_up_proj_k))
        kg = self.outter_act(
            torch.einsum("tn,nmp->tmp", h_k, self.dw_down_proj_k))
        h_v = self.inner_act(
            torch.einsum("td,dn->tn", hidden_v, self.dw_up_proj_v))
        vg = self.outter_act(
            torch.einsum("tn,nmp->tmp", h_v, self.dw_down_proj_v))
        return kg, vg

    def _compute_gates(
        self, hidden_k: torch.Tensor, hidden_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.kv_shift_mlp:
            return self._gates_mlp(hidden_k, hidden_v)
        return self._gates_simple(hidden_k, hidden_v)

    def _roll_cache(self) -> None:
        """Match original: copy slot 1 -> slot 0 for all sequence slots."""
        self.k_cache[:, 0].copy_(self.k_cache[:, 1])
        self.v_cache[:, 0].copy_(self.v_cache[:, 1])

    def _forward_decode(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        hidden_k: torch.Tensor,
        hidden_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """All requests have exactly one token; vectorized (no Python loop)."""
        b = key.shape[0]
        batch_idx = self._batch_idx[:b]

        self.k_cache[batch_idx, 1] = key
        self.v_cache[batch_idx, 1] = value

        shift_k = self.k_cache[batch_idx, 0]
        shift_v = self.v_cache[batch_idx, 0]

        kg, vg = self._compute_gates(hidden_k, hidden_v)

        key_out = kg * key + (1.0 - kg) * shift_k
        value_out = vg * value + (1.0 - vg) * shift_v

        self._roll_cache()
        return key_out, value_out

    def _forward_prefill_request(
        self,
        key_seg: torch.Tensor,
        value_seg: torch.Tensor,
        hidden_k_seg: torch.Tensor,
        hidden_v_seg: torch.Tensor,
        req_slot: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-request path; seq length T >= 1."""
        t = key_seg.shape[0]
        if t == 1:
            batch_idx = torch.tensor([req_slot], device=key_seg.device, dtype=torch.long)
            self.k_cache[batch_idx, 1] = key_seg.to(self.k_cache.dtype)
            self.v_cache[batch_idx, 1] = value_seg.to(self.v_cache.dtype)
            shift_k = self.k_cache[batch_idx, 0].to(dtype=key_seg.dtype)
            shift_v = self.v_cache[batch_idx, 0].to(dtype=value_seg.dtype)
            kg, vg = self._compute_gates(hidden_k_seg, hidden_v_seg)
            key_out = kg * key_seg + (1.0 - kg) * shift_k
            value_out = vg * value_seg + (1.0 - vg) * shift_v
            return key_out, value_out

        last_tok_idx = t - 1
        self.k_cache[req_slot, 0] = key_seg[0].to(self.k_cache.dtype)
        self.v_cache[req_slot, 0] = value_seg[0].to(self.v_cache.dtype)
        self.k_cache[req_slot, 1] = key_seg[last_tok_idx].to(self.k_cache.dtype)
        self.v_cache[req_slot, 1] = value_seg[last_tok_idx].to(self.v_cache.dtype)

        shift_key = torch.cat(
            [
                self.k_cache[req_slot, 0:1].to(dtype=key_seg.dtype),
                key_seg[:-1],
            ],
            dim=0,
        )
        shift_value = torch.cat(
            [
                self.v_cache[req_slot, 0:1].to(dtype=value_seg.dtype),
                value_seg[:-1],
            ],
            dim=0,
        )

        kg, vg = self._compute_gates(hidden_k_seg, hidden_v_seg)
        key_out = kg * key_seg + (1.0 - kg) * shift_key
        value_out = vg * value_seg + (1.0 - vg) * shift_value

        return key_out, value_out

    def forward(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        hidden_k: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        hidden_v: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply KV shift in flat vLLM token layout.

        Args:
            key: [T, N, D] current keys (N = num_kv_heads for this layer).
            value: [T, N, D] current values.
            hidden_k: [T, hidden_size] gate input for K shift (inputs_k in original).
            query_start_loc: [num_reqs + 1], cumulative token starts.
            seq_lens: [num_reqs], total sequence lengths per request.
            hidden_v: [T, hidden_size] gate input for V shift. Defaults to hidden_k.

        Returns:
            (key, value) with the same shape and dtype as inputs, after shifting.
        """
        if hidden_v is None:
            hidden_v = hidden_k

        num_tokens = key.shape[0]
        num_reqs = int(seq_lens.shape[0])

        if num_reqs == 0:
            return key, value

        is_pure_decode = num_tokens == num_reqs

        if is_pure_decode:
            return self._forward_decode(key, value, hidden_k, hidden_v)

        out_k = torch.empty_like(key)
        out_v = torch.empty_like(value)

        for i in range(num_reqs):
            start = int(query_start_loc[i].item())
            end = int(query_start_loc[i + 1].item())
            if start >= end:
                continue
            req_slot = i % self.max_num_seqs
            ok, ov = self._forward_prefill_request(
                key[start:end], value[start:end],
                hidden_k[start:end], hidden_v[start:end],
                req_slot,
            )
            out_k[start:end] = ok
            out_v[start:end] = ov

        self._roll_cache()
        return out_k, out_v


# ---------------------------------------------------------------------------
# Custom op for KV shift — opaque to torch.compile
# ---------------------------------------------------------------------------
def _get_batch_info_from_context(num_tokens, device):
    """Extract batch info from forward_context for use inside custom ops."""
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


def _kv_shift_op(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden_k: torch.Tensor,
    hidden_v: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    forward_context: ForwardContext = get_forward_context()
    layer: KVShiftVLLM = forward_context.no_compile_layers[layer_name]
    if query_start_loc.numel() == 0:
        query_start_loc, seq_lens = _get_batch_info_from_context(
            key.shape[0], key.device)

    num_tokens = key.shape[0]
    num_reqs = int(seq_lens.shape[0])
    is_pure_decode = (num_tokens == num_reqs) and num_reqs > 0
    can_use_triton = (not layer.kv_shift_mlp
                      and layer.kv_heads == layer.num_kv_heads)

    if can_use_triton and is_pure_decode:
        from .triton_kvshift import triton_kv_shift_decode
        return triton_kv_shift_decode(
            key, value, hidden_k, hidden_v,
            layer.dw_proj_k, layer.dw_proj_v,
            layer.k_cache, layer.v_cache)

    return layer(key, value, hidden_k, query_start_loc, seq_lens,
                 hidden_v=hidden_v)


def _kv_shift_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden_k: torch.Tensor,
    hidden_v: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(key), torch.empty_like(value)


direct_register_custom_op(
    op_name="kv_shift",
    op_func=_kv_shift_op,
    mutates_args=[],
    fake_impl=_kv_shift_fake,
)
