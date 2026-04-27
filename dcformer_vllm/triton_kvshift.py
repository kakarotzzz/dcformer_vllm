"""Triton kernel for KV Shift: fused gate + sigmoid + gated mix + cache update.

Replaces the eager decode path which needs ~10 kernel launches with a single
fused kernel.  Prefill uses a separate kernel for the per-token shift pattern.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------- #
#  Decode kernel: one token per request, all requests processed in parallel
# --------------------------------------------------------------------------- #
@triton.jit
def _kv_shift_decode_kernel(
    # Inputs  [B, N, HD]
    key_ptr, value_ptr,
    # Gate inputs  [B, dim]
    hidden_k_ptr, hidden_v_ptr,
    # Gate weights  [dim, kv_heads, 1]  (kv_heads == N)
    dw_k_ptr, dw_v_ptr,
    # Cache  [max_seqs, 2, N, HD]
    k_cache_ptr, v_cache_ptr,
    # Outputs  [B, N, HD]
    out_k_ptr, out_v_ptr,
    # Dimensions
    N, HD, dim,
    # Strides for key/value [B, N, HD]
    stride_kv_b, stride_kv_n, stride_kv_d,
    # Strides for hidden [B, dim]
    stride_h_b,
    # Strides for dw [dim, kv_heads, 1]  → access as [dim, kv_heads]
    stride_dw_d, stride_dw_n,
    # Strides for cache [max_seqs, 2, N, HD]
    stride_c_b, stride_c_s, stride_c_n, stride_c_d,
    # Block sizes
    BLOCK_DIM: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    pid_b = tl.program_id(0)   # batch / request
    pid_n = tl.program_id(1)   # kv head

    # --- Gate computation: reduce hidden @ weight over dim → scalar ---
    d_offs = tl.arange(0, BLOCK_DIM)
    d_mask = d_offs < dim

    hk = tl.load(hidden_k_ptr + pid_b * stride_h_b + d_offs,
                  mask=d_mask, other=0.0)
    wk = tl.load(dw_k_ptr + d_offs * stride_dw_d + pid_n * stride_dw_n,
                  mask=d_mask, other=0.0)
    kg = tl.sigmoid(tl.sum(hk.to(tl.float32) * wk.to(tl.float32), axis=0))

    hv = tl.load(hidden_v_ptr + pid_b * stride_h_b + d_offs,
                  mask=d_mask, other=0.0)
    wv = tl.load(dw_v_ptr + d_offs * stride_dw_d + pid_n * stride_dw_n,
                  mask=d_mask, other=0.0)
    vg = tl.sigmoid(tl.sum(hv.to(tl.float32) * wv.to(tl.float32), axis=0))

    # --- Mix key with cached previous key ---
    hd_offs = tl.arange(0, BLOCK_HD)
    hd_mask = hd_offs < HD

    kv_off = pid_b * stride_kv_b + pid_n * stride_kv_n + hd_offs * stride_kv_d
    c0_off = (pid_b * stride_c_b + 0 * stride_c_s
              + pid_n * stride_c_n + hd_offs * stride_c_d)
    c1_off = (pid_b * stride_c_b + 1 * stride_c_s
              + pid_n * stride_c_n + hd_offs * stride_c_d)

    k = tl.load(key_ptr + kv_off, mask=hd_mask, other=0.0)
    prev_k = tl.load(k_cache_ptr + c0_off, mask=hd_mask, other=0.0)
    res_k = kg * k.to(tl.float32) + (1.0 - kg) * prev_k.to(tl.float32)

    v = tl.load(value_ptr + kv_off, mask=hd_mask, other=0.0)
    prev_v = tl.load(v_cache_ptr + c0_off, mask=hd_mask, other=0.0)
    res_v = vg * v.to(tl.float32) + (1.0 - vg) * prev_v.to(tl.float32)

    # --- Cache update: slot 1 ← current, then roll slot 0 ← slot 1 ---
    tl.store(k_cache_ptr + c1_off, k, mask=hd_mask)
    tl.store(k_cache_ptr + c0_off, k, mask=hd_mask)
    tl.store(v_cache_ptr + c1_off, v, mask=hd_mask)
    tl.store(v_cache_ptr + c0_off, v, mask=hd_mask)

    # --- Store output ---
    tl.store(out_k_ptr + kv_off, res_k.to(k.dtype), mask=hd_mask)
    tl.store(out_v_ptr + kv_off, res_v.to(v.dtype), mask=hd_mask)


def triton_kv_shift_decode(
    key: torch.Tensor,       # [B, N, HD]
    value: torch.Tensor,     # [B, N, HD]
    hidden_k: torch.Tensor,  # [B, dim]
    hidden_v: torch.Tensor,  # [B, dim]
    dw_proj_k: torch.Tensor, # [dim, kv_heads, 1]
    dw_proj_v: torch.Tensor, # [dim, kv_heads, 1]
    k_cache: torch.Tensor,   # [max_seqs, 2, N, HD]
    v_cache: torch.Tensor,   # [max_seqs, 2, N, HD]
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, HD = key.shape
    dim = hidden_k.shape[1]
    kv_heads = dw_proj_k.shape[1]
    assert kv_heads == N, (
        f"Triton decode kernel requires kv_heads==N, got {kv_heads} vs {N}")

    out_k = torch.empty_like(key)
    out_v = torch.empty_like(value)

    BLOCK_DIM = triton.next_power_of_2(dim)
    BLOCK_HD = triton.next_power_of_2(HD)

    grid = (B, N)
    _kv_shift_decode_kernel[grid](
        key, value, hidden_k, hidden_v,
        dw_proj_k, dw_proj_v,
        k_cache, v_cache,
        out_k, out_v,
        N, HD, dim,
        stride_kv_b=key.stride(0), stride_kv_n=key.stride(1),
        stride_kv_d=key.stride(2),
        stride_h_b=hidden_k.stride(0),
        stride_dw_d=dw_proj_k.stride(0), stride_dw_n=dw_proj_k.stride(1),
        stride_c_b=k_cache.stride(0), stride_c_s=k_cache.stride(1),
        stride_c_n=k_cache.stride(2), stride_c_d=k_cache.stride(3),
        BLOCK_DIM=BLOCK_DIM,
        BLOCK_HD=BLOCK_HD,
    )
    return out_k, out_v


# --------------------------------------------------------------------------- #
#  Prefill kernel: per-token shift (token t uses token t-1, token 0 uses self)
#  req_id/local_off are precomputed in Python to avoid unsupported while/break.
# --------------------------------------------------------------------------- #
@triton.jit
def _kv_shift_prefill_kernel(
    # Inputs  [T, N, HD]  (flat across all requests)
    key_ptr, value_ptr,
    # Gate inputs  [T, dim]
    hidden_k_ptr, hidden_v_ptr,
    # Gate weights  [dim, kv_heads, 1]
    dw_k_ptr, dw_v_ptr,
    # Precomputed per-token mapping [T]
    req_slot_ptr,   # which cache slot each token belongs to
    local_off_ptr,  # local offset within its request
    last_tok_ptr,   # last absolute token index per request [num_reqs]
    # Cache [max_seqs, 2, N, HD]
    k_cache_ptr, v_cache_ptr,
    # Outputs [T, N, HD]
    out_k_ptr, out_v_ptr,
    # Dimensions
    N, HD, dim,
    # Strides for key/value [T, N, HD]
    stride_kv_t, stride_kv_n, stride_kv_d,
    # Strides for hidden [T, dim]
    stride_h_t,
    # Strides for dw [dim, kv_heads, 1]
    stride_dw_d, stride_dw_n,
    # Strides for cache [max_seqs, 2, N, HD]
    stride_c_b, stride_c_s, stride_c_n, stride_c_d,
    BLOCK_DIM: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    pid_tok = tl.program_id(0)
    pid_n = tl.program_id(1)

    local_t = tl.load(local_off_ptr + pid_tok)
    req_slot = tl.load(req_slot_ptr + pid_tok)

    # --- Gate ---
    d_offs = tl.arange(0, BLOCK_DIM)
    d_mask = d_offs < dim

    hk = tl.load(hidden_k_ptr + pid_tok * stride_h_t + d_offs,
                  mask=d_mask, other=0.0)
    wk = tl.load(dw_k_ptr + d_offs * stride_dw_d + pid_n * stride_dw_n,
                  mask=d_mask, other=0.0)
    kg = tl.sigmoid(tl.sum(hk.to(tl.float32) * wk.to(tl.float32), axis=0))

    hv = tl.load(hidden_v_ptr + pid_tok * stride_h_t + d_offs,
                  mask=d_mask, other=0.0)
    wv = tl.load(dw_v_ptr + d_offs * stride_dw_d + pid_n * stride_dw_n,
                  mask=d_mask, other=0.0)
    vg = tl.sigmoid(tl.sum(hv.to(tl.float32) * wv.to(tl.float32), axis=0))

    # --- Load current key/value ---
    hd_offs = tl.arange(0, BLOCK_HD)
    hd_mask = hd_offs < HD

    cur_off = pid_tok * stride_kv_t + pid_n * stride_kv_n + hd_offs * stride_kv_d
    k = tl.load(key_ptr + cur_off, mask=hd_mask, other=0.0)
    v = tl.load(value_ptr + cur_off, mask=hd_mask, other=0.0)

    # --- Load shift source (previous token, or self for first token) ---
    # local_t == 0 → use self (no shift); local_t > 0 → use previous token
    prev_tok = tl.where(local_t > 0, pid_tok - 1, pid_tok)
    prev_off = prev_tok * stride_kv_t + pid_n * stride_kv_n + hd_offs * stride_kv_d
    shift_k = tl.load(key_ptr + prev_off, mask=hd_mask, other=0.0)
    shift_v = tl.load(value_ptr + prev_off, mask=hd_mask, other=0.0)

    # --- Mix ---
    res_k = kg * k.to(tl.float32) + (1.0 - kg) * shift_k.to(tl.float32)
    res_v = vg * v.to(tl.float32) + (1.0 - vg) * shift_v.to(tl.float32)

    tl.store(out_k_ptr + cur_off, res_k.to(k.dtype), mask=hd_mask)
    tl.store(out_v_ptr + cur_off, res_v.to(v.dtype), mask=hd_mask)

    # --- Cache update (only for first and last token of each request) ---
    c_n_off = pid_n * stride_c_n + hd_offs * stride_c_d
    if local_t == 0:
        c0_off = req_slot * stride_c_b + 0 * stride_c_s + c_n_off
        tl.store(k_cache_ptr + c0_off, k, mask=hd_mask)
        tl.store(v_cache_ptr + c0_off, v, mask=hd_mask)


def _build_prefill_mapping(query_start_loc: torch.Tensor,
                           T: int, max_seqs: int,
                           device: torch.device):
    """Build per-token req_slot and local_offset tensors on GPU."""
    qsl_cpu = query_start_loc.cpu()
    num_reqs = qsl_cpu.shape[0] - 1
    req_slot = torch.empty(T, dtype=torch.int32, device=device)
    local_off = torch.empty(T, dtype=torch.int32, device=device)
    last_toks = []
    for i in range(num_reqs):
        s, e = int(qsl_cpu[i]), int(qsl_cpu[i + 1])
        length = e - s
        slot = i % max_seqs
        req_slot[s:e] = slot
        local_off[s:e] = torch.arange(length, dtype=torch.int32, device=device)
        last_toks.append(e - 1)
    last_tok = torch.tensor(last_toks, dtype=torch.int32, device=device)
    return req_slot, local_off, last_tok


def triton_kv_shift_prefill(
    key: torch.Tensor,            # [T, N, HD]
    value: torch.Tensor,          # [T, N, HD]
    hidden_k: torch.Tensor,       # [T, dim]
    hidden_v: torch.Tensor,       # [T, dim]
    dw_proj_k: torch.Tensor,      # [dim, kv_heads, 1]
    dw_proj_v: torch.Tensor,      # [dim, kv_heads, 1]
    query_start_loc: torch.Tensor, # [num_reqs + 1]
    k_cache: torch.Tensor,        # [max_seqs, 2, N, HD]
    v_cache: torch.Tensor,        # [max_seqs, 2, N, HD]
) -> tuple[torch.Tensor, torch.Tensor]:
    T, N, HD = key.shape
    dim = hidden_k.shape[1]
    max_seqs = k_cache.shape[0]

    req_slot, local_off, last_tok = _build_prefill_mapping(
        query_start_loc, T, max_seqs, key.device)

    out_k = torch.empty_like(key)
    out_v = torch.empty_like(value)

    BLOCK_DIM = triton.next_power_of_2(dim)
    BLOCK_HD = triton.next_power_of_2(HD)

    grid = (T, N)
    _kv_shift_prefill_kernel[grid](
        key, value, hidden_k, hidden_v,
        dw_proj_k, dw_proj_v,
        req_slot, local_off, last_tok,
        k_cache, v_cache,
        out_k, out_v,
        N, HD, dim,
        stride_kv_t=key.stride(0), stride_kv_n=key.stride(1),
        stride_kv_d=key.stride(2),
        stride_h_t=hidden_k.stride(0),
        stride_dw_d=dw_proj_k.stride(0), stride_dw_n=dw_proj_k.stride(1),
        stride_c_b=k_cache.stride(0), stride_c_s=k_cache.stride(1),
        stride_c_n=k_cache.stride(2), stride_c_d=k_cache.stride(3),
        BLOCK_DIM=BLOCK_DIM,
        BLOCK_HD=BLOCK_HD,
    )

    # Write last token of each request to cache slot 1, then roll
    num_reqs = query_start_loc.shape[0] - 1
    for i in range(num_reqs):
        slot = i % max_seqs
        last_idx = int(last_tok[i].item())
        k_cache[slot, 1] = key[last_idx].to(k_cache.dtype)
        v_cache[slot, 1] = value[last_idx].to(v_cache.dtype)
    k_cache[:, 0].copy_(k_cache[:, 1])
    v_cache[:, 0].copy_(v_cache[:, 1])

    return out_k, out_v
