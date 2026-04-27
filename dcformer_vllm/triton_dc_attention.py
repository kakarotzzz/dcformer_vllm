"""Fused Triton kernels for DC attention decode path.

Three-kernel architecture for optimal GPU utilization:
  Kernel 1 (logits):  Q@K^T * scaling — Grid: (B*N,) — full SM parallelism
  Kernel 2 (mix):     pre_mix + mask + softmax + post_mix — Grid: (B,) — cross-head
  Kernel 3 (v_out):   mixed_probs @ V — Grid: (B*N,) — full SM parallelism

Memory access patterns are D-contiguous for K and V loads (coalesced).
Cross-head mixing uses tl.dot on [N,N]@[N,BLOCK_S] blocks.
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: Per-head logits computation + fused K-cache write
#   k_cache[b, n, pos_wrapped[b], :] = k_cur[b, n, :]
#   logits[b, n, :] = q[b, n, :] @ k_cache[b, n, :, :]^T * scaling
#   Grid: (B * N,)
# ---------------------------------------------------------------------------
@triton.jit
def _dc_logits_kernel(
    q_ptr,             # [B, N, D]
    k_cur_ptr,         # [B, N, D] — current token K (to be written into cache)
    pos_wrapped_ptr,   # [B] — int position in ring buffer to write to
    k_cache_ptr,       # [B_max, N, S, D] — will be written AND read
    logits_ptr,        # output [B, N, S]
    scaling,
    N: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    stride_kv_b: tl.constexpr,
    stride_kv_n: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // N
    n = pid % N

    d_range = tl.arange(0, D)

    # Fused cache write: store current token's k into k_cache[b, n, pos, :].
    # Each (b, n) program owns a unique cache slot, so no races.
    pos = tl.load(pos_wrapped_ptr + b)
    k_cur = tl.load(k_cur_ptr + b * N * D + n * D + d_range)
    tl.store(
        k_cache_ptr + b * stride_kv_b + n * stride_kv_n + pos * D + d_range,
        k_cur,
    )

    # Fence: ensure cache write is visible before reading back in the loop.
    # Without this, the Triton compiler may reorder the store past subsequent
    # loads to the same address (at s == pos), causing cross-compilation
    # non-determinism.
    tl.debug_barrier()

    # Load q[b, n, :] → [D]
    q = tl.load(q_ptr + b * N * D + n * D + d_range).to(tl.float32)

    for s_start in tl.static_range(0, S, BLOCK_S):
        s_idx = s_start + tl.arange(0, BLOCK_S)
        s_mask = s_idx < S

        # Load k[b, n, s_idx, :] → [BLOCK_S, D] (D-contiguous, coalesced)
        k_off = (b * stride_kv_b + n * stride_kv_n
                 + s_idx[:, None] * D + tl.arange(0, D)[None, :])
        k_block = tl.load(k_cache_ptr + k_off,
                          mask=s_mask[:, None], other=0.0).to(tl.float32)

        # logits[BLOCK_S] = k_block @ q  (reduction over D)
        logits = tl.sum(q[None, :] * k_block, axis=1) * scaling

        tl.store(logits_ptr + b * N * S + n * S + s_idx,
                 logits.to(tl.float16), mask=s_mask)


# ---------------------------------------------------------------------------
# Kernel 2: Cross-head mixing + softmax
#   pre_mixed = pre_w @ logits, mask, softmax, post_w @ probs
#   Grid: (B,)  — needs all heads simultaneously
# ---------------------------------------------------------------------------
@triton.jit
def _dc_mix_softmax_kernel(
    logits_ptr,     # [B, N, S]
    pre_w_ptr,      # [B, N, N]
    post_w_ptr,     # [B, N, N]
    mixed_ptr,      # output [B, N, S]
    positions_ptr,
    seq_lens_ptr,
    N: tl.constexpr,
    S: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    b = tl.program_id(0)
    pos = tl.load(positions_ptr + b)
    seq_len = tl.load(seq_lens_ptr + b)

    n_idx = tl.arange(0, N)
    m_idx = tl.arange(0, N)

    pre_w = tl.load(pre_w_ptr + b * N * N + n_idx[:, None] * N + m_idx[None, :]).to(tl.float32)
    post_w = tl.load(post_w_ptr + b * N * N + n_idx[:, None] * N + m_idx[None, :]).to(tl.float32)

    # Pass 1: online softmax to find per-head max and sum_exp
    head_max = tl.full([N], float('-inf'), dtype=tl.float32)
    head_sum = tl.zeros([N], dtype=tl.float32)

    for s_start in tl.static_range(0, S, BLOCK_S):
        s_idx = s_start + tl.arange(0, BLOCK_S)
        s_valid = s_idx < S
        attn_mask = (s_idx <= pos) & ((pos - s_idx) < WINDOW) & (s_idx < seq_len) & s_valid

        logits_tile = tl.load(
            logits_ptr + b * N * S + n_idx[:, None] * S + s_idx[None, :],
            mask=s_valid[None, :], other=0.0,
        ).to(tl.float32)

        pre_mixed = tl.dot(pre_w.to(tl.float16), logits_tile.to(tl.float16)).to(tl.float32)
        pre_mixed = tl.where(attn_mask[None, :], pre_mixed, float('-inf'))

        tile_max = tl.max(pre_mixed, axis=1)
        new_max = tl.maximum(head_max, tile_max)
        head_sum = head_sum * tl.exp(head_max - new_max) + tl.sum(
            tl.exp(pre_mixed - new_max[:, None]), axis=1,
        )
        head_max = new_max

    # Pass 2: normalize, post-mix, store
    for s_start in tl.static_range(0, S, BLOCK_S):
        s_idx = s_start + tl.arange(0, BLOCK_S)
        s_valid = s_idx < S
        attn_mask = (s_idx <= pos) & ((pos - s_idx) < WINDOW) & (s_idx < seq_len) & s_valid

        logits_tile = tl.load(
            logits_ptr + b * N * S + n_idx[:, None] * S + s_idx[None, :],
            mask=s_valid[None, :], other=0.0,
        ).to(tl.float32)

        pre_mixed = tl.dot(pre_w.to(tl.float16), logits_tile.to(tl.float16)).to(tl.float32)
        pre_mixed = tl.where(attn_mask[None, :], pre_mixed, float('-inf'))

        probs = tl.exp(pre_mixed - head_max[:, None]) / head_sum[:, None]

        post_mixed = tl.dot(post_w.to(tl.float16), probs.to(tl.float16)).to(tl.float32)

        tl.store(
            mixed_ptr + b * N * S + n_idx[:, None] * S + s_idx[None, :],
            post_mixed.to(tl.float16), mask=s_valid[None, :],
        )


# ---------------------------------------------------------------------------
# Kernel 3: Per-head V output + fused V-cache write
#   v_cache[b, n, pos_wrapped[b], :] = v_cur[b, n, :]
#   out[b, n, :] = mixed_probs[b, n, :] @ v_cache[b, n, :, :]
#   Grid: (B * N,)
# ---------------------------------------------------------------------------
@triton.jit
def _dc_v_output_kernel(
    mixed_ptr,         # [B, N, S]
    v_cur_ptr,         # [B, N, D] — current token V (to be written into cache)
    pos_wrapped_ptr,   # [B]
    v_cache_ptr,       # [B_max, N, S, D] — will be written AND read
    out_ptr,           # [B, N*D]
    N: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    stride_kv_b: tl.constexpr,
    stride_kv_n: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // N
    n = pid % N

    d_range = tl.arange(0, D)

    # Fused cache write: store current token's v into v_cache[b, n, pos, :].
    pos = tl.load(pos_wrapped_ptr + b)
    v_cur = tl.load(v_cur_ptr + b * N * D + n * D + d_range)
    tl.store(
        v_cache_ptr + b * stride_kv_b + n * stride_kv_n + pos * D + d_range,
        v_cur,
    )

    # Fence: same write-read hazard as _dc_logits_kernel.
    tl.debug_barrier()

    out = tl.zeros([D], dtype=tl.float32)

    for s_start in tl.static_range(0, S, BLOCK_S):
        s_idx = s_start + tl.arange(0, BLOCK_S)
        s_mask = s_idx < S

        # Load mixed_probs[b, n, s_idx] → [BLOCK_S]
        pm = tl.load(mixed_ptr + b * N * S + n * S + s_idx,
                     mask=s_mask, other=0.0).to(tl.float32)

        # Load v[b, n, s_idx, :] → [BLOCK_S, D] (D-contiguous, coalesced)
        v_off = (b * stride_kv_b + n * stride_kv_n
                 + s_idx[:, None] * D + tl.arange(0, D)[None, :])
        v_block = tl.load(v_cache_ptr + v_off,
                          mask=s_mask[:, None], other=0.0).to(tl.float32)

        out += tl.sum(pm[:, None] * v_block, axis=0)

    tl.store(out_ptr + b * N * D + n * D + tl.arange(0, D), out.to(tl.float16))


# ---------------------------------------------------------------------------
# Python wrapper
# ---------------------------------------------------------------------------
class TritonDCAttentionDecode:
    """Drop-in replacement for _forward_decode_batch using fused Triton kernels."""

    def __init__(self, dc_attn):
        self.dc_attn = dc_attn
        self.N = dc_attn.num_heads
        self.D = dc_attn.head_dim
        self.S = dc_attn.max_seq_len
        self.window_size = dc_attn.window_size
        self.scaling = dc_attn.scaling
        self._logits_buf = None
        self._mixed_buf = None

    def _get_bufs(self, B, device, dtype):
        needed = B * self.N * self.S
        if self._logits_buf is None or self._logits_buf.numel() < needed:
            max_b = self.dc_attn.k_cache.shape[0]
            self._logits_buf = torch.empty(
                max_b, self.N, self.S, device=device, dtype=torch.float16)
            self._mixed_buf = torch.empty(
                max_b, self.N, self.S, device=device, dtype=torch.float16)
        return self._logits_buf, self._mixed_buf

    @torch.no_grad()
    def forward(self, positions, hidden_states, q, k, v, seq_lens, num_reqs):
        B = num_reqs
        N, D, S = self.N, self.D, self.S
        dc = self.dc_attn

        pos_wrapped = positions % S

        qw = dc.dyn_w_proj.compute_weights(hidden_states[:B].unsqueeze(1))
        pre_w = qw[:, 0, 0].contiguous()
        post_w = qw[:, 0, 1].contiguous()

        k_cache = dc.k_cache
        v_cache = dc.v_cache
        out = torch.empty(B, N * D, device=q.device, dtype=q.dtype)
        logits_buf, mixed_buf = self._get_bufs(B, q.device, q.dtype)

        BLOCK_S = 128 if S > 128 else S

        _dc_logits_kernel[(B * N,)](
            q, k[:B], pos_wrapped, k_cache, logits_buf,
            self.scaling,
            N=N, S=S, D=D,
            stride_kv_b=k_cache.stride(0),
            stride_kv_n=k_cache.stride(1),
            BLOCK_S=BLOCK_S,
            num_warps=4,
        )

        _dc_mix_softmax_kernel[(B,)](
            logits_buf, pre_w, post_w, mixed_buf,
            positions, seq_lens,
            N=N, S=S, WINDOW=self.window_size,
            BLOCK_S=BLOCK_S,
            num_warps=16,
        )

        _dc_v_output_kernel[(B * N,)](
            mixed_buf, v[:B], pos_wrapped, v_cache, out,
            N=N, S=S, D=D,
            stride_kv_b=v_cache.stride(0),
            stride_kv_n=v_cache.stride(1),
            BLOCK_S=BLOCK_S,
            num_warps=4,
        )

        return dc.wo(out)
