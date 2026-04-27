"""Triton kernel for MUDD mix: fused einsum + pathway construction + postnorm.

Replaces the eager PyTorch:
    compose = einsum('LTD, CTL -> CTD', hidden, dw)
    pathway[c] = x + compose[c]                 (c < C-1)
    pathway[C-1] = x + postnorm(compose[C-1])   (last pathway)

with a single fused GPU kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mudd_mix_kernel(
    # Input pointers
    x_ptr,        # [T, D]
    hidden_ptr,   # [L, T, D]
    dw_ptr,       # [C, T, L]
    # Output pointer
    out_ptr,      # [C, T, D]
    # Postnorm weight pointer (ignored when has_postnorm=False)
    pn_w_ptr,     # [D]
    # Dimensions
    T, D, L,
    C_val: tl.constexpr,
    # Postnorm epsilon
    eps,
    # Flags
    has_postnorm: tl.constexpr,   # postnorm on last pathway
    add_residual: tl.constexpr,   # add x to pathways
    # Strides for x  [T, D]
    stride_xt, stride_xd,
    # Strides for hidden [L, T, D]
    stride_hl, stride_ht, stride_hd,
    # Strides for dw [C, T, L]
    stride_dwc, stride_dwt, stride_dwl,
    # Strides for out [C, T, D]
    stride_oc, stride_ot, stride_od,
    # Block size
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    # -- weighted sum over L hidden layers --
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    dw_base = dw_ptr + pid_c * stride_dwc + pid_t * stride_dwt
    h_base = hidden_ptr + pid_t * stride_ht

    for l in range(L):
        w = tl.load(dw_base + l * stride_dwl).to(tl.float32)
        h = tl.load(h_base + l * stride_hl + d_offs * stride_hd,
                     mask=d_mask, other=0.0)
        acc += w * h.to(tl.float32)

    # -- pathway construction --
    if add_residual:
        x_val = tl.load(x_ptr + pid_t * stride_xt + d_offs * stride_xd,
                         mask=d_mask, other=0.0).to(tl.float32)

        if has_postnorm:
            is_last = (pid_c == C_val - 1)
            if is_last:
                var = tl.sum(acc * acc, axis=0) / D
                rstd = tl.math.rsqrt(var + eps)
                normed = acc * rstd
                pn_w = tl.load(pn_w_ptr + d_offs,
                               mask=d_mask, other=1.0).to(tl.float32)
                result = x_val + normed * pn_w
            else:
                result = x_val + acc
        else:
            result = x_val + acc
    else:
        result = acc

    # -- store --
    out_off = pid_c * stride_oc + pid_t * stride_ot + d_offs * stride_od
    tl.store(out_ptr + out_off, result.to(x_ptr.dtype.element_ty),
             mask=d_mask)


def triton_mudd_mix(
    x: torch.Tensor,           # [T, D]
    hidden: torch.Tensor,      # [L, T, D]
    dw: torch.Tensor,          # [C, T, L]
    postnorm_weight: torch.Tensor | None,  # [D] or None
    eps: float = 1e-6,
    add_residual: bool = True,
) -> torch.Tensor:
    """Fused MUDD mix: einsum + pathway + optional postnorm.

    Returns:
        pathways: [C, T, D]
    """
    L, T, D = hidden.shape
    C = dw.shape[0]
    assert dw.shape == (C, T, L), f"dw shape mismatch: {dw.shape} vs ({C}, {T}, {L})"
    assert x.shape == (T, D), f"x shape mismatch: {x.shape} vs ({T}, {D})"

    out = torch.empty(C, T, D, device=x.device, dtype=x.dtype)

    has_postnorm = postnorm_weight is not None
    pn_w_ptr = postnorm_weight if has_postnorm else x  # dummy ptr

    BLOCK_D = triton.next_power_of_2(D)

    grid = (T, C)
    _mudd_mix_kernel[grid](
        x, hidden, dw, out, pn_w_ptr,
        T, D, L,
        C_val=C,
        eps=eps,
        has_postnorm=has_postnorm,
        add_residual=add_residual,
        stride_xt=x.stride(0), stride_xd=x.stride(1),
        stride_hl=hidden.stride(0), stride_ht=hidden.stride(1),
        stride_hd=hidden.stride(2),
        stride_dwc=dw.stride(0), stride_dwt=dw.stride(1),
        stride_dwl=dw.stride(2),
        stride_oc=out.stride(0), stride_ot=out.stride(1),
        stride_od=out.stride(2),
        BLOCK_D=BLOCK_D,
    )
    return out
