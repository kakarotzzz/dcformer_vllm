"""Test correctness of Triton MUDD kernel vs PyTorch reference."""

import torch
import sys
sys.path.insert(0, '.')
from dcformer_vllm.triton_mudd import triton_mudd_mix


def ref_mudd_mix(x, hidden, dw, postnorm_weight=None, eps=1e-6,
                 add_residual=True):
    """Reference implementation in PyTorch (eager)."""
    compose = torch.einsum('LTD, CTL -> CTD', hidden.to(x.dtype), dw)
    C = compose.shape[0]
    pathways = []
    for j in range(C):
        h = compose[j]
        if add_residual:
            if postnorm_weight is not None and j == C - 1:
                # RMSNorm in float32 with direct_scale
                h_f = h.float()
                var = h_f.pow(2).mean(dim=-1, keepdim=True)
                normed = (h_f * torch.rsqrt(var + eps)).to(h.dtype)
                normed = normed * postnorm_weight.to(h.dtype)
                pathways.append(x + normed)
            else:
                pathways.append(x + h)
        else:
            pathways.append(h)
    return torch.stack(pathways, dim=0)


def test_basic(T, D, L, C, dtype, has_postnorm, add_residual):
    torch.manual_seed(42)
    x = torch.randn(T, D, device='cuda', dtype=dtype)
    hidden = torch.randn(L, T, D, device='cuda', dtype=dtype)
    dw = torch.randn(C, T, L, device='cuda', dtype=dtype)
    pn_w = torch.randn(D, device='cuda', dtype=dtype) if has_postnorm else None

    ref = ref_mudd_mix(x, hidden, dw, pn_w, eps=1e-6,
                       add_residual=add_residual)
    out = triton_mudd_mix(x, hidden, dw, pn_w, eps=1e-6,
                          add_residual=add_residual)

    max_diff = (ref - out).abs().max().item()
    mean_diff = (ref - out).abs().mean().item()
    ref_abs = ref.abs().mean().item()
    rel_err = mean_diff / (ref_abs + 1e-8)

    tol = 0.2 if dtype == torch.bfloat16 else 0.1
    status = "PASS" if max_diff < tol else "FAIL"
    print(f"  [{status}] T={T:4d} D={D:4d} L={L:2d} C={C} "
          f"postnorm={has_postnorm} residual={add_residual} "
          f"dtype={dtype}  max_diff={max_diff:.6f} rel_err={rel_err:.6f}")
    return max_diff < tol


def test_perf(T, D, L, C, dtype):
    """Benchmark Triton vs PyTorch."""
    torch.manual_seed(42)
    x = torch.randn(T, D, device='cuda', dtype=dtype)
    hidden = torch.randn(L, T, D, device='cuda', dtype=dtype)
    dw = torch.randn(C, T, L, device='cuda', dtype=dtype)
    pn_w = torch.randn(D, device='cuda', dtype=dtype)

    # Warmup
    for _ in range(10):
        ref_mudd_mix(x, hidden, dw, pn_w)
        triton_mudd_mix(x, hidden, dw, pn_w)
    torch.cuda.synchronize()

    import time
    N = 100

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        ref_mudd_mix(x, hidden, dw, pn_w)
    torch.cuda.synchronize()
    t_ref = (time.perf_counter() - t0) / N * 1000

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        triton_mudd_mix(x, hidden, dw, pn_w)
    torch.cuda.synchronize()
    t_tri = (time.perf_counter() - t0) / N * 1000

    speedup = t_ref / t_tri
    print(f"  T={T:4d} L={L:2d}  PyTorch={t_ref:.3f}ms  "
          f"Triton={t_tri:.3f}ms  speedup={speedup:.2f}x")


if __name__ == "__main__":
    print("=== Correctness Tests ===")
    all_pass = True
    for dtype in [torch.float16, torch.bfloat16]:
        for T in [1, 4, 128, 256]:
            for L in [7, 12, 24]:
                for has_pn in [True, False]:
                    for add_res in [True, False]:
                        ok = test_basic(T, 2048, L, 4, dtype, has_pn, add_res)
                        all_pass = all_pass and ok

    print(f"\n{'ALL PASSED' if all_pass else 'SOME FAILED'}")

    print("\n=== Performance (T=1, decode) ===")
    for L in [7, 12, 24]:
        test_perf(1, 2048, L, 4, torch.float16)

    print("\n=== Performance (T=256, prefill) ===")
    for L in [7, 12, 24]:
        test_perf(256, 2048, L, 4, torch.float16)
