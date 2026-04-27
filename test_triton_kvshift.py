"""Correctness & performance test for Triton KV Shift kernels."""

import torch
import time
import sys


def ref_kv_shift_decode(key, value, hidden_k, hidden_v,
                        dw_proj_k, dw_proj_v, k_cache, v_cache):
    """Reference PyTorch decode: matches KVShiftVLLM._forward_decode."""
    B = key.shape[0]
    batch_idx = torch.arange(B, device=key.device)

    k_cache[batch_idx, 1] = key
    v_cache[batch_idx, 1] = value

    shift_k = k_cache[batch_idx, 0].clone()
    shift_v = v_cache[batch_idx, 0].clone()

    kg = torch.sigmoid(torch.einsum("td,dmp->tmp", hidden_k, dw_proj_k))
    vg = torch.sigmoid(torch.einsum("td,dmp->tmp", hidden_v, dw_proj_v))

    key_out = kg * key + (1.0 - kg) * shift_k
    value_out = vg * value + (1.0 - vg) * shift_v

    k_cache[:, 0].copy_(k_cache[:, 1])
    v_cache[:, 0].copy_(v_cache[:, 1])
    return key_out, value_out


def ref_kv_shift_prefill(key, value, hidden_k, hidden_v,
                         dw_proj_k, dw_proj_v, qsl, k_cache, v_cache):
    """Reference PyTorch prefill: matches KVShiftVLLM._forward_prefill_request."""
    T, N, HD = key.shape
    num_reqs = qsl.shape[0] - 1
    max_seqs = k_cache.shape[0]
    out_k = torch.empty_like(key)
    out_v = torch.empty_like(value)

    for i in range(num_reqs):
        start = int(qsl[i].item())
        end = int(qsl[i + 1].item())
        t = end - start
        req_slot = i % max_seqs

        ks = key[start:end]
        vs = value[start:end]
        hk = hidden_k[start:end]
        hv = hidden_v[start:end]

        k_cache[req_slot, 0] = ks[0].to(k_cache.dtype)
        v_cache[req_slot, 0] = vs[0].to(v_cache.dtype)
        k_cache[req_slot, 1] = ks[-1].to(k_cache.dtype)
        v_cache[req_slot, 1] = vs[-1].to(v_cache.dtype)

        shift_k = torch.cat([k_cache[req_slot, 0:1].to(ks.dtype), ks[:-1]], dim=0)
        shift_v = torch.cat([v_cache[req_slot, 0:1].to(vs.dtype), vs[:-1]], dim=0)

        kg = torch.sigmoid(torch.einsum("td,dmp->tmp", hk, dw_proj_k))
        vg = torch.sigmoid(torch.einsum("td,dmp->tmp", hv, dw_proj_v))

        out_k[start:end] = kg * ks + (1.0 - kg) * shift_k
        out_v[start:end] = vg * vs + (1.0 - vg) * shift_v

    k_cache[:, 0].copy_(k_cache[:, 1])
    v_cache[:, 0].copy_(v_cache[:, 1])
    return out_k, out_v


def test_decode():
    from dcformer_vllm.triton_kvshift import triton_kv_shift_decode

    print("=== Decode correctness tests ===")
    for dtype in [torch.float16, torch.bfloat16]:
        for B in [1, 4, 8]:
            for N, HD, dim in [(32, 64, 2048), (4, 128, 2048)]:
                max_seqs = 16
                key = torch.randn(B, N, HD, device="cuda", dtype=dtype)
                value = torch.randn(B, N, HD, device="cuda", dtype=dtype)
                hidden_k = torch.randn(B, dim, device="cuda", dtype=dtype)
                hidden_v = torch.randn(B, dim, device="cuda", dtype=dtype)
                dw_proj_k = torch.randn(dim, N, 1, device="cuda", dtype=dtype) * 0.01
                dw_proj_v = torch.randn(dim, N, 1, device="cuda", dtype=dtype) * 0.01

                k_cache_ref = torch.randn(max_seqs, 2, N, HD, device="cuda", dtype=dtype)
                v_cache_ref = torch.randn(max_seqs, 2, N, HD, device="cuda", dtype=dtype)
                k_cache_tri = k_cache_ref.clone()
                v_cache_tri = v_cache_ref.clone()

                ref_k, ref_v = ref_kv_shift_decode(
                    key, value, hidden_k, hidden_v,
                    dw_proj_k, dw_proj_v, k_cache_ref, v_cache_ref)

                tri_k, tri_v = triton_kv_shift_decode(
                    key, value, hidden_k, hidden_v,
                    dw_proj_k, dw_proj_v, k_cache_tri, v_cache_tri)

                atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
                rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2

                k_close = torch.allclose(ref_k, tri_k, atol=atol, rtol=rtol)
                v_close = torch.allclose(ref_v, tri_v, atol=atol, rtol=rtol)
                cache_k_close = torch.allclose(
                    k_cache_ref[:B], k_cache_tri[:B], atol=atol, rtol=rtol)

                max_k = (ref_k - tri_k).abs().max().item()
                max_v = (ref_v - tri_v).abs().max().item()

                status = "PASS" if (k_close and v_close and cache_k_close) else "FAIL"
                print(f"  {status}  B={B} N={N} HD={HD} {dtype}  "
                      f"max_diff_k={max_k:.6f} max_diff_v={max_v:.6f}")
                if status == "FAIL":
                    print(f"    k_close={k_close} v_close={v_close} cache_close={cache_k_close}")


def test_prefill():
    from dcformer_vllm.triton_kvshift import triton_kv_shift_prefill

    print("\n=== Prefill correctness tests ===")
    for dtype in [torch.float16, torch.bfloat16]:
        for num_reqs, lens in [(1, [32]), (2, [16, 24]), (3, [8, 12, 20])]:
            N, HD, dim = 32, 64, 2048
            max_seqs = 16
            T = sum(lens)
            qsl = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()),
                                device="cuda", dtype=torch.int32)

            key = torch.randn(T, N, HD, device="cuda", dtype=dtype)
            value = torch.randn(T, N, HD, device="cuda", dtype=dtype)
            hidden_k = torch.randn(T, dim, device="cuda", dtype=dtype)
            hidden_v = torch.randn(T, dim, device="cuda", dtype=dtype)
            dw_proj_k = torch.randn(dim, N, 1, device="cuda", dtype=dtype) * 0.01
            dw_proj_v = torch.randn(dim, N, 1, device="cuda", dtype=dtype) * 0.01

            k_cache_ref = torch.zeros(max_seqs, 2, N, HD, device="cuda", dtype=dtype)
            v_cache_ref = torch.zeros(max_seqs, 2, N, HD, device="cuda", dtype=dtype)
            k_cache_tri = k_cache_ref.clone()
            v_cache_tri = v_cache_ref.clone()

            ref_k, ref_v = ref_kv_shift_prefill(
                key, value, hidden_k, hidden_v,
                dw_proj_k, dw_proj_v, qsl, k_cache_ref, v_cache_ref)

            tri_k, tri_v = triton_kv_shift_prefill(
                key, value, hidden_k, hidden_v,
                dw_proj_k, dw_proj_v, qsl, k_cache_tri, v_cache_tri)

            atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2

            k_close = torch.allclose(ref_k, tri_k, atol=atol, rtol=rtol)
            v_close = torch.allclose(ref_v, tri_v, atol=atol, rtol=rtol)
            cache_close = torch.allclose(
                k_cache_ref[:num_reqs], k_cache_tri[:num_reqs], atol=atol, rtol=rtol)

            max_k = (ref_k - tri_k).abs().max().item()
            max_v = (ref_v - tri_v).abs().max().item()

            status = "PASS" if (k_close and v_close and cache_close) else "FAIL"
            print(f"  {status}  reqs={num_reqs} lens={lens} {dtype}  "
                  f"max_diff_k={max_k:.6f} max_diff_v={max_v:.6f}")
            if status == "FAIL":
                print(f"    k_close={k_close} v_close={v_close} cache_close={cache_close}")


def test_perf():
    from dcformer_vllm.triton_kvshift import triton_kv_shift_decode

    print("\n=== Decode performance ===")
    B, N, HD, dim = 1, 32, 64, 2048
    dtype = torch.bfloat16
    max_seqs = 16

    key = torch.randn(B, N, HD, device="cuda", dtype=dtype)
    value = torch.randn(B, N, HD, device="cuda", dtype=dtype)
    hidden_k = torch.randn(B, dim, device="cuda", dtype=dtype)
    hidden_v = torch.randn(B, dim, device="cuda", dtype=dtype)
    dw_proj_k = torch.randn(dim, N, 1, device="cuda", dtype=dtype) * 0.01
    dw_proj_v = torch.randn(dim, N, 1, device="cuda", dtype=dtype) * 0.01

    warmup, iters = 50, 200

    # --- Reference (PyTorch) ---
    for _ in range(warmup):
        k_cache = torch.randn(max_seqs, 2, N, HD, device="cuda", dtype=dtype)
        v_cache = torch.randn(max_seqs, 2, N, HD, device="cuda", dtype=dtype)
        ref_kv_shift_decode(key, value, hidden_k, hidden_v,
                            dw_proj_k, dw_proj_v, k_cache, v_cache)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        ref_kv_shift_decode(key, value, hidden_k, hidden_v,
                            dw_proj_k, dw_proj_v, k_cache, v_cache)
    torch.cuda.synchronize()
    ref_ms = (time.perf_counter() - t0) / iters * 1000

    # --- Triton ---
    for _ in range(warmup):
        k_cache = torch.randn(max_seqs, 2, N, HD, device="cuda", dtype=dtype)
        v_cache = torch.randn(max_seqs, 2, N, HD, device="cuda", dtype=dtype)
        triton_kv_shift_decode(key, value, hidden_k, hidden_v,
                               dw_proj_k, dw_proj_v, k_cache, v_cache)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        triton_kv_shift_decode(key, value, hidden_k, hidden_v,
                               dw_proj_k, dw_proj_v, k_cache, v_cache)
    torch.cuda.synchronize()
    tri_ms = (time.perf_counter() - t0) / iters * 1000

    print(f"  PyTorch: {ref_ms:.3f} ms/iter")
    print(f"  Triton:  {tri_ms:.3f} ms/iter")
    print(f"  Speedup: {ref_ms / tri_ms:.2f}x")


if __name__ == "__main__":
    test_decode()
    test_prefill()
    test_perf()
