"""Isolated determinism test for DC attention Triton decode kernels.

Tests each of the 3 kernels independently:
  Kernel 1: _dc_logits_kernel   (Q@K^T * scaling)
  Kernel 2: _dc_mix_softmax_kernel (pre_mix + mask + softmax + post_mix)
  Kernel 3: _dc_v_output_kernel (mixed_probs @ V)

Modes:
  --run       : Run kernels and save results to a .pt file
  --compare   : Spawn two subprocesses and compare their results
  --intra     : Check within-process determinism (run 10x, compare)
"""

import argparse
import hashlib
import os
import subprocess
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dcformer_vllm.triton_dc_attention import (
    _dc_logits_kernel,
    _dc_mix_softmax_kernel,
    _dc_v_output_kernel,
)

# ---------- Model hyperparameters (match real config) ----------
N = 32           # num_attention_heads
D = 64           # head_dim
S = 256          # max_seq_len = min(256, 2*256)
WINDOW = 256     # window_size
SCALING = D ** -0.5
BLOCK_S = 128    # S > 128


def md5(t: torch.Tensor) -> str:
    return hashlib.md5(t.cpu().contiguous().numpy().tobytes()).hexdigest()


def make_inputs(seed: int, device: str, B: int = 1, pos_val: int = 100):
    """Create deterministic inputs that simulate a decode step."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    q = torch.randn(B, N * D, device=device, dtype=torch.float16)
    q = q.view(B, N, D)
    k_cur = torch.randn(B, N, D, device=device, dtype=torch.float16)
    v_cur = torch.randn(B, N, D, device=device, dtype=torch.float16)

    k_cache = torch.randn(B, N, S, D, device=device, dtype=torch.float16)
    v_cache = torch.randn(B, N, S, D, device=device, dtype=torch.float16)

    positions = torch.tensor([pos_val] * B, device=device, dtype=torch.int64)
    pos_wrapped = positions % S
    seq_lens = torch.tensor([pos_val + 1] * B, device=device, dtype=torch.int32)

    pre_w = torch.randn(B, N, N, device=device, dtype=torch.float32)
    post_w = torch.randn(B, N, N, device=device, dtype=torch.float32)

    return dict(
        q=q, k_cur=k_cur, v_cur=v_cur,
        k_cache=k_cache, v_cache=v_cache,
        positions=positions, pos_wrapped=pos_wrapped, seq_lens=seq_lens,
        pre_w=pre_w, post_w=post_w,
    )


def run_kernel1(inp, B=1):
    """Run _dc_logits_kernel and return logits_buf."""
    k_cache = inp['k_cache'].clone()
    logits_buf = torch.zeros(B, N, S, device=inp['q'].device, dtype=torch.float16)
    _dc_logits_kernel[(B * N,)](
        inp['q'], inp['k_cur'], inp['pos_wrapped'], k_cache, logits_buf,
        SCALING,
        N=N, S=S, D=D,
        stride_kv_b=k_cache.stride(0),
        stride_kv_n=k_cache.stride(1),
        BLOCK_S=BLOCK_S,
        num_warps=4,
    )
    return logits_buf, k_cache


def run_kernel2(logits_buf, inp, B=1):
    """Run _dc_mix_softmax_kernel and return mixed_buf."""
    mixed_buf = torch.zeros(B, N, S, device=logits_buf.device, dtype=torch.float16)
    _dc_mix_softmax_kernel[(B,)](
        logits_buf, inp['pre_w'], inp['post_w'], mixed_buf,
        inp['positions'], inp['seq_lens'],
        N=N, S=S, WINDOW=WINDOW,
        BLOCK_S=BLOCK_S,
        num_warps=16,
    )
    return mixed_buf


def run_kernel3(mixed_buf, inp, B=1):
    """Run _dc_v_output_kernel and return output."""
    v_cache = inp['v_cache'].clone()
    out = torch.empty(B, N * D, device=mixed_buf.device, dtype=torch.float16)
    _dc_v_output_kernel[(B * N,)](
        mixed_buf, inp['v_cur'], inp['pos_wrapped'], v_cache, out,
        N=N, S=S, D=D,
        stride_kv_b=v_cache.stride(0),
        stride_kv_n=v_cache.stride(1),
        BLOCK_S=BLOCK_S,
        num_warps=4,
    )
    return out, v_cache


def run_pipeline(seed=42, device='cuda', B=1, pos_val=100):
    """Run all 3 kernels end-to-end and return results dict."""
    inp = make_inputs(seed, device, B, pos_val)
    logits_buf, k_cache_out = run_kernel1(inp, B)
    mixed_buf = run_kernel2(logits_buf, inp, B)
    out, v_cache_out = run_kernel3(mixed_buf, inp, B)
    return dict(
        logits_buf=logits_buf,
        mixed_buf=mixed_buf,
        out=out,
        k_cache_out=k_cache_out,
        v_cache_out=v_cache_out,
    )


def mode_intra(device):
    """Within-process determinism: run 10 times, check bit-exactness."""
    print("=" * 70)
    print("INTRA-PROCESS DETERMINISM TEST")
    print("=" * 70)

    N_RUNS = 10
    SEEDS = [42, 123]

    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        results = []
        for i in range(N_RUNS):
            r = run_pipeline(seed=seed, device=device)
            results.append(r)

        for key in ['logits_buf', 'mixed_buf', 'out']:
            hashes = [md5(r[key]) for r in results]
            unique = len(set(hashes))
            status = "PASS (bit-exact)" if unique == 1 else f"FAIL ({unique} unique)"
            print(f"  {key:15s}: {status}  [{hashes[0][:16]}]")
            if unique > 1:
                ref = results[0][key]
                for i, r in enumerate(results[1:], 1):
                    diff = (ref.float() - r[key].float()).abs()
                    if diff.max() > 0:
                        print(f"    run {i}: max_diff={diff.max().item():.6e}, "
                              f"count_diff={(diff > 0).sum().item()}")


def mode_run(device, output_file):
    """Run pipeline once, save results to file."""
    print(f"Running pipeline, saving to {output_file}")
    r = run_pipeline(seed=42, device=device)

    save_dict = {}
    for key, val in r.items():
        save_dict[key] = val.cpu()
        print(f"  {key:15s}: md5={md5(val)[:16]}  "
              f"abssum={val.float().abs().sum().item():.6f}")

    torch.save(save_dict, output_file)
    print(f"Saved to {output_file}")


def mode_compare(device):
    """Spawn two subprocesses, compare their results."""
    print("=" * 70)
    print("CROSS-PROCESS DETERMINISM TEST")
    print("=" * 70)

    script = os.path.abspath(__file__)
    cuda_dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0')

    files = []
    for i in range(2):
        out_file = f"/tmp/dc_kernel_test_{os.getpid()}_{i}.pt"
        files.append(out_file)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = cuda_dev
        cmd = [sys.executable, script, '--run', '--output', out_file,
               '--device', 'cuda']
        print(f"\nSpawning subprocess {i}: {' '.join(cmd)}")
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(result.stdout)
        if result.returncode != 0:
            print(f"STDERR: {result.stderr}")
            print(f"Process {i} failed with code {result.returncode}")
            return

    print("\n--- Comparing results ---")
    r0 = torch.load(files[0], map_location='cpu', weights_only=True)
    r1 = torch.load(files[1], map_location='cpu', weights_only=True)

    all_match = True
    for key in ['logits_buf', 'mixed_buf', 'out', 'k_cache_out', 'v_cache_out']:
        h0 = md5(r0[key])
        h1 = md5(r1[key])
        match = h0 == h1
        status = "MATCH" if match else "DIFFER"
        print(f"  {key:15s}: {status}")
        print(f"    proc0: {h0[:16]}  proc1: {h1[:16]}")
        if not match:
            all_match = False
            diff = (r0[key].float() - r1[key].float()).abs()
            print(f"    max_diff={diff.max().item():.6e}, "
                  f"count_diff={(diff > 0).sum().item()}, "
                  f"mean_diff={diff[diff > 0].mean().item():.6e}")

    print(f"\n{'=' * 70}")
    if all_match:
        print("RESULT: ALL KERNELS ARE CROSS-PROCESS DETERMINISTIC")
    else:
        print("RESULT: NON-DETERMINISM DETECTED")
    print(f"{'=' * 70}")

    for f in files:
        if os.path.exists(f):
            os.remove(f)


def mode_compare_per_kernel(device):
    """Spawn two subprocesses per kernel to isolate which kernel is non-deterministic."""
    print("=" * 70)
    print("PER-KERNEL CROSS-PROCESS DETERMINISM TEST")
    print("=" * 70)

    script = os.path.abspath(__file__)
    cuda_dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0')

    for kernel_name in ['kernel1', 'kernel2', 'kernel3']:
        print(f"\n{'─' * 50}")
        print(f"Testing {kernel_name}")
        print(f"{'─' * 50}")

        files = []
        for i in range(2):
            out_file = f"/tmp/dc_ktest_{os.getpid()}_{kernel_name}_{i}.pt"
            files.append(out_file)
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = cuda_dev
            cmd = [sys.executable, script, '--run-single', kernel_name,
                   '--output', out_file, '--device', 'cuda']
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if result.stdout.strip():
                print(f"  proc{i}: {result.stdout.strip()}")
            if result.returncode != 0:
                print(f"  STDERR: {result.stderr}")
                print(f"  Process {i} failed!")
                break

        if len(files) == 2 and all(os.path.exists(f) for f in files):
            r0 = torch.load(files[0], map_location='cpu', weights_only=True)
            r1 = torch.load(files[1], map_location='cpu', weights_only=True)

            for key in r0:
                h0, h1 = md5(r0[key]), md5(r1[key])
                match = h0 == h1
                status = "MATCH" if match else "DIFFER"
                print(f"  {key:20s}: {status} [{h0[:16]}] vs [{h1[:16]}]")
                if not match:
                    diff = (r0[key].float() - r1[key].float()).abs()
                    print(f"    max_diff={diff.max().item():.6e}, "
                          f"count_diff={(diff > 0).sum().item()}, "
                          f"mean_diff={diff[diff > 0].mean().item():.6e}")

        for f in files:
            if os.path.exists(f):
                os.remove(f)


def mode_run_single(kernel_name, device, output_file):
    """Run a single kernel in isolation and save output."""
    B = 1
    inp = make_inputs(seed=42, device=device, B=B, pos_val=100)

    save_dict = {}
    if kernel_name == 'kernel1':
        logits_buf, k_cache_out = run_kernel1(inp, B)
        save_dict['logits_buf'] = logits_buf.cpu()
        save_dict['k_cache_out'] = k_cache_out.cpu()
        print(f"kernel1: logits_buf md5={md5(logits_buf)[:16]}")

    elif kernel_name == 'kernel2':
        logits_buf, _ = run_kernel1(inp, B)
        mixed_buf = run_kernel2(logits_buf, inp, B)
        save_dict['logits_buf'] = logits_buf.cpu()
        save_dict['mixed_buf'] = mixed_buf.cpu()
        print(f"kernel2: mixed_buf md5={md5(mixed_buf)[:16]}")

    elif kernel_name == 'kernel3':
        logits_buf, _ = run_kernel1(inp, B)
        mixed_buf = run_kernel2(logits_buf, inp, B)
        out, v_cache_out = run_kernel3(mixed_buf, inp, B)
        save_dict['mixed_buf'] = mixed_buf.cpu()
        save_dict['out'] = out.cpu()
        save_dict['v_cache_out'] = v_cache_out.cpu()
        print(f"kernel3: out md5={md5(out)[:16]}")

    torch.save(save_dict, output_file)


def run_multi_step(seed=42, device='cuda', B=1, num_steps=50):
    """Simulate multiple decode steps with progressive cache updates."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    q_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)
    k_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)
    v_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)
    hidden_all = torch.randn(num_steps, B, N, N, device=device, dtype=torch.float32)

    k_cache = torch.zeros(B, N, S, D, device=device, dtype=torch.float16)
    v_cache = torch.zeros(B, N, S, D, device=device, dtype=torch.float16)
    logits_buf = torch.zeros(B, N, S, device=device, dtype=torch.float16)
    mixed_buf = torch.zeros(B, N, S, device=device, dtype=torch.float16)

    outputs = []

    for step in range(num_steps):
        pos_val = step
        positions = torch.tensor([pos_val] * B, device=device, dtype=torch.int64)
        pos_wrapped = positions % S
        seq_lens = torch.tensor([pos_val + 1] * B, device=device, dtype=torch.int32)

        pre_w = hidden_all[step] + torch.eye(N, device=device, dtype=torch.float32)
        post_w = hidden_all[step] * 0.5 + torch.eye(N, device=device, dtype=torch.float32)

        logits_buf.zero_()
        _dc_logits_kernel[(B * N,)](
            q_all[step], k_all[step], pos_wrapped, k_cache, logits_buf,
            SCALING,
            N=N, S=S, D=D,
            stride_kv_b=k_cache.stride(0),
            stride_kv_n=k_cache.stride(1),
            BLOCK_S=BLOCK_S,
            num_warps=4,
        )

        mixed_buf.zero_()
        _dc_mix_softmax_kernel[(B,)](
            logits_buf, pre_w, post_w, mixed_buf,
            positions, seq_lens,
            N=N, S=S, WINDOW=WINDOW,
            BLOCK_S=BLOCK_S,
            num_warps=16,
        )

        out = torch.empty(B, N * D, device=device, dtype=torch.float16)
        _dc_v_output_kernel[(B * N,)](
            mixed_buf, v_all[step], pos_wrapped, v_cache, out,
            N=N, S=S, D=D,
            stride_kv_b=v_cache.stride(0),
            stride_kv_n=v_cache.stride(1),
            BLOCK_S=BLOCK_S,
            num_warps=4,
        )

        outputs.append(dict(
            logits_buf=logits_buf.clone().cpu(),
            mixed_buf=mixed_buf.clone().cpu(),
            out=out.cpu(),
        ))

    return outputs


def run_multi_step_kernel1_only(seed=42, device='cuda', B=1, num_steps=50):
    """Multi-step simulation running only kernel1 to isolate k_cache write/read issues."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    q_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)
    k_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)

    k_cache = torch.zeros(B, N, S, D, device=device, dtype=torch.float16)
    logits_buf = torch.zeros(B, N, S, device=device, dtype=torch.float16)

    outputs = []
    cache_snapshots = []

    for step in range(num_steps):
        pos_val = step
        pos_wrapped = torch.tensor([pos_val % S] * B, device=device, dtype=torch.int64)

        logits_buf.zero_()
        _dc_logits_kernel[(B * N,)](
            q_all[step], k_all[step], pos_wrapped, k_cache, logits_buf,
            SCALING,
            N=N, S=S, D=D,
            stride_kv_b=k_cache.stride(0),
            stride_kv_n=k_cache.stride(1),
            BLOCK_S=BLOCK_S,
            num_warps=4,
        )
        outputs.append(logits_buf.clone().cpu())
        cache_snapshots.append(k_cache.clone().cpu())

    return outputs, cache_snapshots


@triton.jit
def _dc_logits_kernel_read_only(
    q_ptr, pos_wrapped_ptr, k_cache_ptr, logits_ptr, scaling,
    N: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
    stride_kv_b: tl.constexpr, stride_kv_n: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Same as _dc_logits_kernel but WITHOUT the fused cache write."""
    pid = tl.program_id(0)
    b = pid // N
    n = pid % N
    d_range = tl.arange(0, D)

    q = tl.load(q_ptr + b * N * D + n * D + d_range).to(tl.float32)

    for s_start in tl.static_range(0, S, BLOCK_S):
        s_idx = s_start + tl.arange(0, BLOCK_S)
        s_mask = s_idx < S
        k_off = (b * stride_kv_b + n * stride_kv_n
                 + s_idx[:, None] * D + tl.arange(0, D)[None, :])
        k_block = tl.load(k_cache_ptr + k_off,
                          mask=s_mask[:, None], other=0.0).to(tl.float32)
        logits = tl.sum(q[None, :] * k_block, axis=1) * scaling
        tl.store(logits_ptr + b * N * S + n * S + s_idx,
                 logits.to(tl.float16), mask=s_mask)


@triton.jit
def _dc_logits_kernel_fenced(
    q_ptr, k_cur_ptr, pos_wrapped_ptr, k_cache_ptr, logits_ptr, scaling,
    N: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
    stride_kv_b: tl.constexpr, stride_kv_n: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """_dc_logits_kernel with debug_barrier after cache write to prevent WAR hazard."""
    pid = tl.program_id(0)
    b = pid // N
    n = pid % N
    d_range = tl.arange(0, D)

    pos = tl.load(pos_wrapped_ptr + b)
    k_cur = tl.load(k_cur_ptr + b * N * D + n * D + d_range)
    tl.store(
        k_cache_ptr + b * stride_kv_b + n * stride_kv_n + pos * D + d_range,
        k_cur,
    )

    tl.debug_barrier()

    q = tl.load(q_ptr + b * N * D + n * D + d_range).to(tl.float32)

    for s_start in tl.static_range(0, S, BLOCK_S):
        s_idx = s_start + tl.arange(0, BLOCK_S)
        s_mask = s_idx < S
        k_off = (b * stride_kv_b + n * stride_kv_n
                 + s_idx[:, None] * D + tl.arange(0, D)[None, :])
        k_block = tl.load(k_cache_ptr + k_off,
                          mask=s_mask[:, None], other=0.0).to(tl.float32)
        logits = tl.sum(q[None, :] * k_block, axis=1) * scaling
        tl.store(logits_ptr + b * N * S + n * S + s_idx,
                 logits.to(tl.float16), mask=s_mask)


def run_multi_step_split(seed=42, device='cuda', B=1, num_steps=50):
    """Multi-step with SPLIT cache write (PyTorch) and logits read (Triton kernel)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    q_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)
    k_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)

    k_cache = torch.zeros(B, N, S, D, device=device, dtype=torch.float16)
    logits_buf = torch.zeros(B, N, S, device=device, dtype=torch.float16)

    outputs = []

    for step in range(num_steps):
        pos_val = step
        pos_wrapped = pos_val % S

        # Cache write in PyTorch (separate from kernel)
        k_cache[:, :, pos_wrapped, :] = k_all[step]

        logits_buf.zero_()
        _dc_logits_kernel_read_only[(B * N,)](
            q_all[step],
            torch.tensor([pos_wrapped] * B, device=device, dtype=torch.int64),
            k_cache, logits_buf,
            SCALING,
            N=N, S=S, D=D,
            stride_kv_b=k_cache.stride(0),
            stride_kv_n=k_cache.stride(1),
            BLOCK_S=BLOCK_S,
            num_warps=4,
        )
        outputs.append(logits_buf.clone().cpu())

    return outputs


def mode_run_multi(device, output_file, num_steps=50, clear_cache=False):
    """Run multi-step simulation and save results."""
    if clear_cache:
        import shutil
        cache_dir = os.path.expanduser('~/.triton/cache')
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
            print(f"Cleared Triton cache: {cache_dir}")

    outputs = run_multi_step(seed=42, device=device, num_steps=num_steps)
    save_dict = {}
    for step, out in enumerate(outputs):
        for key, val in out.items():
            save_dict[f"step{step}_{key}"] = val
    torch.save(save_dict, output_file)
    print(f"Saved {num_steps} steps to {output_file}")

    for step in [0, num_steps // 4, num_steps // 2, num_steps - 1]:
        out = outputs[step]
        print(f"  step {step:3d}: logits={md5(out['logits_buf'])[:12]} "
              f"mixed={md5(out['mixed_buf'])[:12]} "
              f"out={md5(out['out'])[:12]}")


def run_multi_step_fenced(seed=42, device='cuda', B=1, num_steps=50):
    """Multi-step using the fenced kernel (debug_barrier after cache write)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    q_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)
    k_all = torch.randn(num_steps, B, N, D, device=device, dtype=torch.float16)

    k_cache = torch.zeros(B, N, S, D, device=device, dtype=torch.float16)
    logits_buf = torch.zeros(B, N, S, device=device, dtype=torch.float16)

    outputs = []

    for step in range(num_steps):
        pos_val = step
        pos_wrapped = torch.tensor([pos_val % S] * B, device=device, dtype=torch.int64)

        logits_buf.zero_()
        _dc_logits_kernel_fenced[(B * N,)](
            q_all[step], k_all[step], pos_wrapped, k_cache, logits_buf,
            SCALING,
            N=N, S=S, D=D,
            stride_kv_b=k_cache.stride(0),
            stride_kv_n=k_cache.stride(1),
            BLOCK_S=BLOCK_S,
            num_warps=4,
        )
        outputs.append(logits_buf.clone().cpu())

    return outputs


def mode_run_multi_k1(device, output_file, num_steps=50, clear_cache=False):
    """Run kernel1-only multi-step simulation and save."""
    if clear_cache:
        import shutil
        cache_dir = os.path.expanduser('~/.triton/cache')
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
            print(f"Cleared Triton cache: {cache_dir}")

    outputs, caches = run_multi_step_kernel1_only(seed=42, device=device, num_steps=num_steps)
    save_dict = {}
    for step in range(num_steps):
        save_dict[f"step{step}_logits"] = outputs[step]
        save_dict[f"step{step}_cache"] = caches[step]
    torch.save(save_dict, output_file)
    print(f"Saved {num_steps} kernel1 steps to {output_file}")

    for step in [0, 1, 2, num_steps - 1]:
        print(f"  step {step:3d}: logits={md5(outputs[step])[:12]} "
              f"cache={md5(caches[step])[:12]}")


def mode_compare_multi_k1(device, num_steps=50):
    """Cross-process kernel1-only multi-step comparison with detailed diff."""
    print("=" * 70)
    print("KERNEL 1 ONLY: CROSS-PROCESS MULTI-STEP DETERMINISM TEST")
    print("=" * 70)

    script = os.path.abspath(__file__)
    cuda_dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0')

    files = []
    for i in range(2):
        out_file = f"/tmp/dc_k1multi_{os.getpid()}_{i}.pt"
        files.append(out_file)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = cuda_dev
        cmd = [sys.executable, script, '--run-multi-k1',
               '--output', out_file, '--device', 'cuda',
               '--num-steps', str(num_steps)]
        print(f"\nSpawning subprocess {i}...")
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(result.stdout.strip())
        if result.returncode != 0:
            print(f"STDERR: {result.stderr}")
            return

    print("\n--- Comparing kernel1 results across steps ---")
    r0 = torch.load(files[0], map_location='cpu', weights_only=True)
    r1 = torch.load(files[1], map_location='cpu', weights_only=True)

    for key_type, desc in [('logits', 'logits_buf'), ('cache', 'k_cache')]:
        n_diff = 0
        for step in range(num_steps):
            key = f"step{step}_{key_type}"
            t0, t1 = r0[key], r1[key]
            h0, h1 = md5(t0), md5(t1)
            if h0 != h1:
                n_diff += 1
                diff = (t0.float() - t1.float()).abs()
                nz = (diff > 0).nonzero(as_tuple=False)
                print(f"  step {step:3d} {desc}: DIFFER  max={diff.max().item():.6e} "
                      f"count={(diff > 0).sum().item()}")
                for idx in nz[:5]:
                    coord = tuple(idx.tolist())
                    print(f"    [{coord}]: proc0={t0[coord].item():.6f} "
                          f"proc1={t1[coord].item():.6f} "
                          f"diff={diff[coord].item():.6e}")

        if n_diff == 0:
            print(f"  {desc:15s}: ALL {num_steps} STEPS MATCH")
        else:
            print(f"  {desc:15s}: {n_diff}/{num_steps} steps DIFFER")

    for f in files:
        if os.path.exists(f):
            os.remove(f)


def mode_compare_fenced(device, num_steps=50):
    """Cross-process test with fenced kernel to verify barrier fix."""
    print("=" * 70)
    print("FENCED KERNEL: CROSS-PROCESS MULTI-STEP DETERMINISM TEST")
    print("(tl.debug_barrier() after cache write)")
    print("=" * 70)

    script = os.path.abspath(__file__)
    cuda_dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0')

    files = []
    for i in range(2):
        out_file = f"/tmp/dc_fenced_{os.getpid()}_{i}.pt"
        files.append(out_file)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = cuda_dev
        cmd = [sys.executable, script, '--run-multi-fenced',
               '--output', out_file, '--device', 'cuda',
               '--num-steps', str(num_steps)]
        print(f"\nSpawning subprocess {i}...")
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(result.stdout.strip())
        if result.returncode != 0:
            print(f"STDERR: {result.stderr}")
            return

    print("\n--- Comparing fenced kernel results ---")
    r0 = torch.load(files[0], map_location='cpu', weights_only=True)
    r1 = torch.load(files[1], map_location='cpu', weights_only=True)

    n_diff = 0
    for step in range(num_steps):
        key = f"step{step}_logits"
        h0, h1 = md5(r0[key]), md5(r1[key])
        if h0 != h1:
            n_diff += 1
            diff = (r0[key].float() - r1[key].float()).abs()
            nz = (diff > 0).nonzero(as_tuple=False)
            print(f"  step {step:3d}: DIFFER  max={diff.max().item():.6e} "
                  f"count={(diff > 0).sum().item()}")
            for idx in nz[:5]:
                coord = tuple(idx.tolist())
                print(f"    [{coord}]: proc0={r0[key][coord].item():.6f} "
                      f"proc1={r1[key][coord].item():.6f}")

    if n_diff == 0:
        print("  ALL STEPS MATCH -- debug_barrier fix works!")
    else:
        print(f"  {n_diff}/{num_steps} steps DIFFER -- barrier not sufficient")

    print(f"\n{'=' * 70}")
    for f in files:
        if os.path.exists(f):
            os.remove(f)


def mode_compare_split(device, num_steps=50):
    """Cross-process test with split cache write to verify write-read hazard theory."""
    print("=" * 70)
    print("SPLIT CACHE WRITE: CROSS-PROCESS MULTI-STEP DETERMINISM TEST")
    print("(cache write in PyTorch, logits in read-only Triton kernel)")
    print("=" * 70)

    script = os.path.abspath(__file__)
    cuda_dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0')

    files = []
    for i in range(2):
        out_file = f"/tmp/dc_split_{os.getpid()}_{i}.pt"
        files.append(out_file)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = cuda_dev
        cmd = [sys.executable, script, '--run-multi-split',
               '--output', out_file, '--device', 'cuda',
               '--num-steps', str(num_steps)]
        print(f"\nSpawning subprocess {i}...")
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(result.stdout.strip())
        if result.returncode != 0:
            print(f"STDERR: {result.stderr}")
            return

    print("\n--- Comparing split results ---")
    r0 = torch.load(files[0], map_location='cpu', weights_only=True)
    r1 = torch.load(files[1], map_location='cpu', weights_only=True)

    n_diff = 0
    for step in range(num_steps):
        key = f"step{step}_logits"
        h0, h1 = md5(r0[key]), md5(r1[key])
        if h0 != h1:
            n_diff += 1
            diff = (r0[key].float() - r1[key].float()).abs()
            nz = (diff > 0).nonzero(as_tuple=False)
            print(f"  step {step:3d}: DIFFER  max={diff.max().item():.6e} "
                  f"count={(diff > 0).sum().item()}")
            for idx in nz[:5]:
                coord = tuple(idx.tolist())
                print(f"    [{coord}]: proc0={r0[key][coord].item():.6f} "
                      f"proc1={r1[key][coord].item():.6f}")

    if n_diff == 0:
        print("  ALL STEPS MATCH -- write-read hazard confirmed!")
    else:
        print(f"  {n_diff}/{num_steps} steps DIFFER")

    print(f"\n{'=' * 70}")
    for f in files:
        if os.path.exists(f):
            os.remove(f)


def mode_compare_multi(device, num_steps=50, clear_cache=False):
    """Cross-process multi-step comparison."""
    print("=" * 70)
    title = "CROSS-PROCESS MULTI-STEP DETERMINISM TEST"
    if clear_cache:
        title += " (Triton cache cleared between runs)"
    print(title)
    print("=" * 70)

    script = os.path.abspath(__file__)
    cuda_dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0')

    files = []
    for i in range(2):
        out_file = f"/tmp/dc_multi_{os.getpid()}_{i}.pt"
        files.append(out_file)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = cuda_dev
        cmd = [sys.executable, script, '--run-multi',
               '--output', out_file, '--device', 'cuda',
               '--num-steps', str(num_steps)]
        if clear_cache and i == 1:
            cmd.append('--clear-cache')
        print(f"\nSpawning subprocess {i}...")
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(result.stdout.strip())
        if result.returncode != 0:
            print(f"STDERR: {result.stderr}")
            return

    print("\n--- Comparing results across steps ---")
    r0 = torch.load(files[0], map_location='cpu', weights_only=True)
    r1 = torch.load(files[1], map_location='cpu', weights_only=True)

    first_diff = {}
    for key_type in ['logits_buf', 'mixed_buf', 'out']:
        first_diff[key_type] = None
        n_diff = 0
        for step in range(num_steps):
            key = f"step{step}_{key_type}"
            h0, h1 = md5(r0[key]), md5(r1[key])
            if h0 != h1:
                n_diff += 1
                if first_diff[key_type] is None:
                    first_diff[key_type] = step
                    diff = (r0[key].float() - r1[key].float()).abs()
                    print(f"  {key_type} FIRST DIFF at step {step}: "
                          f"max={diff.max().item():.6e}, "
                          f"count={(diff > 0).sum().item()}")

        if n_diff == 0:
            print(f"  {key_type:15s}: ALL {num_steps} STEPS MATCH")
        else:
            print(f"  {key_type:15s}: {n_diff}/{num_steps} steps DIFFER "
                  f"(first at step {first_diff[key_type]})")

    print(f"\n{'=' * 70}")
    all_match = all(v is None for v in first_diff.values())
    if all_match:
        print("RESULT: ALL STEPS CROSS-PROCESS DETERMINISTIC")
    else:
        print("RESULT: NON-DETERMINISM DETECTED IN MULTI-STEP")
    print(f"{'=' * 70}")

    for f in files:
        if os.path.exists(f):
            os.remove(f)


def main():
    parser = argparse.ArgumentParser(description="DC Triton kernel determinism test")
    parser.add_argument('--intra', action='store_true',
                        help='Within-process determinism test')
    parser.add_argument('--compare', action='store_true',
                        help='Cross-process full pipeline comparison')
    parser.add_argument('--compare-per-kernel', action='store_true',
                        help='Cross-process per-kernel comparison')
    parser.add_argument('--run', action='store_true',
                        help='Run pipeline and save (used by --compare)')
    parser.add_argument('--run-single', type=str, choices=['kernel1', 'kernel2', 'kernel3'],
                        help='Run single kernel and save (used by --compare-per-kernel)')
    parser.add_argument('--run-multi', action='store_true',
                        help='Run multi-step simulation and save')
    parser.add_argument('--run-multi-k1', action='store_true',
                        help='Run multi-step kernel1-only and save')
    parser.add_argument('--compare-multi', action='store_true',
                        help='Cross-process multi-step comparison')
    parser.add_argument('--compare-multi-k1', action='store_true',
                        help='Cross-process kernel1-only multi-step comparison')
    parser.add_argument('--run-multi-split', action='store_true',
                        help='Run multi-step with split cache write')
    parser.add_argument('--compare-multi-split', action='store_true',
                        help='Cross-process multi-step with split cache write')
    parser.add_argument('--run-multi-fenced', action='store_true',
                        help='Run multi-step with fenced kernel')
    parser.add_argument('--compare-multi-fenced', action='store_true',
                        help='Cross-process multi-step with fenced kernel')
    parser.add_argument('--clear-cache', action='store_true',
                        help='Clear Triton cache before run')
    parser.add_argument('--num-steps', type=int, default=50)
    parser.add_argument('--output', type=str, default='/tmp/dc_kernel_test.pt')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    if args.run:
        mode_run(args.device, args.output)
    elif args.run_single:
        mode_run_single(args.run_single, args.device, args.output)
    elif args.run_multi:
        mode_run_multi(args.device, args.output, args.num_steps, args.clear_cache)
    elif args.run_multi_k1:
        mode_run_multi_k1(args.device, args.output, args.num_steps, args.clear_cache)
    elif args.intra:
        mode_intra(args.device)
    elif args.compare:
        mode_compare(args.device)
    elif args.compare_per_kernel:
        mode_compare_per_kernel(args.device)
    elif args.compare_multi:
        mode_compare_multi(args.device, args.num_steps, args.clear_cache)
    elif args.compare_multi_k1:
        mode_compare_multi_k1(args.device, args.num_steps)
    elif args.run_multi_split:
        outputs = run_multi_step_split(seed=42, device=args.device, num_steps=args.num_steps)
        save_dict = {f"step{i}_logits": outputs[i] for i in range(len(outputs))}
        torch.save(save_dict, args.output)
        print(f"Saved {args.num_steps} split steps to {args.output}")
        for s in [0, 1, 2, args.num_steps - 1]:
            print(f"  step {s:3d}: logits={md5(outputs[s])[:12]}")
    elif args.compare_multi_split:
        mode_compare_split(args.device, args.num_steps)
    elif args.run_multi_fenced:
        outputs = run_multi_step_fenced(seed=42, device=args.device, num_steps=args.num_steps)
        save_dict = {f"step{i}_logits": outputs[i] for i in range(len(outputs))}
        torch.save(save_dict, args.output)
        print(f"Saved {args.num_steps} fenced steps to {args.output}")
        for s in [0, 1, 2, args.num_steps - 1]:
            print(f"  step {s:3d}: logits={md5(outputs[s])[:12]}")
    elif args.compare_multi_fenced:
        mode_compare_fenced(args.device, args.num_steps)
    else:
        print("Running all tests...\n")
        mode_intra(args.device)
        print()
        mode_compare_per_kernel(args.device)
        print()
        mode_compare_multi(args.device, args.num_steps)


if __name__ == '__main__':
    main()
