# DCFormer vLLM — Optimization Log

Running ledger of performance experiments on the `dcformer_vllm` project.
Every entry records **what was tried**, **why**, and **the measured delta**
— including attempts that did *not* improve (or that regressed) perf, so we
don't re-try the same thing by accident.

## Benchmark setup

Unless stated otherwise, every row in every table below was measured with:

```bash
VLLM_DISABLE_COMPILE_CACHE=1 CUDA_VISIBLE_DEVICES=7 \
    python test_real_weights.py --dummy [--no-me]
```

- Single H100, `--dummy` weights, `max_model_len=256`, `max_num_seqs=1`,
  `gpu_memory_utilization=0.8`, `dtype=float16`, `max_tokens=200`.
- Throughput is the `Decode tok/s` line printed by `test_real_weights.py`,
  averaged across 5 benchmark rounds (the script itself prints best + avg
  latency; we quote the avg).
- Baseline run with `--no-me` fixed at ≈ **41.1 tok/s** throughout this
  log (architecture loses the `me_part` contribution entirely when ME is
  disabled, so it's not the same model — but it's the natural upper bound
  for a "best-case" we can target with ME ON).

## Scoreboard (ME ON, --dummy, GPU7)

| # | Attempt | Result tok/s | Δ vs prev | Verdict |
|---|---|---|---|---|
| 0 | Initial (ME ON, before any work) | (old, ~mid-30s per user report) | — | — |
| 1 | Simplify `update_me_buffers` + cache hook lookup | **38.4** | +2–3 | ✅ kept |
| 2 | (in progress) | | | |

Target: ≈ 40 tok/s with ME ON.

---

## Entry 1 — Minimize per-step CPU overhead for ME (positive)

**Hypothesis.** The CPU-side ME update ran *before every CUDA-graph replay*
inside a `CUDAGraphWrapper.__call__` hook. The existing implementation
spent noticeably more per-step CPU time than the equivalent path in the
old standalone `dreamily-v3.5-deploy/app/main_cuda.py` (`build_de_mudd_embeds`),
specifically from:

- 2 × `torch.cuda.Stream(device)` allocations per decode step;
- 20 × `pin_memory()` calls on the F.embedding result (each ~30–50 μs);
- 20 × `with torch.cuda.stream(...)` Python context switches;
- an unconditional `buf[:num_tokens].to(dtype)` cast per ME in the
  consumer paths even though `set_default_torch_dtype(model.dtype)`
  already made the buffer dtype match;
- recursive `_find_dcformer_model(self.runnable)` walk on every hook call.

Total estimated overhead: ~1.8–2.2 ms / step ≈ 7–8 % of a 24 ms decode step.

**Change.** See `dcformer_vllm/model.py`:

- `update_me_buffers`: reduced to a straight loop mirroring
  `build_de_mudd_embeds` — `F.embedding(ids_cpu, w_cpu)` followed by a
  blocking `buf[:num_tokens].copy_(embed)`. No `pin_memory`, no
  side streams, no `with torch.cuda.stream`.
- `_get_me_bufs` / `_mudd_prepare_op`: only cast when the buffer dtype
  actually differs from the requested dtype.
- `_install_me_cudagraph_hook`: cache the resolved `DCFormerModel`
  (`self._dcformer_me_owner`) on the wrapper instance, so subsequent
  calls skip the recursive walk.

**Result.** `--dummy`, ME ON, GPU7:

| | tok/s |
|---|---|
| baseline (`--no-me`) | 41.1 |
| ME ON after this entry | **38.4** |
| gap to baseline | 2.7 |

**Verdict.** ✅ **kept**. CPU-side ME overhead is now ~130 μs/step (≈0.5 %
of a decode step). The remaining gap is dominated by GPU-side ME work
(per-layer `torch.cat([me_part, _hidden])` and the larger `_hidden` inside
`triton_mudd_mix`).

---

## Template for future entries

```
## Entry N — <one-line summary> (positive / neutral / negative)

**Hypothesis.** <what we expected to change and by how much>

**Change.** <minimal code-level description with file references>

**Result.** `--dummy`, ME ON, GPU7:

| setting | tok/s |
|---|---|
| baseline | <num> |
| after this entry | <num> |
| delta | +/- <num> |

**Verdict.** ✅ kept / 🟡 kept-with-caveats / ❌ reverted.

**Notes.** <why it worked or why it didn't; anything we learned that
should rule out a similar future attempt>
```
