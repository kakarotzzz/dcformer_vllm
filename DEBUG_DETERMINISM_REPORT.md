# DCFormer vLLM 非确定性问题排查报告

## 1. 问题描述

`CUDA_VISIBLE_DEVICES=1 python test_real_weights.py` 两次运行产生不同的生成结果，
但单独测试 DC attention kernel（如 `bench_triton_dc.py`）结果是一致的。

## 2. 排查方法

### 2.1 添加中间张量 dump 机制

利用 `model.py` 中已有的 `_dbg()` 机制（通过环境变量 `DCFORMER_DUMP` 开启），
在以下位置补充了 debug 输出：

- **`DCFormerModel.forward`**: 增加 `===FORWARD===` 标记，方便区分每次 forward pass
- **`DCFormerDecoderLayer.forward` 的 MUDD 路径**（原来只有 non-MUDD 路径有 debug）：
  - `mudd_res`: residual 路径结果
  - `mudd_norm0/1/2`: 各 pathway 的 layernorm 输出
  - `mudd_xq/xk/xv`: 送入 attention 的 q/k/v 输入
  - `mudd_attn`: attention 输出
  - `mudd_h`: attention 后加 residual
  - `mudd_mlpin`: MLP 输入（post_attention_layernorm 后）
  - `mudd_mlp`: MLP 输出
  - `mudd_out`: 最终层输出

每个 tensor 记录 shape、md5 hash、abs sum，用于精确比对。

### 2.2 创建对比脚本 `debug_determinism.py`

自动运行两次 `test_real_weights.py --eager --max-tokens 3`（独立进程），
分别将 dump 写入 `/tmp/dcformer_debug/run0.txt` 和 `run1.txt`，然后逐行对比。

运行方式：
```bash
CUDA_VISIBLE_DEVICES=1 python debug_determinism.py --max-tokens 3
```

支持选项：
- `--deterministic`：开启 `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG`
- `--max-tokens N`：控制生成长度
- `--only-compare`：只对比已有 dump，不重新运行

## 3. 测试结果

### 3.1 基线测试（Triton decode 正常运行）

配置：`--eager --max-tokens 3`，`real_model`（32层，MUDD+DC+KVShift+ME 全开）

**结果**：18101 个中间张量中有 10559 个不一致。

**关键发现 — 非确定性的传播路径**：

| Forward Pass | 阶段 | 非工作区张量差异 | 说明 |
|---|---|---|---|
| fwd#0（prefill, 64 tokens） | warmup-1 profiling | **0 个** | 完全一致 |
| fwd#1（decode, 1 token） | warmup-1 首次 decode | **0 个** | 实际模型输出完全一致 |
| fwd#2（prefill, 6 tokens） | warmup-2 prefill | **0 个** | 完全一致 |
| fwd#3（decode, 1 token） | warmup-2 首次 decode | **全面发散** | 从 DC0:attn_out 开始 |

**fwd#1 的详细分析**（首次 decode step）：

```
✓ embed          - 完全一致
✓ L0:in          - 完全一致
✓ Li0:ln1        - 完全一致
✓ DC0:q          - QKV projection 一致
✓ DC0:k          - 一致
✓ DC0:v          - 一致
✓ DC0:kcache_pre - KV cache 一致
✓ DC0:vcache_pre - 一致
✓ DC0:pre_w      - DC cross-head weights 一致
✓ DC0:post_w     - 一致
✗ DC0:logits_buf_post - Triton 工作区有微小差异（Δsum=0.0005, rel=7.86e-06）
✓ DC0:mixed_buf_post  - softmax 后一致（吸收了微小差异）
✓ DC0:attn_out        - 注意力输出完全一致
✓ Li0:attn, ln2, mlp  - 全部一致
```

**结论**：fwd#1 中 `_dc_logits_kernel` 的输出（`logits_buf`）有微小 fp16 差异，
但被 softmax 归一化吸收，实际模型输出不受影响。

**fwd#3 的详细分析**（发散开始）：

```
✓ embed          - 一致（同一个 token）
✓ me_stacked     - 一致
✓ L0:in          - 一致
✓ Li0:ln1        - 一致
✓ DC0:q/k/v      - 一致
✓ DC0:kcache_pre - 一致
✓ DC0:pre_w/post_w - 一致
✗ DC0:logits_buf_pre  - 有差异（上一步遗留，Δ=0.0005）
✗ DC0:logits_buf_post - 差异变大！（Δsum=0.7187, rel=2.7e-3）
✗ DC0:mixed_buf_post  - softmax 未能完全吸收（Δ=0.0057）
✗ DC0:attn_out        - 发散！（Δsum=0.0979）
   → 之后所有层全面发散，级联扩散
```

**核心问题**：所有显式输入（q, k, v, k_cache, pre_w, post_w）完全一致，
但 `_dc_logits_kernel` 输出差异从 fwd#1 的 0.0005 跳变到 fwd#3 的 0.7187
（约 1400 倍放大），导致差异穿透 softmax 到达 attn_out。

### 3.2 关键实验：禁用 Triton decode 路径

在 `dc_attn_core_impl` 中增加 `DCFORMER_NO_TRITON_DECODE` 环境变量，
强制 decode 时也走 `_prefill_loop_core`（纯 PyTorch 实现）：

```bash
DCFORMER_NO_TRITON_DECODE=1 CUDA_VISIBLE_DEVICES=1 python debug_determinism.py --max-tokens 3
```

**结果**：

```
ALL intermediate values are BIT-IDENTICAL across both runs!
```

**18101 个张量全部 bit-level 一致！** 这证明：
- cuBLAS（线性层、MLP）是确定性的
- FlashAttention（global 层）是确定性的
- KV Shift Triton kernel 是确定性的
- MUDD Triton kernel 是确定性的
- **非确定性 100% 来自 DC attention 的 Triton decode kernels**

### 3.3 尝试修复 1：将工作区 buffer 改为 float32（失败）

将 `_logits_buf` 和 `_mixed_buf` 从 `torch.float16` 改为 `torch.float32`，
并修改 Triton kernel 中的 `tl.dot` 不再强制 cast 到 `tl.float16`。

**结果**：仍然有非确定性（11703 个张量不一致）。已回退此修改。

### 3.4 隔离 kernel 测试

创建 `test_triton_dc_kernels.py`，单独测试三个 Triton kernel：

#### 3.4.1 单步测试（单次调用，随机输入）

每个 kernel 单独在两个进程中运行一次，比较结果：

```
Kernel 1 (_dc_logits_kernel):   MATCH
Kernel 2 (_dc_mix_softmax_kernel): MATCH
Kernel 3 (_dc_v_output_kernel):  MATCH
```

**单步情况下跨进程完全一致。** 问题不在单次调用。

#### 3.4.2 多步 decode 模拟（连续调用，cache 累积）

模拟真实 decode：每步写入 cache + 计算 logits，50 步后比较：

```
logits_buf: 5/50 steps DIFFER (first at step 1)
mixed_buf:  8/50 steps DIFFER (first at step 1)
out:        8/50 steps DIFFER (first at step 1)
```

**非确定性在多步累积时出现。**

#### 3.4.3 定位到精确的非确定性位置

kernel1 only 多步测试显示：

```
k_cache:    ALL 50 STEPS MATCH    ← cache 写入完全一致！
logits_buf: 5/50 steps DIFFER     ← 读取结果不一致

step  1: (0, 23,  1) ← s == step == pos
step  8: (0, 22,  8), (0, 27,  8)
step  9: (0,  8,  9)
step 11: (0, 28, 11), (0, 29, 11)
step 41: (0, 14, 41), (0, 15, 41)
```

**关键发现**：不一致的 `s` 坐标总是等于当前 step 号（即 `s == pos`），
也就是 **刚在同一个 kernel 调用中写入 cache 的位置**。

### 3.5 根因确认：write-then-read 内存冒险

`_dc_logits_kernel` 内部先 `tl.store` 写入 k_cache，再在循环中 `tl.load` 读取 k_cache。
当循环读到 `s == pos` 时，读的正是刚写入的地址。

**Triton 编译器在 JIT 编译时，可能将 store 和后续 load 的指令顺序重排**
（因为地址是运行时动态计算的，编译器无法静态判断地址重叠），
导致不同编译实例产生不同的指令调度，某些情况下 load 先于 store 执行，
读到 cache 中的旧值。

#### 3.5.1 验证实验 1：分离 cache 写入

将 cache 写入放在 PyTorch 中（`k_cache[:, :, pos, :] = k_cur`），
Triton kernel 只做 read-only 的 logits 计算：

```
ALL STEPS MATCH -- write-read hazard confirmed!
```

#### 3.5.2 验证实验 2：添加 `tl.debug_barrier()`

在 cache write 和 logits read 之间添加 `tl.debug_barrier()`
（编译为 `__syncthreads()`，同时起到 memory fence 作用）：

```
ALL STEPS MATCH -- debug_barrier fix works!
```

### 3.6 修复：在 `_dc_logits_kernel` 和 `_dc_v_output_kernel` 中添加 barrier

两个 kernel 都有相同的 fused cache write + read 模式：

```python
# _dc_logits_kernel
tl.store(k_cache_ptr + ..., k_cur)    # cache write
tl.debug_barrier()                     # ← 新增 fence
q = tl.load(q_ptr + ...)              # q load
for s_start in ...:                    # cache read loop
    k_block = tl.load(k_cache_ptr + ...)

# _dc_v_output_kernel
tl.store(v_cache_ptr + ..., v_cur)    # cache write
tl.debug_barrier()                     # ← 新增 fence
for s_start in ...:                    # cache read loop
    v_block = tl.load(v_cache_ptr + ...)
```

### 3.7 修复后全模型端到端测试

```bash
CUDA_VISIBLE_DEVICES=1 python debug_determinism.py --max-tokens 10
```

**结果**：

```
ALL intermediate values are BIT-IDENTICAL across both runs!
```

**问题完全解决。** 所有中间张量跨进程 bit-level 一致。

## 4. 当前代码改动汇总

| 文件 | 改动 | 状态 |
|---|---|---|
| `dcformer_vllm/model.py` | 增加 MUDD 路径的 `_dbg` 调用 + forward 标记 | ✅ 调试工具 |
| `dcformer_vllm/dc_attention.py` | 增加 `DCFORMER_NO_TRITON_DECODE` 开关 | ✅ 调试工具 |
| `dcformer_vllm/triton_dc_attention.py` | `_dc_logits_kernel` + `_dc_v_output_kernel` 添加 `tl.debug_barrier()` | ✅ **修复** |
| `debug_determinism.py` | 新文件，全模型自动对比脚本 | ✅ 调试工具 |
| `test_triton_dc_kernels.py` | 新文件，kernel 级隔离测试脚本 | ✅ 测试工具 |

## 5. 结论

| 结论 | 证据 |
|---|---|
| **根因是 Triton kernel 中 fused cache write + read 的内存冒险** | 分离后一致，加 barrier 后一致 |
| Triton 编译器可能将 store 和后续 load 重排 | 不同进程的编译实例产生不同调度 |
| `tl.debug_barrier()` 可以修复此问题 | 隔离测试 + 全模型测试均验证通过 |
| 非确定性只影响 `s == pos` 的 logit 值 | 详细 diff 分析显示坐标规律 |
| 其他所有组件（cuBLAS、FlashAttn、KVShift、MUDD）都是确定性的 | 禁用 DC Triton 后零差异 |

## 6. 注意事项

### 关于 `tl.debug_barrier()` 的性能影响

`tl.debug_barrier()` 编译为 CUDA 的 `__syncthreads()`，在 thread block 内是轻量操作。
由于每个 kernel 调用只执行一次 barrier（不在循环内），对性能的影响应该极小。

### 后续 kernel 优化时注意

当重写或优化 DC attention Triton kernels 时，如果继续使用 fused cache write + read 模式，
**必须**在 store 和 load 之间添加 memory fence。可选方案：
1. `tl.debug_barrier()`（当前方案，简单有效）
2. 将 cache write 拆分到独立 kernel（增加 kernel launch 开销）
3. 将当前 token 的 dot product 单独计算（不读 cache），然后合并

## 7. 快速复现命令

```bash
cd /nas2/zhencheng/project/dcformer_vllm

# 全模型端到端确定性验证（约 5 分钟）
CUDA_VISIBLE_DEVICES=1 python debug_determinism.py --max-tokens 10

# kernel 级隔离测试
CUDA_VISIBLE_DEVICES=1 python test_triton_dc_kernels.py --intra           # 进程内确定性
CUDA_VISIBLE_DEVICES=1 python test_triton_dc_kernels.py --compare-per-kernel  # 跨进程单步
CUDA_VISIBLE_DEVICES=1 python test_triton_dc_kernels.py --compare-multi       # 跨进程多步
CUDA_VISIBLE_DEVICES=1 python test_triton_dc_kernels.py --compare-multi-fenced # 跨进程多步(fenced)

# 禁用 Triton decode 的 fallback 模式
DCFORMER_NO_TRITON_DECODE=1 CUDA_VISIBLE_DEVICES=1 python test_real_weights.py --eager --max-tokens 200
```
