# 上游 vLLM 原生编译 / CUDA Graph 策略（与 DCFormer 对照）

本文基于仓库内 **`/nas2/zhencheng/project/vllm`** 源码（与 pip 安装的 vLLM 对齐），说明 vLLM V1 引擎的**官方编译方式**，并与 **`dcformer_vllm`** 当前做法对照；最后给出 **decoder 全图** 等选项是否“更优”的结论性建议。

---

## 1. 两套正交概念：Inductor 编译 vs CUDA Graph

| 维度 | 配置入口 | 含义 |
|------|----------|------|
| **是否 torch.compile** | `CompilationConfig.mode`（`CompilationMode`） | `NONE` = 纯 eager；`VLLM_COMPILE` = vLLM 自定义 Inductor 后端（默认 V1）等 |
| **CUDA Graph 形态** | `CompilationConfig.cudagraph_mode`（`CUDAGraphMode`） | 与 `mode` 正交：可在无 compile 时仍讨论 graph（文档说明）；**V1 上 graph 主要由 runner 使用** |

`enforce_eager=True` 时，vLLM 会把 **`compilation_config.mode` 置为 `NONE`** 且 **`cudagraph_mode` 置为 `NONE`**（等价于关闭 Inductor + CUDA Graph）。

---

## 2. `CompilationMode`（`vllm/config/compilation.py`）

| 值 | 名称 | 含义 |
|----|------|------|
| 0 | `NONE` | 不应用 torch.compile，模型按 PyTorch eager 执行 |
| 1 | `STOCK_TORCH_COMPILE` | 标准 `torch.compile` 流水线 |
| 2 | `DYNAMO_TRACE_ONCE` | 单次 Dynamo trace，减少 guard 导致的重编译 |
| 3 | `VLLM_COMPILE` | **vLLM 自定义 Inductor 后端**：缓存、分片编译、shape 特化、自定义 pass（**V1 默认**） |

DCFormer 侧：`@support_torch_compile` 与 vLLM 内置 Llama/Qwen 等模型**同一套机制**；差异主要在 **`splitting_ops` / `static_forward_context` / 自定义算子** 的注册（见 [COMPILATION.md](COMPILATION.md)）。

---

## 3. `CUDAGraphMode`：原生已支持「decode 全图」

源码枚举与文档说明摘要（`CompilationConfig.cudagraph_mode` 字段 docstring）：

| 模式 | 行为摘要 |
|------|----------|
| **`NONE`** | 不捕获 CUDA Graph |
| **`PIECEWISE`** | 仅分片图：在 **splitting_ops**（如 attention 等）处切开，**不兼容 op 留在 graph 外** |
| **`FULL`** | **整段 forward 一张 full graph**；小模型/短 prompt 可能好；**很多 backend 不支持**，官方注释写 **一般不如 `FULL_AND_PIECEWISE`** |
| **`FULL_DECODE_ONLY`** | **仅 decode batch** 用 full graph；prefill 与混合 prefill-decode **不走 graph**。适合 **P/D 里 decode 实例**、prefill 不重要、**省显存** |
| **`FULL_AND_PIECEWISE`** | **decode 用 full graph，prefill / 混合 batch 用 piecewise**；注释写明 **多数模型默认且通常最省启动 + 性能最好** |

要点：**“decoder 阶段用 full graph”在原生 vLLM 里已经是默认组合的一部分**（`FULL_AND_PIECEWISE` 的 decode 侧），并不是 DCFormer 独有；若你强行改成 **纯 `FULL`**，反而可能因 **attention / 自定义算子不支持** 被配置逻辑 **降级** 或 **关 graph**（见 `resolve_cudagraph_mode_and_sizes` 与 `VllmConfig` 里对 backend 的检查）。

---

## 4. `splitting_ops` 与 `use_inductor_graph_partition`

### 4.1 `splitting_ops`（默认行为）

- **`None`**：`set_splitting_ops_for_v1` 会填入 **`_attention_ops`**（如 `vllm::unified_attention_with_output`、`vllm::unified_mla_attention_with_output`、Mamba、short_conv 等），用于 **piecewise** 时在 **这些算子处分图**。
- **`[]`（空列表）**：表示 **不把 attention 踢出整图**；与 **piecewise CUDAGraph** 组合时可能 **无效或触发模式重写**（源码会打日志并把 `FULL_AND_PIECEWISE` 调成 `FULL` 或 `NONE` 等，需看具体分支）。

### 4.2 `use_inductor_graph_partition`

- **`False`（平台默认 O2/O3）**：splitting 发生在 **Dynamo FX 级**，子图再交给 Inductor。
- **`True`**：在 **Inductor codegen 之后** 按 **`cudagraph_unsafe` 等规则** 分区，**先做大范围融合再切开**；需 **Torch ≥ 某版本**（上游 `CompilationConfig` 里校验 `is_torch_equal_or_newer`）。

**DCFormer** 在 `DCFormerModel.__init__` 里 **额外 append** 了 `mudd_*`、`kv_shift`、`dc_attn_core` 到 `splitting_ops`，并在 Torch ≥ 2.9.0.dev 时 **把 `use_inductor_graph_partition` 打开** —— 这是 **在原生机制之上** 为自定义算子补分区边界，**思路与上游一致**，只是 **split 点更多**。

---

## 5. 优化档位 `OptimizationLevel`（`vllm/config/vllm.py`）

平台会把 `O0`–`O3` 映射到一组默认 `compilation_config`，例如：

- **O0**：`cudagraph_mode=NONE`，fusion 全关。
- **O1**：`cudagraph_mode=PIECEWISE`。
- **O2 / O3**：`cudagraph_mode=FULL_AND_PIECEWISE`，`use_inductor_graph_partition=False`（**注意：这是 vLLM 默认优化档里的 partition 开关**）。

DCFormer 再在模型构造阶段 **覆盖/追加** 自己的 `splitting_ops` 与（满足版本时）`use_inductor_graph_partition=True`，因此 **同一 O2/O3 下**，DCFormer 的 **Inductor 可见图与切分点** 与 **纯 Llama 类模型** 不完全相同。

---

## 6. 与 DCFormer 是否「一样」？

| 项目 | 上游典型 Llama 类 | DCFormer（`dcformer_vllm`） |
|------|-------------------|---------------------------|
| `@support_torch_compile` + `dynamic_arg_dims` | 常用 | 有，同机制 |
| `CompilationMode.VLLM_COMPILE` | V1 默认路径 | 相同（非 eager 时） |
| `cudagraph_mode` | 默认 **`FULL_AND_PIECEWISE`**（高优化档） | **继承** vLLM 配置；未在模型里硬编码另一套 |
| **splitting_ops** | 默认 attention 等 | **额外**加入 MUDD / KVShift / `dc_attn_core` |
| **use_inductor_graph_partition** | 默认多为 **False** | Torch 足够新时 **显式 True**（更激进融合再切分） |
| **自定义算子 + `cudagraph_unsafe`** | `unified_attention_with_output` 等 | `dc_attn_core` 等 **同类标签** |
| **static_forward_context / no_compile_layers** | Attention / MoE 等 | DC 层、KVShift、整模 MUDD 状态 |

结论：**大框架与原生 vLLM 完全一致**（同一 `CompilationConfig` / CUDAGraphWrapper / Inductor 路径）；差异是 **更多 opaque op 与更细/更晚的分区**，这是 **自定义架构必需**，不是第二套编译器。

---

## 7. 有没有「性能更好」的通用改法？

### 7.1 已接近上限的默认：`FULL_AND_PIECEWISE`

对多数 serving 场景，上游明确推荐 **decode full + prefill piecewise**（`FULL_AND_PIECEWISE`），而不是 **全局 `FULL`**。

### 7.2 可考虑尝试的场景化选项

1. **`FULL_DECODE_ONLY`**  
   - 若 workload 以 **decode 为主**、prefill 很少或可在别实例做，可 **减显存**、仍保留 decode full graph 思路。  
   - 在 **CLI / API** 里通过 **`compilation_config` 字典** 传入（引擎参数 **`--compilation-config` / `-cc`**，见 `vllm/engine/arg_utils.py`）。

2. **保持 `FULL_AND_PIECEWISE`，调 `cudagraph_capture_sizes` / `max_cudagraph_capture_size`**  
   - 控制 **捕获哪些 batch token 数**，在 **启动时间** 与 **覆盖度** 之间权衡（上游 `CompilationConfig` 文档有说明）。

3. **`use_inductor_graph_partition=True`（DCFormer 已在 Torch 新版本上打开）**  
   - 与上游默认 O2/O3 相比，DCFormer **更积极**；若遇 **兼容问题** 可临时关回 **False** 对照性能/稳定性。

4. **纯 `FULL`**  
   - 仅当 **模型整段 forward 均被 CUDAGraph 支持** 且平台检测通过时才有意义；DCFormer 含 **CPU ME、多自定义 op、Triton 内写 cache** 等，**通常不适合指望比 `FULL_AND_PIECEWISE` 更快**；上游注释也倾向 **不推荐作为通用默认**。

### 7.3 DCFormer 特有注意点

- **ME + CUDA Graph**：依赖 **`CUDAGraphWrapper` hook** 在 replay 前刷新 buffer；改 `cudagraph_mode` 或关闭 graph 时行为会变，需一并验证。  
- **Triton DC kernel**：与 Inductor **独立**；确定性修复见 `triton_dc_attention.py` 与 `DEBUG_DETERMINISM_REPORT.md`。

---

## 8. 如何在运行时覆盖（示例）

通过 vLLM 的 **`compilation_config`** 合并进 `LLM(...)` 或 CLI `-cc` JSON（字段名与 `CompilationConfig` 一致），例如仅调整 CUDA Graph 模式（**具体值以当前 vLLM 版本枚举名为准**）：

```python
LLM(
    model="...",
    compilation_config={
        "cudagraph_mode": "FULL_DECODE_ONLY",  # 或 FULL_AND_PIECEWISE / PIECEWISE / NONE / FULL
        # "use_inductor_graph_partition": False,  # 若需与上游 O2 默认对齐做 A/B
    },
)
```

**注意**：`VllmConfig.post_init` 里会根据 **平台、attention backend、speculative decoding、ubatching** 等 **重写** `cudagraph_mode`，最终以日志与生效配置为准。

---

## 9. 源码索引（上游）

| 主题 | 路径（本仓库 `vllm/` 下） |
|------|---------------------------|
| `CompilationMode` / `CUDAGraphMode` / `CompilationConfig` | `vllm/config/compilation.py` |
| 优化档与默认 `cudagraph_mode` | `vllm/config/vllm.py`（`OPTIMIZATION_LEVEL_*`） |
| `set_splitting_ops_for_v1`、`resolve_cudagraph_mode_and_sizes` | `vllm/config/compilation.py` |
| `support_torch_compile` | `vllm/compilation/decorators.py` |
| CUDA Graph 包装 | `vllm/compilation/cuda_graph.py` |
| Engine 参数 `-cc` | `vllm/engine/arg_utils.py` |

---

## 10. 与 DCFormer 文档的关系

- **DCFormer 工程内如何接 vLLM**：见 [COMPILATION.md](COMPILATION.md)。  
- **本文**：说明 **上游原生** 语义与默认值，并回答「是否一样 / decode full graph 是否更优」。

若你后续固定某一 vLLM **tag/commit**，可在本文件头注明版本号，避免枚举名与校验逻辑随上游变更产生偏差。
