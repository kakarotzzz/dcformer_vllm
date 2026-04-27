# DCFormer vLLM：编译与执行方式说明

本文档概括当前仓库里 **vLLM / PyTorch 编译**、**CUDA Graph**、**自定义算子** 与 **Triton JIT** 如何配合，以及各脚本如何切换模式。

---

## 1. 总览：三层“编译”

| 层级 | 技术 | 作用域 | 说明 |
|------|------|--------|------|
| **A. vLLM 引擎** | `enforce_eager`、`compilation_config` | 整次 `LLM(...)` 会话 | 是否走 Inductor + 是否启用 vLLM 的 CUDA Graph 捕获 |
| **B. PyTorch / Inductor** | `torch.compile`（由 vLLM 驱动） | `DCFormerModel` 主体 | 对可编译子图做融合；在 **splitting op** 处切开 |
| **C. Triton** | `@triton.jit` + JIT 缓存 | DC / MUDD / KVShift 等 kernel | 与 A/B 独立：首次运行编译到 `~/.triton/cache`，运行时执行 GPU kernel |

A 与 B 由 vLLM 配置统一控制；C 在自定义算子或模块内部被 Python 直接调用。

---

## 2. vLLM 侧：默认 vs Eager

### 2.1 `enforce_eager`

- **`enforce_eager=True`**（如 `test_real_weights.py --eager`）：关闭 torch.compile 与 vLLM 的 CUDA Graph，等价于 Inductor `CompilationMode.NONE`。
- **`enforce_eager=False`（默认）**：允许 vLLM 按 `compilation_config` 做图编译与（可选）CUDA Graph。

典型入口：`test_real_weights.py` 里 `llm_kwargs["enforce_eager"] = args.eager`。

### 2.2 `compilation_config`（脚本里常见写法）

- **`cudagraph_mode: "none"`**：仍可能走 Inductor，但不做 CUDA Graph 捕获。
- **默认 `full`**：在支持的情况下同时启用编译与 CUDA Graph。

具体键名以当前 vLLM 版本为准；如需对比不同模式，可在 `test_real_weights.py` 启动参数或 `compilation_config` 上做局部覆盖。

---

## 3. 模型级：`@support_torch_compile` 与动态维度

`DCFormerModel` 使用 vLLM 提供的装饰器：

```353:360:dcformer_vllm/model.py
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    },
)
class DCFormerModel(nn.Module):
```

含义：把 `input_ids`、`positions` 等在第 0 维上视为**动态**（batch / token 数变化），便于编译后的图在 prefill / decode 不同 shape 下复用。

---

## 4. 图分割：`splitting_ops` 与 Inductor 分区

在 `DCFormerModel.__init__` 中向 vLLM 的 `compilation_config` 注册：

1. **`static_forward_context`**：把本模型实例挂在固定名字下（如 `mudd_model`），供自定义算子通过 `ForwardContext` 取回真实模块。
2. **`splitting_ops`**：追加下列算子名，使它们成为 **图分割边界**（与 `cudagraph_unsafe` 等标签配合）：
   - `vllm::mudd_prepare`
   - `vllm::mudd_mix`
   - `vllm::mudd_state_update`
   - `vllm::kv_shift`
   - `vllm::dc_attn_core`
3. **`use_inductor_graph_partition`**：在 Torch ≥ 2.9.0.dev 且当前未开启时，**显式设为 `True`**，让 Inductor 看到更大范围的融合图，只在上述 opaque op 处切开（注释中说明：比纯 FX 级分割更有利于跨层融合）。

---

## 5. 自定义算子：opaque 边界与 `no_compile_layers`

### 5.1 设计模式

- 使用 **`direct_register_custom_op`**（vLLM 工具）注册 `torch.ops.vllm.*`。
- 算子实现里通过 **`get_forward_context().no_compile_layers[layer_name]`** 取回 `DCLocalAttention`、`KVShiftVLLM` 或 `DCFormerModel`，执行**无法用稳定 FX 表达**的逻辑（动态 batch、cache、Triton 调用等）。
- 对外暴露的 `fake_impl` 供 Dynamo/Inductor 做 shape 推断。

### 5.2 DC Attention：`dc_attn_core`

- **`mutates_args=["attn_out"]`**：`attn_out` 在算子外 `torch.empty` 分配，地址稳定，利于 **CUDA Graph** 与下游 **`wo` 融合**。
- **`tags=(torch._C.Tag.cudagraph_unsafe,)`**：告知分区器此处不安全做 naive CUDAGraph 内联；与 `use_inductor_graph_partition` 组合时由 Inductor 在 codegen 阶段处理边界。
- **Eager 路径**：`DCLocalAttention` 在 `CompilationMode.NONE` 时设 **`use_direct_call=True`**，直接调用 `dc_attn_core_impl`，跳过 dispatcher，减少每层约 10–30µs；**编译模式**下走 `torch.ops.vllm.dc_attn_core(...)`，让图上有明确边界。

Decode 走 **Triton 三 kernel**；prefill/混合 batch 走 **`_prefill_loop_core` 纯 PyTorch 循环**（注释写明：性能不关键、逻辑与 Triton 路径对齐）。

### 5.3 MUDD：`mudd_prepare` / `mudd_mix` / `mudd_state_update`

- 逻辑在 CPU/GPU 边界、**ME 查表**、**LayerCache**、**Triton MUDD mix** 等，整体对编译器 **opaque**。
- `mudd_state_update` 对 `hiddens_buf` **`mutates_args`**，并 **return `hiddens_buf`**，避免 Inductor 把 buffer 当临时空间复用（见 `model.py` 内注释）。

### 5.4 KV Shift：`kv_shift`

- 同样通过 `no_compile_layers` 取层实例；decode 且满足条件时走 **Triton**；否则走 Python 路径。

---

## 6. ME（Deep Embedding）与 CUDA Graph

ME 权重在 CPU（pinned），GPU 上使用 **固定地址的 `register_buffer`**（`_me_buf_*`），以便图捕获时只记录对固定缓冲区的读。

- **`mudd_prepare`** 内：若 **`torch.cuda.is_current_stream_capturing()`**，则 **跳过** `update_me_embeddings`（避免捕获阶段执行非法 CPU 逻辑）。
- **`DCFormerForCausalLM.__init__`**：若存在 ME buffer，会安装 **`_install_me_cudagraph_hook`**，**monkey-patch** `vllm.compilation.cuda_graph.CUDAGraphWrapper.__call__`，在每次 **graph replay 前** 根据当前 `input_ids` 调用 `update_me_buffers`，保证重放时读到正确 embedding。

---

## 7. Triton（与 PyTorch 编译独立）

以下模块使用 **Triton JIT**（`@triton.jit`），由 Triton 编译器生成 CUDA，缓存目录一般为 `~/.triton/cache`：

| 文件 | 用途 |
|------|------|
| `triton_dc_attention.py` | DC 层 decode：logits / mix+softmax / v-output（含 cache 写读；已加 `tl.debug_barrier()` 保证写后读顺序） |
| `triton_mudd.py` | MUDD pathway mixing |
| `triton_kvshift.py` | KV Shift decode |

这与 vLLM 是否 `enforce_eager` **无直接关系**：只要 forward 走到对应路径就会触发 Triton（可能首次运行较慢）。

---

## 8. Global 层注意力（FlashAttention）

DC 层以外的 **global 层** 使用 vLLM 内置 **`Attention`**（FlashAttention 2 等），由 vLLM 根据环境选择 backend，**不属于本仓库自定义 Triton DC kernel**。

---

## 9. 仓库内脚本如何选模式（速查）

| 脚本 / 入口 | 行为摘要 |
|-------------|----------|
| `test_real_weights.py` | `--eager` → `enforce_eager=True`；否则默认编译 + CUDAGraph（依 vLLM 默认） |
| `test_triton_dc_kernels.py` / `test_triton_kvshift.py` / `test_triton_mudd.py` | 直接调用 Triton kernel，对照 PyTorch 参考实现，做正确性单测 |

---

## 10. 依赖版本提示

- **`use_inductor_graph_partition`** 的自动开启逻辑要求 **Torch ≥ 2.9.0.dev**（见 `model.py` 内 `is_torch_equal_or_newer`）。
- 实际行为以你环境中的 **vLLM + PyTorch + CUDA** 组合为准；升级任一组件后建议重新跑一轮功能与性能测试。

---

## 11. 相关源码入口（便于跳转）

| 主题 | 主要文件 |
|------|----------|
| 装饰器、splitting、static context、ME hook | `dcformer_vllm/model.py` |
| DC 自定义算子、Triton decode、direct vs `torch.ops` | `dcformer_vllm/dc_attention.py` |
| DC Triton kernel 实现 | `dcformer_vllm/triton_dc_attention.py` |
| KV Shift 自定义算子 | `dcformer_vllm/kv_shift.py` |
| 确定性修复说明 | `DEBUG_DETERMINISM_REPORT.md` |

如需把“仅 Triton / 仅 Inductor / 全关”做成矩阵测试，可在 `test_real_weights.py` 的启动配置基础上扩展脚本参数即可。

---

## 12. 与上游 vLLM 的对照

上游 **`CompilationMode` / `CUDAGraphMode`（含 decode full graph）**、默认优化档、以及与 DCFormer 的差异与调参建议，见 **[VLLM_NATIVE_COMPILATION.md](VLLM_NATIVE_COMPILATION.md)**。
