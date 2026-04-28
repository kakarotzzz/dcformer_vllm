# dcformer_vllm

DCFormer integration for vLLM, including model implementation and a simple runnable inference example.

## Repository Layout

- `dcformer_vllm/`: DCFormer model/config and custom kernels.
- `real_model/`: real model checkpoint directory (local).
- `dummy_model/`, `dummy_model_8b/`: dummy checkpoints for quick validation.
- `create_real_model.py`: helper script for preparing real model files.
- `example.py`: minimal end-to-end inference and speed test script.

## Environment & Dependencies

Runtime dependencies (required):

- `torch`
- `vllm`
- `transformers`
- `triton`

This repository is currently aligned with the `vllm` conda environment:

- Python: `3.11.0`
- `torch==2.10.0+cu128`
- `vllm==0.18.2rc1.dev27+g36d7f1989`
- `transformers==4.57.1`
- `triton==3.6.0`

Install from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Notes:

- This repository uses vLLM compilation APIs such as `support_torch_compile` and `compilation_config`.
- `torch==2.10.0+cu128` requires a compatible NVIDIA driver/CUDA runtime.
- If you use another CUDA stack, update `requirements.txt` with matching torch/vLLM builds.

## Quick Start

1. Install dependencies in your Python environment.
2. Run an example inference:

```bash
python example.py \
  --model ./real_model \
  --tokenizer <your_tokenizer_path_or_hf_name>
```

Use `--dummy` to test with dummy weights:

```bash
python example.py \
  --dummy \
  --tokenizer <your_tokenizer_path_or_hf_name>
```

## Example Options

- `--eager`: disable compile/CUDA graph path.
- `--no-dc`, `--no-mudd`, `--no-kvshift`, `--no-me`: turn off specific features.
- `--max-tokens`, `--max-model-len`, `--gpu-mem`: generation/runtime settings.
