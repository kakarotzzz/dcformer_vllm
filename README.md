# dcformer_vllm

DCFormer integration for vLLM, including model implementation and a simple runnable inference example.

## Repository Layout

- `dcformer_vllm/`: DCFormer model/config and custom kernels.
- `real_model/`: real model checkpoint directory (local).
- `dummy_model/`, `dummy_model_8b/`: dummy checkpoints for quick validation.
- `create_real_model.py`: helper script for preparing real model files.
- `example.py`: minimal end-to-end inference and speed test script.

## Quick Start

1. Install dependencies in your Python environment (at minimum: `torch`, `transformers`, `vllm`, `triton`).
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
