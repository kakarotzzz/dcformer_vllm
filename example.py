"""Example DCFormer inference script for vLLM."""

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from transformers import AutoConfig
from vllm import LLM, ModelRegistry, SamplingParams

from dcformer_vllm.config import DCFormerConfig

ModelRegistry.register_model(
    "DCFormerForCausalLM",
    "dcformer_vllm.model:DCFormerForCausalLM",
)
AutoConfig.register("dcformer", DCFormerConfig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DCFormer on vLLM with optional feature toggles."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model directory. Defaults to ./real_model (or ./dummy_model with --dummy).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="Tokenizer path or Hugging Face tokenizer name.",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Use random weights via load_format=dummy.",
    )
    parser.add_argument(
        "--eager",
        action="store_true",
        help="Force eager mode (disable compile/CUDA graph).",
    )
    parser.add_argument("--no-dc", action="store_true", help="Disable DC attention.")
    parser.add_argument("--no-mudd", action="store_true", help="Disable MUDD.")
    parser.add_argument("--no-kvshift", action="store_true", help="Disable KV Shift.")
    parser.add_argument("--no-me", action="store_true", help="Disable ME.")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--gpu-mem", type=float, default=0.8)
    return parser.parse_args()


def build_hf_overrides(args: argparse.Namespace) -> dict:
    hf_overrides = {}
    if args.no_dc:
        hf_overrides["use_dcmha"] = False
    if args.no_mudd:
        hf_overrides["dense_conn"] = False
    if args.no_kvshift:
        hf_overrides["use_kv_shift"] = False
    if args.no_me:
        hf_overrides["de_mudd_enable"] = False
    return hf_overrides


def main() -> None:
    args = parse_args()
    if args.model is None:
        args.model = str(REPO_ROOT / ("dummy_model" if args.dummy else "real_model"))

    hf_overrides = build_hf_overrides(args)
    mode = "eager" if args.eager else "compile (CUDA graph)"
    weights = "dummy" if args.dummy else "real"

    llm_kwargs = dict(
        model=args.model,
        tokenizer=args.tokenizer,
        trust_remote_code=True,
        dtype="float16",
        enforce_eager=args.eager,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
    )
    if args.dummy:
        llm_kwargs["load_format"] = "dummy"
    if hf_overrides:
        llm_kwargs["hf_overrides"] = hf_overrides

    t0 = time.time()
    llm = LLM(**llm_kwargs)
    print(f"Built LLM in {time.time() - t0:.1f}s ({mode}, {weights})")

    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    prompts = ["<|endoftext|>Hello, my name is"]

    llm.generate(prompts, sampling_params)
    llm.generate(prompts, sampling_params)

    rounds = 5
    latencies = []
    outputs = None
    for _ in range(rounds):
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        latencies.append(time.time() - t0)

    assert outputs is not None
    generated = outputs[0].outputs[0].text
    out_tokens = len(outputs[0].outputs[0].token_ids)
    avg_latency = sum(latencies) / len(latencies)
    best_latency = min(latencies)
    decode_tps = out_tokens / avg_latency if avg_latency > 0 else 0.0

    print("\n--- Generation ---")
    print(generated)
    print(f"Avg latency:  {avg_latency * 1000:.1f} ms")
    print(f"Best latency: {best_latency * 1000:.1f} ms")
    print(f"Decode tok/s: {decode_tps:.1f}")


if __name__ == "__main__":
    main()
