"""Test DCFormer with real or dummy weights on vLLM."""

import sys
sys.path.insert(0, "/nas2/zhencheng/project/dcformer_vllm")

from vllm import ModelRegistry
from dcformer_vllm.config import DCFormerConfig
from dcformer_vllm.model import DCFormerForCausalLM

ModelRegistry.register_model(
    "DCFormerForCausalLM",
    "dcformer_vllm.model:DCFormerForCausalLM",
)

from transformers import AutoConfig
AutoConfig.register("dcformer", DCFormerConfig)


def main():
    import argparse
    import time
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(
        description="DCFormer vLLM test with feature toggles")

    # Mode
    parser.add_argument("--eager", action="store_true",
                        help="Force eager mode (no compile / CUDA graph)")
    parser.add_argument("--dummy", action="store_true",
                        help="Use random weights (load_format=dummy)")

    # Model path
    parser.add_argument("--model", type=str, default=None,
                        help="Model directory (default: real_model or dummy_model)")

    # Feature toggles — turn OFF specific components
    parser.add_argument("--no-dc", action="store_true",
                        help="Disable DC attention, use standard FlashAttn "
                             "(use_dcmha=False)")
    parser.add_argument("--no-mudd", action="store_true",
                        help="Disable MUDD (dense_conn=False)")
    parser.add_argument("--no-kvshift", action="store_true",
                        help="Disable KV Shift (use_kv_shift=False)")
    parser.add_argument("--no-me", action="store_true",
                        help="Disable ME / Deep Embedding (de_mudd_enable=False)")

    # Generation
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--gpu-mem", type=float, default=0.8)

    args = parser.parse_args()

    if args.model is None:
        args.model = ("/nas2/zhencheng/project/dcformer_vllm/dummy_model"
                      if args.dummy else
                      "/nas2/zhencheng/project/dcformer_vllm/real_model")

    TOKENIZER = "/nas2/zhencheng/tokenizer/OLMo-2-0425-1B"

    # Build hf_overrides from feature toggles
    hf_overrides = {}
    if args.no_dc:
        hf_overrides["use_dcmha"] = False
    if args.no_mudd:
        hf_overrides["dense_conn"] = False
    if args.no_kvshift:
        hf_overrides["use_kv_shift"] = False
    if args.no_me:
        hf_overrides["de_mudd_enable"] = False

    # Display config
    mode = "eager" if args.eager else "compile (CUDA graph)"
    weights = "dummy" if args.dummy else "real"
    toggles = []
    if args.no_dc:
        toggles.append("DC=OFF")
    if args.no_mudd:
        toggles.append("MUDD=OFF")
    if args.no_kvshift:
        toggles.append("KVShift=OFF")
    if args.no_me:
        toggles.append("ME=OFF")
    toggle_str = ", ".join(toggles) if toggles else "all ON"

    print("=" * 60)
    print(f"DCFormer test — {mode}, {weights} weights")
    print(f"Features: {toggle_str}")
    print(f"Model: {args.model}")
    print("=" * 60)

    llm_kwargs = dict(
        model=args.model,
        tokenizer=TOKENIZER,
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
    build_time = time.time() - t0
    print(f"LLM build time: {build_time:.1f}s")

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    prompts = ["<|endoftext|>Hello, my name is"]

    # Warmup
    print("\nWarmup...")
    llm.generate(prompts, sampling_params)
    llm.generate(prompts, sampling_params)

    # Benchmark
    N_ROUNDS = 5
    print(f"Benchmarking ({N_ROUNDS} rounds, max_tokens={args.max_tokens})...")
    latencies = []
    for _ in range(N_ROUNDS):
        t0 = time.time()
        outputs = llm.generate(prompts, sampling_params)
        latencies.append(time.time() - t0)

    generated = outputs[0].outputs[0].text
    n_out = len(outputs[0].outputs[0].token_ids)

    avg_lat = sum(latencies) / len(latencies)
    best_lat = min(latencies)
    decode_tps = n_out / avg_lat

    print(f"\n--- Result ({n_out} tokens) ---")
    print(generated)
    print(f"Avg latency:  {avg_lat*1000:.1f} ms")
    print(f"Best latency: {best_lat*1000:.1f} ms")
    print(f"Decode tok/s: {decode_tps:.1f}")

    print(f"\n{'='*60}")
    print(f"  {mode} | {weights} | {toggle_str} | "
          f"{decode_tps:.1f} tok/s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
