"""Create a HuggingFace model directory pointing to real DCFormer weights."""

import json
import os

MODEL_DIR = "/nas2/zhencheng/project/dcformer_vllm/real_model"
os.makedirs(MODEL_DIR, exist_ok=True)

config = {
    "model_type": "dcformer",
    "architectures": ["DCFormerForCausalLM"],
    "vocab_size": 100352,
    "hidden_size": 2048,
    "intermediate_size": 2560,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "hidden_act": "silu",
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "rope_type": "maxtext",
    "rope_half": True,
    "use_qk_norm": True,
    "tie_word_embeddings": False,
    "use_dcmha": True,
    "window_size": 256,
    "window_type": "LGLL",
    "global_head_dim": 128,
    "use_sw": False,
    "query_wise": True,
    "key_wise": False,
    "qk_separate": True,
    "dc_share_prepost_dw_hidden": True,
    "use_dd_bias": False,
    "use_qkw_bias": True,
    # MUDD
    "dense_conn": True,
    "dynamic_dense_type": "qkvr",
    "mudd_prenorm": False,
    "mudd_postnorm": True,
    "dilation_mudd": True,
    "expand_last": False,
    "round64": True,
    # KV shift
    "use_kv_shift": True,
    "kv_shift_mlp": False,
    # ME (DeepEmbedding for MUDD)
    "de_mudd_enable": True,
    "mudd_num_extra_emb": 20,
    "mudd_vocab_size": 100352,
    "mudd_emb_dilation": 4,
    # MTP (only for last-layer dynamic_dense C sizing; MTP inference skipped)
    "mtp_num_layers": 1,
    "torch_dtype": "bfloat16",
}

with open(os.path.join(MODEL_DIR, "config.json"), "w") as f:
    json.dump(config, f, indent=2)

# Symlink the real weights
weight_src = "/nas2/zhencheng/model/v4.5_new/pytorch_model.bin"
weight_dst = os.path.join(MODEL_DIR, "pytorch_model.bin")
if os.path.exists(weight_dst):
    os.remove(weight_dst)
os.symlink(weight_src, weight_dst)

print(f"Config written to {MODEL_DIR}/config.json")
print(f"Weight symlink: {weight_dst} -> {weight_src}")
