"""DCFormer configuration (DCFormer + MUDD, KV shift, and DeepEmbedding-for-MUDD options)."""

from transformers.configuration_utils import PretrainedConfig


def get_group_index(n, groups, i, include_first_L=True):
    """
    For LGLL window only:
    n: total layers; groups: dilation; i: current layer index;
    include_first_L: whether to include first L layer
    """
    cll = (n - 1) // 4
    if not include_first_L and i == 0:
        return -1
    if i >= 3 and i % 4 == 3 and (i - 3) // 4 < cll:
        return -1
    if i >= 4 and i % 4 == 0 and i // 4 - 1 < cll:
        return -1
    d3 = min(cll, (i - 4) // 4 + 1) if i > 3 else 0
    d4 = min(cll, (i - 5) // 4 + 1) if i > 4 else 0
    deleted = d3 + d4
    if not include_first_L:
        deleted += 1
    rem_idx = i - deleted
    total = n - 2 * cll - (0 if include_first_L else 1)
    base, r = divmod(total, groups)
    thresh = r * (base + 1)
    return rem_idx // (base + 1) if rem_idx < thresh else r + (rem_idx - thresh) // max(1, base)


class DCFormerConfig(PretrainedConfig):
    model_type = "dcformer"

    def __init__(
        self,
        vocab_size: int = 100352,
        hidden_size: int = 2048,
        intermediate_size: int = 2560,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 4,
        head_dim: int = 64,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        rope_type: str = "maxtext",
        rope_half: bool = True,
        use_qk_norm: bool = True,
        tie_word_embeddings: bool = False,
        # DC-specific
        use_dcmha: bool = True,
        window_size: int = 256,
        window_type: str = "LGLL",
        # Global layer overrides (every 4th layer starting from idx 1)
        global_head_dim: int = 128,
        # DC projection config (must match checkpoint)
        use_sw: bool = False,
        query_wise: bool = True,
        key_wise: bool = False,
        qk_separate: bool = True,
        dc_share_prepost_dw_hidden: bool = True,
        use_dd_bias: bool = False,
        use_qkw_bias: bool = True,
        # MUDD (V4p5XL)
        dense_conn: bool = True,
        dynamic_dense_type: str = "qkvr",
        mudd_prenorm: bool = False,
        mudd_postnorm: bool = True,
        dilation_mudd: bool = True,
        expand_last: bool = False,
        round64: bool = True,
        # KV shift
        use_kv_shift: bool = True,
        kv_shift_mlp: bool = False,
        # DeepEmbedding for MUDD (ME)
        de_mudd_enable: bool = True,
        mudd_num_extra_emb: int = 20,
        mudd_vocab_size: int = 100352,
        mudd_emb_dilation: int = 4,
        # MTP (only used to size last-layer dynamic_dense C; inference skipped)
        mtp_num_layers: int = 1,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.rope_type = rope_type
        self.rope_half = rope_half
        self.use_qk_norm = use_qk_norm
        self.use_dcmha = use_dcmha
        self.window_size = window_size
        self.window_type = window_type
        self.global_head_dim = global_head_dim
        self.use_sw = use_sw
        self.query_wise = query_wise
        self.key_wise = key_wise
        self.qk_separate = qk_separate
        self.dc_share_prepost_dw_hidden = dc_share_prepost_dw_hidden
        self.use_dd_bias = use_dd_bias
        self.use_qkw_bias = use_qkw_bias

        self.dense_conn = dense_conn
        self.dynamic_dense_type = dynamic_dense_type
        self.mudd_prenorm = mudd_prenorm
        self.mudd_postnorm = mudd_postnorm
        self.dilation_mudd = dilation_mudd
        self.expand_last = expand_last
        self.round64 = round64
        self.use_kv_shift = use_kv_shift
        self.kv_shift_mlp = kv_shift_mlp
        self.de_mudd_enable = de_mudd_enable
        self.mudd_num_extra_emb = mudd_num_extra_emb
        self.mudd_vocab_size = mudd_vocab_size
        self.mudd_emb_dilation = mudd_emb_dilation
        self.mtp_num_layers = mtp_num_layers

        # Derived: window pattern LGLL -> [256, None, 256, 256]
        self._window_pattern = {
            "LGLL": [window_size, None, window_size, window_size],
            "LG": [window_size, None],
        }

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        if self.mudd_num_extra_emb:
            self.embed_per_group = self.mudd_num_extra_emb // self.mudd_emb_dilation
        else:
            self.embed_per_group = 0

        self.group_indexes = [
            get_group_index(
                self.num_hidden_layers,
                self.mudd_emb_dilation,
                idx,
                include_first_L=False,
            )
            for idx in range(self.num_hidden_layers)
        ]
        self.use_mudds = [
            True if group_idx != -1 else False for group_idx in self.group_indexes
        ] + [True]

    def get_layer_window_size(self, layer_idx: int) -> int | None:
        """Return the window size for a given layer. None = global attention."""
        pattern = self._window_pattern.get(self.window_type, [self.window_size, None])
        return pattern[layer_idx % len(pattern)]

    def is_global_layer(self, layer_idx: int) -> bool:
        return self.get_layer_window_size(layer_idx) is None

    def get_layer_head_config(self, layer_idx: int):
        """Return (num_q_heads, num_kv_heads, head_dim) for a given layer.

        Local layers: all heads are both Q and KV (no GQA), head_dim=64
        Global layers: GQA with fewer KV heads, head_dim=128
        """
        if self.is_global_layer(layer_idx):
            scale = self.global_head_dim // self.head_dim
            return (
                self.num_attention_heads // scale,
                self.num_key_value_heads // scale,
                self.global_head_dim,
            )
        # Local (DC) layers: num_kv_heads = num_q_heads (no GQA)
        return (self.num_attention_heads, self.num_attention_heads, self.head_dim)
