"""MUDD (Multiway Dynamic Dense) and ME (Deep Embedding for MUDD) for DCFormer vLLM.

Cross-layer dense connections: dynamic weighting of previous hidden states.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
def _config_dim(config: object) -> int:
    d = getattr(config, "hidden_size", None)
    if d is not None:
        return int(d)
    return int(getattr(config, "dim"))


def _config_norm_eps(config: object) -> float:
    return float(getattr(config, "rms_norm_eps", getattr(config, "norm_eps", 1e-6)))


class RMSnormVLLM(nn.Module):
    """RMS normalization (checkpoint-compatible: optional learned scale, 1+scale convention).

    When ``norm_in_float32=True`` the variance / normalization is computed in
    float32 and then cast back to the input dtype, matching the original
    ``RMSNorm`` (uppercase) class used for postnorm / layer norms.
    """

    def __init__(
        self,
        hid_dim: int = 128,
        epsilon: float = 1e-6,
        dim: int = -1,
        use_scale: bool = True,
        direct_scale: bool = False,
        norm_in_float32: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.hid_dim = hid_dim
        self.epsilon = epsilon
        self.use_scale = use_scale
        self.direct_scale = direct_scale
        self.norm_in_float32 = norm_in_float32
        if self.use_scale:
            self.weight = nn.Parameter(data=torch.ones(self.hid_dim))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.norm_in_float32:
            orig_dtype = inputs.dtype
            x_f = inputs.float()
            var = x_f.pow(2).mean(dim=self.dim, keepdim=True)
            normed_inputs = (x_f * torch.rsqrt(var + self.epsilon)).to(orig_dtype)
        else:
            var = inputs.pow(2).mean(dim=self.dim, keepdim=True)
            normed_inputs = inputs * torch.rsqrt(var + self.epsilon)
        if self.use_scale:
            w = self.weight.to(inputs.dtype)
            scale = w if self.direct_scale else 1 + w
            normed_inputs = normed_inputs * scale
        return normed_inputs


class MultiwayDynamicDenseBlock(nn.Module):
    """Predicts C-way weights over L previous hidden states; combine via :meth:`layer_mix`."""

    def __init__(
        self,
        config: object,
        l: int,
        last_layer: bool = False,
        mtp_layer: bool = False,
    ):
        super().__init__()
        dim = _config_dim(config)
        norm_eps = _config_norm_eps(config)
        mudd_prenorm = bool(getattr(config, "mudd_prenorm", False))
        self.norm = RMSnormVLLM(
            hid_dim=dim,
            epsilon=norm_eps,
            use_scale=mudd_prenorm,
        )
        if mtp_layer:
            self.C = 1
        else:
            if last_layer:
                mtp_num_layers = int(getattr(config, "mtp_num_layers", 0))
                self.C = 1 + mtp_num_layers
            else:
                dynamic_dense_type = str(getattr(config, "dynamic_dense_type", "qkvr"))
                self.C = len(dynamic_dense_type)
        self.l = l
        out_dim = self.l * self.C
        hid_dim = out_dim
        if last_layer and bool(getattr(config, "expand_last", False)):
            hid_dim *= 4
        if bool(getattr(config, "round64", True)):
            hid_dim = (hid_dim // 64 + 1) * 64
        self.w1 = nn.Linear(dim, hid_dim, bias=False)
        self.act = nn.GELU()
        self.w2 = nn.Linear(hid_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: ``[num_tokens, D]`` hidden states.
        Returns:
            dw: ``[C, num_tokens, L]`` mixing weights.
        """
        x = self.norm(x)
        dw = self.w2(self.act(self.w1(x)))
        dw = dw.view(-1, self.C, self.l).permute(1, 0, 2).contiguous()
        return dw

    def layer_mix(
        self,
        hids: Tuple[torch.Tensor, ...],
        dw: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """Combine previous hidden states with MUDD weights.

        Args:
            hids: Tuple of ``L`` tensors, each ``[num_tokens, D]``.
            dw: ``[C, num_tokens, L]`` from :meth:`forward`.
        Returns:
            Tuple of ``C`` tensors, each ``[num_tokens, D]``.
        """
        if len(hids) != self.l:
            raise ValueError(f"Expected {self.l} hidden states, got {len(hids)}")
        outputs: list[torch.Tensor] = []
        for cidx in range(self.C):
            acc = dw[cidx, :, 0, None] * hids[0]
            for j in range(1, self.l):
                acc = acc + dw[cidx, :, j, None] * hids[j]
            outputs.append(acc)
        return tuple(outputs)


class LayerCache(nn.Module):
    """Decode-time cache of per-layer hidden states for MUDD (plain tensor for CUDA graphs).

    Shape: ``[num_mudd_layers + 1, max_num_seqs, 1, D]``.
    """

    def __init__(
        self,
        max_num_seqs: int,
        num_hidden_layers: int,
        model_dim: int,
        *,
        dilation: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.dilation = dilation
        self.num_hidden_layers = num_hidden_layers
        self.max_num_seqs = max_num_seqs
        self.model_dim = model_dim
        mudd_layers = num_hidden_layers // 2 + 2 if dilation else num_hidden_layers
        self.mudd_layers = mudd_layers
        cache_shape = (mudd_layers + 1, max_num_seqs, 1, model_dim)
        self.register_buffer('decoder_layer_cache', torch.zeros(
            cache_shape, dtype=dtype, device=device), persistent=False)

    def read(self, lidx: int, batch_indexes: torch.Tensor) -> torch.Tensor:
        """Return cached hidden states for layers ``0 .. lidx`` for the given sequences."""
        return self.decoder_layer_cache[: lidx + 1, batch_indexes]

    def update(
        self,
        x: torch.Tensor,
        lidx: int,
        batch_indexes: torch.Tensor,
        layer_idx: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Write current hidden state at ``lidx`` for decode (one token per sequence).

        Args:
            x: ``[num_tokens, D]`` or ``[num_tokens, 1, D]``; decode uses ``num_tokens``
               matching ``batch_indexes`` and sequence length 1.
            lidx: Cache row index (MUDD layer index).
            batch_indexes: Indices into the ``max_num_seqs`` dimension.
            layer_idx: Unused; kept for API compatibility with the original.

        Returns:
            ``[lidx + 1, num_seqs, 1, D]`` slice after write on decode; ``None`` if not
            decode (``T != 1``), matching the original behavior.
        """
        if x.dim() == 2:
            x_btd = x.unsqueeze(1)
        else:
            x_btd = x
        if x_btd.dim() != 3 or x_btd.shape[1] != 1:
            return None
        self.decoder_layer_cache[lidx, batch_indexes] = x_btd
        return self.read(lidx, batch_indexes)


class DeepEmbeddingForMudd(nn.Module):
    """Narrow vocabulary embedding for MUDD deep-embedding pathways (ME).

    vLLM uses flat token ids ``[num_tokens]``; forward returns ``[num_tokens, D]``.
    """

    def __init__(self, config: object, de_idx: int):
        super().__init__()
        self.de_idx = de_idx
        self.embed_dim = _config_dim(config)
        mudd_vocab_size = int(
            getattr(config, "mudd_vocab_size", getattr(config, "vocab_size", 100352))
        )
        self.narrow_embedding = nn.Embedding(mudd_vocab_size, self.embed_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.narrow_embedding(input_ids)
