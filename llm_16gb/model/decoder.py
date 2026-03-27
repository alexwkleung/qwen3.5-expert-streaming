"""Decoder layer: attention (linear or full) + MoE FFN."""

import mlx.core as mx
import mlx.nn as nn

from ..cache import HybridCache
from ..config import ModelConfig
from ..expert_store import ExpertStore
from .attention import FullAttention
from .gated_deltanet import GatedDeltaNet
from .layers import RMSNorm
from .moe import MoELayer


class DecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        expert_store: ExpertStore,
        rope_freqs: mx.array,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]

        # Pre-attention norm
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Attention
        if self.layer_type == "linear_attention":
            self.attn = GatedDeltaNet(config, layer_idx)
        else:
            self.attn = FullAttention(config, layer_idx, rope_freqs)

        # Post-attention norm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # MoE FFN
        self.mlp = MoELayer(config, layer_idx, expert_store)

    def __call__(self, x: mx.array, cache: HybridCache) -> mx.array:
        # Attention with residual
        residual = x
        x = self.input_layernorm(x)
        x = self.attn(x, cache)
        x = residual + x

        # MoE FFN with residual
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = residual + x

        return x
