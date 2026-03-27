"""Top-level Qwen3.5-35B-A3B model assembly."""

import mlx.core as mx
import mlx.nn as nn

from ..cache import HybridCache
from ..config import ModelConfig
from ..expert_store import ExpertStore
from .decoder import DecoderLayer
from .layers import RMSNorm, build_rope_freqs


class Qwen35MoE(nn.Module):
    def __init__(self, config: ModelConfig, expert_store: ExpertStore):
        super().__init__()
        self.config = config

        # Use QuantizedEmbedding since weights are stored as Q8
        self.embed_tokens = nn.QuantizedEmbedding(
            config.vocab_size, config.hidden_size, group_size=64, bits=8
        )

        # RoPE frequencies (precomputed for max context we'll use)
        max_rope_pos = min(config.max_position_embeddings, 8192)  # limit for 16GB
        self.rope_freqs = build_rope_freqs(
            config.rotary_dim, max_rope_pos, config.rope_theta
        )

        # 40 decoder layers
        self.layers = [
            DecoderLayer(config, i, expert_store, self.rope_freqs)
            for i in range(config.num_hidden_layers)
        ]

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(self, token_ids: mx.array, cache: HybridCache) -> mx.array:
        """Forward pass.

        token_ids: (B, T) int32
        Returns: logits (B, T, vocab_size)
        """
        h = self.embed_tokens(token_ids)  # (B, T, hidden_size)

        for layer in self.layers:
            h = layer(h, cache)

        h = self.norm(h)
        return self.lm_head(h)
