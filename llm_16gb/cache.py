"""Hybrid cache for GatedDeltaNet recurrent states + full attention KV cache."""

import mlx.core as mx

from .config import ModelConfig


class HybridCache:
    """Manages both recurrent states (linear attention) and KV cache (full attention)."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self._position = 0

        # GatedDeltaNet recurrent states: (B, num_v_heads, k_head_dim, v_head_dim)
        # Stored in float32 for numerical stability
        self.recurrent_states: list[mx.array | None] = []
        # Conv states: (B, conv_dim, kernel_size - 1)
        self.conv_states: list[mx.array | None] = []

        # Full attention KV cache: list of (K, V) tuples
        self.kv_cache: list[tuple[mx.array, mx.array] | None] = []

        linear_idx = 0
        full_idx = 0
        for layer_type in config.layer_types:
            if layer_type == "linear_attention":
                self.recurrent_states.append(None)
                conv_dim = 2 * config.key_dim + config.value_dim
                self.conv_states.append(
                    mx.zeros((1, conv_dim, config.linear_conv_kernel_dim - 1))
                )
                self.kv_cache.append(None)
                linear_idx += 1
            else:
                self.recurrent_states.append(None)
                self.conv_states.append(None)
                self.kv_cache.append(None)
                full_idx += 1

    @property
    def position(self) -> int:
        return self._position

    def advance(self, n_tokens: int = 1):
        self._position += n_tokens

    def update_recurrent(self, layer_idx: int, state: mx.array):
        self.recurrent_states[layer_idx] = state

    def get_recurrent(self, layer_idx: int) -> mx.array | None:
        return self.recurrent_states[layer_idx]

    def update_conv(self, layer_idx: int, state: mx.array):
        self.conv_states[layer_idx] = state

    def get_conv(self, layer_idx: int) -> mx.array | None:
        return self.conv_states[layer_idx]

    def update_kv(self, layer_idx: int, k: mx.array, v: mx.array):
        """Append new K, V to the cache for a full attention layer."""
        existing = self.kv_cache[layer_idx]
        if existing is None:
            self.kv_cache[layer_idx] = (k, v)
        else:
            old_k, old_v = existing
            self.kv_cache[layer_idx] = (
                mx.concatenate([old_k, k], axis=2),
                mx.concatenate([old_v, v], axis=2),
            )

    def get_kv(self, layer_idx: int) -> tuple[mx.array, mx.array] | None:
        return self.kv_cache[layer_idx]

    def reset(self):
        """Clear all cached state for a new generation."""
        self._position = 0
        for i in range(len(self.recurrent_states)):
            self.recurrent_states[i] = None
            if self.conv_states[i] is not None:
                conv_dim = 2 * self.config.key_dim + self.config.value_dim
                self.conv_states[i] = mx.zeros(
                    (1, conv_dim, self.config.linear_conv_kernel_dim - 1)
                )
            self.kv_cache[i] = None
