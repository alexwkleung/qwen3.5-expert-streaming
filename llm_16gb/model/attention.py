"""Full softmax attention with output gate and partial RoPE for Qwen3.5."""

import mlx.core as mx
import mlx.nn as nn

from ..cache import HybridCache
from ..config import ModelConfig
from .layers import RMSNorm, apply_partial_rotary_emb


class FullAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int, rope_freqs: mx.array):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.rope_freqs = rope_freqs

        self.num_heads = config.num_attention_heads      # 16
        self.num_kv_heads = config.num_key_value_heads   # 2
        self.head_dim = config.head_dim                   # 256
        self.heads_per_group = self.num_heads // self.num_kv_heads  # 8
        self.rotary_dim = config.rotary_dim               # 64

        # q_proj outputs 2x (Q + gate)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.scale = self.head_dim ** -0.5

    def __call__(self, x: mx.array, cache: HybridCache) -> mx.array:
        """Forward pass.

        x: (B, T, hidden_size), typically T=1 for generation
        """
        B, T, _ = x.shape
        position = cache.position

        # Project Q (with gate) and K, V
        # HF layout: interleaved per head — reshape to (B, T, num_heads, 2*head_dim)
        # then split each head's 2*head_dim into Q (first half) and gate (second half)
        q_and_gate = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim * 2)
        q = q_and_gate[..., :self.head_dim]     # (B, T, num_heads, head_dim)
        gate = q_and_gate[..., self.head_dim:]   # (B, T, num_heads, head_dim)

        k = self.k_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim)

        # Apply per-head QK norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Transpose to (B, H, T, D) for attention
        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))
        gate = mx.transpose(gate, (0, 2, 1, 3))

        # Partial RoPE (first 64 of 256 dims)
        q, k = apply_partial_rotary_emb(q, k, self.rope_freqs, position, self.rotary_dim)

        # Update KV cache
        cache.update_kv(self.layer_idx, k, v)
        cached = cache.get_kv(self.layer_idx)
        k_full, v_full = cached

        # Expand KV heads for GQA: 2 -> 16
        k_full = mx.repeat(k_full, self.heads_per_group, axis=1)
        v_full = mx.repeat(v_full, self.heads_per_group, axis=1)

        # Scaled dot-product attention
        output = mx.fast.scaled_dot_product_attention(
            q, k_full, v_full, scale=self.scale
        )  # (B, num_heads, T, head_dim)

        # Apply output gate
        output = output * mx.sigmoid(gate)

        # Reshape and project
        output = mx.transpose(output, (0, 2, 1, 3))  # (B, T, num_heads, head_dim)
        output = output.reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(output)
