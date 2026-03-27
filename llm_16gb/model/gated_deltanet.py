"""GatedDeltaNet linear attention layer for Qwen3.5.

Recurrent linear attention with:
- Gated delta rule state update
- Causal depthwise convolution
- L2-normalized Q, K
- Gated RMS norm output
"""

import mlx.core as mx
import mlx.nn as nn

from ..cache import HybridCache
from ..config import ModelConfig
from .layers import RMSNormGated


class GatedDeltaNet(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        key_dim = config.key_dim        # 16 * 128 = 2048
        value_dim = config.value_dim    # 32 * 128 = 4096
        conv_dim = 2 * key_dim + value_dim  # 8192

        self.num_k_heads = config.linear_num_key_heads     # 16
        self.num_v_heads = config.linear_num_value_heads   # 32
        self.k_head_dim = config.linear_key_head_dim       # 128
        self.v_head_dim = config.linear_value_head_dim     # 128
        self.heads_per_group = self.num_v_heads // self.num_k_heads  # 2

        # Projections
        self.in_proj_qkv = nn.Linear(config.hidden_size, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, value_dim, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)

        # Depthwise causal conv1d
        self.conv1d_weight = mx.zeros((conv_dim, 1, config.linear_conv_kernel_dim))
        self.conv_dim = conv_dim
        self.kernel_size = config.linear_conv_kernel_dim

        # Learned parameters
        self.A_log = mx.zeros((self.num_v_heads,))
        self.dt_bias = mx.zeros((self.num_v_heads,))

        # Output
        self.norm = RMSNormGated(self.v_head_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(value_dim, config.hidden_size, bias=False)

    def _causal_conv1d_update(
        self, x: mx.array, conv_state: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Single-step causal conv1d update.

        x: (B, 1, conv_dim)
        conv_state: (B, conv_dim, kernel_size - 1)
        Returns: (output, new_conv_state)
        """
        x_squeezed = x[:, 0, :]  # (B, conv_dim)
        # Shift state left and append new input
        new_state = mx.concatenate([
            conv_state[:, :, 1:],
            x_squeezed[:, :, None]
        ], axis=2)  # (B, conv_dim, kernel_size - 1)

        # Wait - conv_state is (B, conv_dim, kernel_size-1) and we need kernel_size values
        # Full window = [old state values, new x]
        full_window = mx.concatenate([conv_state, x_squeezed[:, :, None]], axis=2)
        # full_window: (B, conv_dim, kernel_size)

        # Depthwise conv: per-channel dot product with kernel weights
        # conv1d_weight: (conv_dim, 1, kernel_size) -> squeeze to (conv_dim, kernel_size)
        w = self.conv1d_weight[:, 0, :]  # (conv_dim, kernel_size)
        output = (full_window * w[None, :, :]).sum(axis=2)  # (B, conv_dim)

        return output[:, None, :], new_state

    def _l2_normalize(self, x: mx.array) -> mx.array:
        """L2 normalize along last dimension."""
        norm = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-6)
        return x / norm

    def __call__(self, x: mx.array, cache: HybridCache) -> mx.array:
        """Forward pass for single-token inference (recurrent mode).

        x: (B, 1, hidden_size)
        """
        B = x.shape[0]

        # Project to QKV
        qkv = self.in_proj_qkv(x)  # (B, 1, 8192)

        # Causal conv1d update
        conv_state = cache.get_conv(self.layer_idx)
        qkv, new_conv_state = self._causal_conv1d_update(qkv, conv_state)
        cache.update_conv(self.layer_idx, new_conv_state)

        # SiLU activation
        qkv = nn.silu(qkv)

        # Split into Q, K, V
        key_dim = self.config.key_dim
        value_dim = self.config.value_dim
        q = qkv[:, :, :key_dim]                          # (B, 1, 2048)
        k = qkv[:, :, key_dim:2 * key_dim]               # (B, 1, 2048)
        v = qkv[:, :, 2 * key_dim:]                      # (B, 1, 4096)

        # Reshape to heads
        q = q.reshape(B, 1, self.num_k_heads, self.k_head_dim)   # (B, 1, 16, 128)
        k = k.reshape(B, 1, self.num_k_heads, self.k_head_dim)   # (B, 1, 16, 128)
        v = v.reshape(B, 1, self.num_v_heads, self.v_head_dim)   # (B, 1, 32, 128)

        # L2 normalize Q, K and scale Q
        q = self._l2_normalize(q)
        k = self._l2_normalize(k)
        q = q * (self.k_head_dim ** -0.5)

        # Expand Q, K from 16 heads to 32 heads (repeat interleave)
        q = mx.repeat(q, self.heads_per_group, axis=2)  # (B, 1, 32, 128)
        k = mx.repeat(k, self.heads_per_group, axis=2)  # (B, 1, 32, 128)

        # Squeeze sequence dim for recurrent computation
        q = q[:, 0, :, :]  # (B, 32, 128)
        k = k[:, 0, :, :]  # (B, 32, 128)
        v = v[:, 0, :, :]  # (B, 32, 128)

        # Compute gates (float32 for numerical stability, matching reference)
        a = self.in_proj_a(x[:, 0, :]).astype(mx.float32)  # (B, 32)
        b = self.in_proj_b(x[:, 0, :])  # (B, 32)
        beta = mx.sigmoid(b)  # (B, 32)
        ab = a + self.dt_bias.astype(mx.float32)
        # Numerically stable softplus: log1p(exp(x)) ≈ x for large x
        sp = mx.where(ab > 20.0, ab, mx.log1p(mx.exp(ab)))
        g = -mx.exp(self.A_log.astype(mx.float32)) * sp  # (B, 32)

        # Recurrent state update
        state = cache.get_recurrent(self.layer_idx)
        if state is None:
            state = mx.zeros(
                (B, self.num_v_heads, self.k_head_dim, self.v_head_dim),
                dtype=mx.float32,
            )

        # Cast to float32 for numerical stability
        q_f = q.astype(mx.float32)
        k_f = k.astype(mx.float32)
        v_f = v.astype(mx.float32)

        # Decay: state *= exp(g)
        decay = mx.exp(g)[:, :, None, None]  # (B, 32, 1, 1)
        state = state * decay

        # Retrieve: kv = K @ state -> (B, 32, 128)
        kv = mx.sum(k_f[:, :, :, None] * state, axis=2)  # (B, 32, 128)

        # Delta rule: delta = (V - kv) * beta
        delta = (v_f - kv) * beta[:, :, None].astype(mx.float32)  # (B, 32, 128)

        # Update: state += outer(K, delta)
        state = state + k_f[:, :, :, None] * delta[:, :, None, :]  # (B, 32, 128, 128)

        # Read: output = Q @ state -> (B, 32, 128)
        output = mx.sum(q_f[:, :, :, None] * state, axis=2)  # (B, 32, 128)

        cache.update_recurrent(self.layer_idx, state)

        # Cast back and reshape
        output = output.astype(x.dtype)  # (B, 32, 128)

        # Project Z for gating
        z = self.in_proj_z(x[:, 0, :])  # (B, 4096)
        z = z.reshape(B, self.num_v_heads, self.v_head_dim)  # (B, 32, 128)

        # Apply gated RMS norm per head
        output = self.norm(output, z)  # (B, 32, 128)

        # Reshape to (B, 1, value_dim) and project out
        output = output.reshape(B, 1, self.config.value_dim)
        return self.out_proj(output)
