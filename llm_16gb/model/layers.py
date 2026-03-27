"""Common layers: RMSNorm, RMSNormGated, partial RoPE."""

import mlx.core as mx
import mlx.nn as nn


class RMSNorm(nn.Module):
    """Qwen3.5-style RMSNorm with weight offset: output = (1 + weight) * norm(x).

    HF stores weight initialized to zeros; effective scale is 1 + weight.
    """
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, 1.0 + self.weight, self.eps)


class RMSNormGated(nn.Module):
    """RMSNorm with gating: norm(x) * silu(gate)."""
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        normed = mx.fast.rms_norm(x, self.weight, self.eps)
        return normed * mx.sigmoid(gate) * gate  # silu(gate) = gate * sigmoid(gate)


def build_rope_freqs(dim: int, max_pos: int, theta: float = 10_000_000.0) -> mx.array:
    """Precompute RoPE frequency table."""
    freqs = 1.0 / (theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
    t = mx.arange(max_pos, dtype=mx.float32)
    freqs = mx.outer(t, freqs)  # (max_pos, dim//2)
    return freqs


def apply_rotary_emb(x: mx.array, freqs: mx.array, position: int) -> mx.array:
    """Apply RoPE to x at given position using rotate_half (split-half) format.

    x shape: (B, H, T, D) where D is rotary_dim.
    freqs shape: (max_pos, D//2)
    """
    seq_len = x.shape[2]
    cos = mx.cos(freqs[position:position + seq_len])  # (T, D//2)
    sin = mx.sin(freqs[position:position + seq_len])  # (T, D//2)
    # Reshape for broadcasting: (1, 1, T, D//2)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    half = x.shape[-1] // 2
    x1 = x[..., :half]   # first half
    x2 = x[..., half:]   # second half
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return mx.concatenate([out1, out2], axis=-1)


def apply_partial_rotary_emb(
    q: mx.array, k: mx.array, freqs: mx.array, position: int, rotary_dim: int
) -> tuple[mx.array, mx.array]:
    """Apply RoPE to first rotary_dim dimensions only."""
    q_rot = apply_rotary_emb(q[..., :rotary_dim], freqs, position)
    q_pass = q[..., rotary_dim:]
    k_rot = apply_rotary_emb(k[..., :rotary_dim], freqs, position)
    k_pass = k[..., rotary_dim:]
    return (
        mx.concatenate([q_rot, q_pass], axis=-1),
        mx.concatenate([k_rot, k_pass], axis=-1),
    )
