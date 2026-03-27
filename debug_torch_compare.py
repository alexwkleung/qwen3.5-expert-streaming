"""Compare ONE layer's output between PyTorch (HF reference) and MLX.

This is the definitive test: use PyTorch to compute the correct output
for layer 0 (GatedDeltaNet) and layer 3 (FullAttention), then compare
against our MLX model's output.
"""

import gc
import torch
import torch.nn.functional as F
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from pathlib import Path

from llm_16gb.cli import load_non_expert_weights
from llm_16gb.config import ModelConfig
from llm_16gb.expert_store import ExpertStore
from llm_16gb.model.qwen35 import Qwen35MoE
from llm_16gb.cache import HybridCache
from llm_16gb.safetensors_reader import SafetensorsFile


HF_SNAP = Path("/Volumes/SanDisk/ai-models/.hf-cache/models--Qwen--Qwen3.5-35B-A3B/"
               "snapshots/ec2d4ece1ffb563322cbee9a48fe0e3fcbce0307")
model_dir = Path('/Volumes/SanDisk/ai-models/qwen35-a3b')
config = ModelConfig.from_hf_config(model_dir / 'config.json')
config.expert_store_path = str(model_dir / 'experts')
config.non_expert_weights_path = str(model_dir / 'non_expert_weights.safetensors')


def cos_sim_np(a, b):
    a = a.flatten().astype(np.float64)
    b = b.flatten().astype(np.float64)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)


def load_bf16_tensors(layer_idx):
    """Load all BF16 weights for a specific layer."""
    weights = {}
    for shard_idx in range(1, 15):
        shard_path = HF_SNAP / f"model.safetensors-{shard_idx:05d}-of-00014.safetensors"
        if not shard_path.exists():
            continue
        sf = SafetensorsFile(shard_path)
        for key in sf.keys():
            # Skip MTP and experts
            if key.startswith("mtp.") or "experts." in key:
                continue
            if f"layers.{layer_idx}." in key:
                t = sf.get_tensor(key)
                mx.eval(t)
                t_np = np.array(t, copy=False)
                weights[key] = torch.tensor(t_np, dtype=torch.float32)
                del t
            elif "embed_tokens" in key:
                t = sf.get_tensor(key)
                mx.eval(t)
                t_np = np.array(t, copy=False)
                weights[key] = torch.tensor(t_np, dtype=torch.float32)
                del t
        del sf
        gc.collect()
    return weights


def get_weight(weights, *possible_keys):
    for key in possible_keys:
        if key in weights:
            return weights[key]
    raise KeyError(f"None of {possible_keys} found")


# === Torch reference implementations ===

def torch_rms_norm(x, weight, eps=1e-6):
    """RMSNorm in PyTorch."""
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return weight * x


def torch_l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def torch_rms_norm_gated(x, gate, weight, eps=1e-6):
    """RMSNormGated in PyTorch."""
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = weight * x
    x = x * F.silu(gate.to(torch.float32))
    return x


def torch_recurrent_gated_delta(q, k, v, g, beta, initial_state=None):
    """Recurrent gated delta rule - HF reference."""
    q = torch_l2norm(q, dim=-1, eps=1e-6)
    k = torch_l2norm(k, dim=-1, eps=1e-6)
    # Transpose to (B, H, T, D)
    q, k, v, beta, g = [x.transpose(1, 2).contiguous().float() for x in (q, k, v, beta, g)]

    B, H, T, k_dim = k.shape
    v_dim = v.shape[-1]
    scale = k_dim ** -0.5
    q = q * scale

    state = torch.zeros(B, H, k_dim, v_dim, dtype=torch.float32) if initial_state is None else initial_state.float()
    outputs = []

    for i in range(T):
        q_t = q[:, :, i]
        k_t = k[:, :, i]
        v_t = v[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * q_t.unsqueeze(-1)).sum(dim=-2))

    output = torch.stack(outputs, dim=2)  # (B, H, T, v_dim)
    return output.transpose(1, 2).contiguous(), state  # (B, T, H, v_dim)


# === Load MLX model ===
print("=== Loading MLX model ===")
expert_store = ExpertStore(config, config.expert_store_path)
mlx_model = Qwen35MoE(config, expert_store)
load_non_expert_weights(mlx_model, Path(config.non_expert_weights_path))


# === Run MLX model on token_id=2, capture intermediates ===
print("\n=== MLX forward pass (layer 0) ===")
mlx_cache = HybridCache(config)
token_id = mx.array([[2]], dtype=mx.int32)

mlx_h = mlx_model.embed_tokens(token_id)
mx.eval(mlx_h)
mlx_h_np = np.array(mlx_h.astype(mx.float32), copy=False)

# Through layer 0 input norm
layer0 = mlx_model.layers[0]
mlx_normed = layer0.input_layernorm(mlx_h)
mx.eval(mlx_normed)
mlx_normed_np = np.array(mlx_normed.astype(mx.float32), copy=False)

# Through layer 0 attention
mlx_attn_out = layer0.attn(mlx_normed, mlx_cache)
mx.eval(mlx_attn_out)
mlx_attn_out_np = np.array(mlx_attn_out.astype(mx.float32), copy=False)

print(f"  MLX embed rms: {np.sqrt(np.mean(mlx_h_np**2)):.6f}")
print(f"  MLX normed rms: {np.sqrt(np.mean(mlx_normed_np**2)):.6f}")
print(f"  MLX attn_out rms: {np.sqrt(np.mean(mlx_attn_out_np**2)):.6f}")


# === Load BF16 weights and compute PyTorch reference ===
print("\n=== Loading BF16 weights for layer 0 ===")
weights = load_bf16_tensors(0)
print(f"  Loaded {len(weights)} tensors")
for k in sorted(weights.keys()):
    print(f"    {k}: {weights[k].shape}")


# Identify weight keys (handle different naming prefixes)
def w(suffix):
    """Find a weight by suffix."""
    for key in weights:
        if key.endswith(suffix):
            return weights[key]
    raise KeyError(f"No weight ending with {suffix}")


# === Compute PyTorch reference for layer 0 ===
print("\n=== PyTorch reference (layer 0 GatedDeltaNet) ===")

# 1. Embedding lookup
embed_w = w("embed_tokens.weight")
t_h = embed_w[2:3, :].unsqueeze(0)  # (1, 1, 2048)
print(f"  torch embed rms: {t_h.pow(2).mean().sqrt().item():.6f}")
print(f"  embed cos_sim: {cos_sim_np(mlx_h_np, t_h.numpy()):.6f}")

# 2. Input LayerNorm
norm_w = w(f"layers.0.input_layernorm.weight")
t_normed = torch_rms_norm(t_h, norm_w, eps=config.rms_norm_eps)
print(f"  torch normed rms: {t_normed.pow(2).mean().sqrt().item():.6f}")
print(f"  normed cos_sim: {cos_sim_np(mlx_normed_np, t_normed.numpy()):.6f}")

# 3. GatedDeltaNet forward
in_proj_qkv_w = w("layers.0.linear_attn.in_proj_qkv.weight")
in_proj_z_w = w("layers.0.linear_attn.in_proj_z.weight")
in_proj_a_w = w("layers.0.linear_attn.in_proj_a.weight")
in_proj_b_w = w("layers.0.linear_attn.in_proj_b.weight")
conv1d_w = w("layers.0.linear_attn.conv1d.weight")
A_log = w("layers.0.linear_attn.A_log")
dt_bias = w("layers.0.linear_attn.dt_bias")
norm_gated_w = w("layers.0.linear_attn.norm.weight")
out_proj_w = w("layers.0.linear_attn.out_proj.weight")

# Project QKV
t_qkv = F.linear(t_normed, in_proj_qkv_w)  # (1, 1, 8192)
print(f"  qkv rms: {t_qkv.pow(2).mean().sqrt().item():.6f}")

# Conv1d update (first token, conv state = zeros)
# Conv state: (B, conv_dim, kernel_size-1) = (1, 8192, 3)
# For first token with zero state, the conv window is [0, 0, 0, x]
conv_state = torch.zeros(1, 8192, 3)
t_qkv_t = t_qkv.transpose(1, 2)  # (1, 8192, 1)
full_window = torch.cat([conv_state, t_qkv_t], dim=2)  # (1, 8192, 4)
conv_kernel = conv1d_w.squeeze(1)  # (8192, 4)
t_conv_out = (full_window * conv_kernel.unsqueeze(0)).sum(dim=2)  # (1, 8192)

# Apply SiLU
t_conv_out = F.silu(t_conv_out)
t_conv_out = t_conv_out.unsqueeze(1)  # (1, 1, 8192)

# Compare conv output
mlx_attn = layer0.attn
mlx_qkv = mlx_attn.in_proj_qkv(mlx_normed)
mx.eval(mlx_qkv)
mlx_conv_state = mlx_cache.get_conv(0)  # fresh cache
mlx_conv_out, _ = mlx_attn._causal_conv1d_update(mlx_qkv, mlx_conv_state)
mlx_conv_out = nn.silu(mlx_conv_out)
mx.eval(mlx_conv_out)
print(f"  conv+silu cos_sim: {cos_sim_np(np.array(mlx_conv_out.astype(mx.float32)), t_conv_out.numpy()):.6f}")

# Split into Q, K, V
key_dim = config.key_dim  # 2048
value_dim = config.value_dim  # 4096
t_q = t_conv_out[:, :, :key_dim].reshape(1, 1, 16, 128)
t_k = t_conv_out[:, :, key_dim:2*key_dim].reshape(1, 1, 16, 128)
t_v = t_conv_out[:, :, 2*key_dim:].reshape(1, 1, 32, 128)

# Project Z, A, B from ORIGINAL input (not conv output)
t_z = F.linear(t_normed, in_proj_z_w).reshape(1, 1, 32, 128)
t_a = F.linear(t_normed, in_proj_a_w)  # (1, 1, 32)
t_b = F.linear(t_normed, in_proj_b_w)  # (1, 1, 32)

# Gating
t_beta = t_b.sigmoid()
t_g = -A_log.float().exp() * F.softplus(t_a.float() + dt_bias)

# Repeat Q, K from 16 to 32 heads
t_q = t_q.repeat_interleave(2, dim=2)  # (1, 1, 32, 128)
t_k = t_k.repeat_interleave(2, dim=2)

# Recurrent GatedDelta
t_output, t_state = torch_recurrent_gated_delta(t_q, t_k, t_v, t_g, t_beta)
# t_output: (1, 1, 32, 128)
t_output = t_output.squeeze(0).squeeze(0)  # (32, 128)

# Apply gated RMS norm
t_z_sq = t_z.squeeze(0).squeeze(0)  # (32, 128)
t_normed_out = torch_rms_norm_gated(t_output, t_z_sq, norm_gated_w, eps=config.rms_norm_eps)

# Reshape and project
t_normed_out = t_normed_out.reshape(1, 1, -1)  # (1, 1, 4096)
t_final = F.linear(t_normed_out, out_proj_w)  # (1, 1, 2048)

print(f"\n  torch attn_out rms: {t_final.pow(2).mean().sqrt().item():.6f}")
print(f"  MLX   attn_out rms: {np.sqrt(np.mean(mlx_attn_out_np**2)):.6f}")
print(f"  attn_out cos_sim: {cos_sim_np(mlx_attn_out_np, t_final.detach().numpy()):.6f}")

# If cos_sim is low, drill down into intermediates
if cos_sim_np(mlx_attn_out_np, t_final.detach().numpy()) < 0.999:
    print("\n  === DIVERGENCE DETECTED - drilling down ===")

    # Check Q, K, V after conv+silu+split
    mlx_q = mlx_conv_out[:, :, :key_dim].reshape(1, 1, 16, 128)
    mlx_k = mlx_conv_out[:, :, key_dim:2*key_dim].reshape(1, 1, 16, 128)
    mlx_v = mlx_conv_out[:, :, 2*key_dim:].reshape(1, 1, 32, 128)
    mx.eval(mlx_q, mlx_k, mlx_v)
    print(f"  Q cos_sim: {cos_sim_np(np.array(mlx_q.astype(mx.float32)), t_q[:,:,:16,:].numpy()):.6f}")
    print(f"  K cos_sim: {cos_sim_np(np.array(mlx_k.astype(mx.float32)), t_k[:,:,:16,:].numpy()):.6f}")
    print(f"  V cos_sim: {cos_sim_np(np.array(mlx_v.astype(mx.float32)), t_v.numpy()):.6f}")

    # Check Z, A, B
    mlx_z = mlx_attn.in_proj_z(mlx_normed[:, 0, :])
    mlx_a = mlx_attn.in_proj_a(mlx_normed[:, 0, :]).astype(mx.float32)
    mlx_b = mlx_attn.in_proj_b(mlx_normed[:, 0, :])
    mx.eval(mlx_z, mlx_a, mlx_b)
    print(f"  Z cos_sim: {cos_sim_np(np.array(mlx_z.astype(mx.float32)), t_z.squeeze(1).numpy()):.6f}")
    print(f"  A cos_sim: {cos_sim_np(np.array(mlx_a), t_a.squeeze(1).numpy()):.6f}")
    print(f"  B cos_sim: {cos_sim_np(np.array(mlx_b.astype(mx.float32)), t_b.squeeze(1).numpy()):.6f}")

    # Check recurrent output (before norm)
    mlx_attn_raw = layer0.attn
    # Need to re-run the recurrent part...
    mlx_q_rep = mx.repeat(mlx_q, 2, axis=2)[:, 0, :, :]
    mlx_k_rep = mx.repeat(mlx_k, 2, axis=2)[:, 0, :, :]
    mlx_v2 = mlx_v[:, 0, :, :]
    mx.eval(mlx_q_rep, mlx_k_rep, mlx_v2)

    # L2 normalize
    mlx_q_n = mlx_q_rep / mx.sqrt(mx.sum(mlx_q_rep * mlx_q_rep, axis=-1, keepdims=True) + 1e-6)
    mlx_k_n = mlx_k_rep / mx.sqrt(mx.sum(mlx_k_rep * mlx_k_rep, axis=-1, keepdims=True) + 1e-6)
    mlx_q_n = mlx_q_n * (128 ** -0.5)

    mlx_q_f = mlx_q_n.astype(mx.float32)
    mlx_k_f = mlx_k_n.astype(mx.float32)
    mlx_v_f = mlx_v2.astype(mx.float32)

    mlx_beta_val = mx.sigmoid(mlx_b)
    ab = mlx_a + mlx_attn_raw.dt_bias.astype(mx.float32)
    sp = mx.where(ab > 20.0, ab, mx.log1p(mx.exp(ab)))
    mlx_g_val = -mx.exp(mlx_attn_raw.A_log.astype(mx.float32)) * sp

    # State starts at zeros
    mlx_state = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    mlx_decay = mx.exp(mlx_g_val)[:, :, None, None]
    mlx_state = mlx_state * mlx_decay  # = 0

    mlx_kv = mx.sum(mlx_k_f[:, :, :, None] * mlx_state, axis=2)
    mlx_delta = (mlx_v_f - mlx_kv) * mlx_beta_val[:, :, None].astype(mx.float32)
    mlx_state = mlx_state + mlx_k_f[:, :, :, None] * mlx_delta[:, :, None, :]
    mlx_recurrent_out = mx.sum(mlx_q_f[:, :, :, None] * mlx_state, axis=2)
    mx.eval(mlx_recurrent_out)

    # Compare against torch recurrent output
    t_rec_out = t_output.detach().numpy()
    print(f"  recurrent_out cos_sim: {cos_sim_np(np.array(mlx_recurrent_out.astype(mx.float32)), t_rec_out):.6f}")
    print(f"  recurrent_out MLX rms: {np.sqrt(np.mean(np.array(mlx_recurrent_out.astype(mx.float32))**2)):.6f}")
    print(f"  recurrent_out torch rms: {np.sqrt(np.mean(t_rec_out**2)):.6f}")

    # Also compare the gated norm output
    mlx_norm_out = mlx_attn_raw.norm(mlx_recurrent_out, mlx_z.reshape(1, 32, 128))
    mx.eval(mlx_norm_out)
    t_norm_np = t_normed_out.squeeze(0).squeeze(0).reshape(32, 128).detach().numpy()
    mlx_norm_np = np.array(mlx_norm_out.astype(mx.float32))
    print(f"  gated_norm cos_sim: {cos_sim_np(mlx_norm_np, t_norm_np):.6f}")
