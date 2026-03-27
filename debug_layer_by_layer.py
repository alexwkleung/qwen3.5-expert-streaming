"""Diagnostic: track hidden state through all 40 layers for a single token.

Checks for NaN/Inf, tracks norms, and reports top predictions.
"""

import mlx.core as mx
import mlx.nn as nn
from pathlib import Path

from llm_16gb.cli import load_non_expert_weights
from llm_16gb.config import ModelConfig
from llm_16gb.expert_store import ExpertStore
from llm_16gb.model.qwen35 import Qwen35MoE
from llm_16gb.cache import HybridCache
from llm_16gb.tokenizer import ChatTokenizer


def check(name, x):
    """Print stats and check for numerical issues."""
    x_f = x.astype(mx.float32).reshape(-1)
    mx.eval(x_f)
    has_nan = mx.any(mx.isnan(x_f)).item()
    has_inf = mx.any(mx.isinf(x_f)).item()
    rms = mx.sqrt(mx.mean(x_f * x_f)).item()
    mn = x_f.min().item()
    mx_val = x_f.max().item()
    flag = ""
    if has_nan:
        flag += " *** NaN ***"
    if has_inf:
        flag += " *** Inf ***"
    if rms > 1000:
        flag += " *** LARGE ***"
    if rms < 1e-6 and rms != 0:
        flag += " *** TINY ***"
    print(f"  {name}: rms={rms:.6f} min={mn:.6f} max={mx_val:.6f}{flag}")
    return has_nan or has_inf


model_dir = Path('/Volumes/SanDisk/ai-models/qwen35-a3b')
config = ModelConfig.from_hf_config(model_dir / 'config.json')
config.expert_store_path = str(model_dir / 'experts')
config.non_expert_weights_path = str(model_dir / 'non_expert_weights.safetensors')

expert_store = ExpertStore(config, config.expert_store_path)
model = Qwen35MoE(config, expert_store)
load_non_expert_weights(model, Path(config.non_expert_weights_path))
tokenizer = ChatTokenizer(model_dir)

# === Test 1: Single token through all layers ===
print("\n=== Single Token (id=2) Through All 40 Layers ===")
cache = HybridCache(config)
token_id = mx.array([[2]], dtype=mx.int32)

h = model.embed_tokens(token_id)
mx.eval(h)
check("embed", h)

bad = False
for layer_idx in range(config.num_hidden_layers):
    layer = model.layers[layer_idx]
    layer_type = config.layer_types[layer_idx]

    # Pre-attention norm
    residual = h
    normed = layer.input_layernorm(h)
    mx.eval(normed)

    # Attention
    attn_out = layer.attn(normed, cache)
    mx.eval(attn_out)

    # Residual
    h_after_attn = residual + attn_out
    mx.eval(h_after_attn)

    # Post-attention norm
    normed2 = layer.post_attention_layernorm(h_after_attn)
    mx.eval(normed2)

    # MoE
    mlp_out = layer.mlp(normed2)
    mx.eval(mlp_out)

    # Residual
    h = h_after_attn + mlp_out
    mx.eval(h)

    cache.advance(1)

    b = check(f"L{layer_idx:02d} ({layer_type[:3]})", h)
    if b:
        bad = True
        print(f"  *** NUMERICAL ISSUE at layer {layer_idx} ***")
        break

    # Also check attention output and MoE output for debugging
    if layer_idx < 3 or layer_idx % 10 == 9 or layer_idx == config.num_hidden_layers - 1:
        check(f"  L{layer_idx:02d} attn_out", attn_out)
        check(f"  L{layer_idx:02d} mlp_out", mlp_out)

if not bad:
    # Final norm and lm_head
    h = model.norm(h)
    mx.eval(h)
    check("final_norm", h)

    logits = model.lm_head(h)
    mx.eval(logits)
    check("logits", logits)

    # Top predictions
    logits_1d = logits[0, 0, :]
    top_k = mx.argpartition(-logits_1d, kth=10)[:10]
    mx.eval(top_k)
    top_ids = top_k.tolist()
    top_vals = [logits_1d[i].item() for i in top_ids]
    print(f"\nTop 10 predictions for token_id=2:")
    for tid, val in sorted(zip(top_ids, top_vals), key=lambda x: -x[1]):
        try:
            tok = tokenizer.decode([tid])
        except:
            tok = "<?>"
        print(f"  token_id={tid:6d} logit={val:8.4f} text='{tok}'")

# === Test 2: Check softplus values across layers ===
print("\n\n=== Softplus Gate Values (a + dt_bias range) ===")
cache2 = HybridCache(config)
h2 = model.embed_tokens(mx.array([[2]], dtype=mx.int32))
mx.eval(h2)

for layer_idx in range(config.num_hidden_layers):
    layer = model.layers[layer_idx]
    layer_type = config.layer_types[layer_idx]
    if layer_type != "linear_attention":
        h2 = layer(h2, cache2)
        mx.eval(h2)
        cache2.advance(1)
        continue

    # Manual forward to inspect gate values
    residual = h2
    normed = layer.input_layernorm(h2)
    mx.eval(normed)

    attn = layer.attn
    x_in = normed

    # Compute a + dt_bias
    a_val = attn.in_proj_a(x_in[:, 0, :]).astype(mx.float32)
    ab = a_val + attn.dt_bias.astype(mx.float32)
    mx.eval(ab)
    ab_flat = ab.reshape(-1)
    ab_min = ab_flat.min().item()
    ab_max = ab_flat.max().item()
    ab_mean = ab_flat.mean().item()

    # Check softplus
    sp = mx.where(ab > 20.0, ab, mx.log1p(mx.exp(ab)))
    g = -mx.exp(attn.A_log.astype(mx.float32)) * sp
    decay = mx.exp(g)
    mx.eval(decay)
    d_flat = decay.reshape(-1)
    d_min = d_flat.min().item()
    d_max = d_flat.max().item()

    print(f"  L{layer_idx:02d}: a+dt_bias=[{ab_min:.3f}, {ab_max:.3f}] mean={ab_mean:.3f}  "
          f"decay=[{d_min:.6f}, {d_max:.6f}]")

    # Continue forward pass
    attn_out = layer.attn(normed, cache2)
    mx.eval(attn_out)
    h2 = residual + attn_out

    normed2 = layer.post_attention_layernorm(h2)
    mx.eval(normed2)
    mlp_out = layer.mlp(normed2)
    mx.eval(mlp_out)
    h2 = h2 + mlp_out
    mx.eval(h2)
    cache2.advance(1)

# === Test 3: Multi-token test with a simple prompt ===
print("\n\n=== Multi-token Test: 'The capital of France is' ===")
cache3 = HybridCache(config)
test_tokens = tokenizer.encode("The capital of France is")
print(f"  Token ids: {test_tokens}")
print(f"  Decoded: '{tokenizer.decode(test_tokens)}'")

for tid in test_tokens:
    input_ids = mx.array([[tid]], dtype=mx.int32)
    logits = model(input_ids, cache3)
    cache3.advance(1)
    mx.eval(logits)

# Check prediction after "The capital of France is"
logits_1d = logits[0, 0, :]
top_k = mx.argpartition(-logits_1d, kth=10)[:10]
mx.eval(top_k)
top_ids = top_k.tolist()
top_vals = [logits_1d[i].item() for i in top_ids]
print(f"\nTop 10 predictions after 'The capital of France is':")
for tid, val in sorted(zip(top_ids, top_vals), key=lambda x: -x[1]):
    try:
        tok = tokenizer.decode([tid])
    except:
        tok = "<?>"
    print(f"  token_id={tid:6d} logit={val:8.4f} text='{tok}'")
