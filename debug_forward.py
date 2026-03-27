"""Diagnostic: run one forward pass and inspect intermediate values."""

import mlx.core as mx
import mlx.nn as nn
from pathlib import Path

from llm_16gb.cli import load_non_expert_weights
from llm_16gb.config import ModelConfig
from llm_16gb.expert_store import ExpertStore
from llm_16gb.model.qwen35 import Qwen35MoE
from llm_16gb.cache import HybridCache
from llm_16gb.tokenizer import ChatTokenizer


def stats(name, x):
    """Print stats about a tensor."""
    x_f = x.astype(mx.float32).reshape(-1)
    mx.eval(x_f)
    print(f"  {name}: shape={x.shape} dtype={x.dtype} "
          f"min={x_f.min().item():.6f} max={x_f.max().item():.6f} "
          f"mean={x_f.mean().item():.6f} std={mx.sqrt(mx.mean(x_f * x_f)).item():.6f}")


model_dir = Path('/Volumes/SanDisk/ai-models/qwen35-a3b')
config = ModelConfig.from_hf_config(model_dir / 'config.json')
config.expert_store_path = str(model_dir / 'experts')
config.non_expert_weights_path = str(model_dir / 'non_expert_weights.safetensors')

expert_store = ExpertStore(config, config.expert_store_path)
model = Qwen35MoE(config, expert_store)
load_non_expert_weights(model, Path(config.non_expert_weights_path))
tokenizer = ChatTokenizer(model_dir)

# Check some key parameter values
print("\n=== Key Parameter Values ===")
print(f"A_log (layer 0): {model.layers[0].attn.A_log}")
print(f"dt_bias (layer 0): {model.layers[0].attn.dt_bias}")
print(f"conv1d_weight (layer 0): shape={model.layers[0].attn.conv1d_weight.shape}")

conv_w = model.layers[0].attn.conv1d_weight
mx.eval(conv_w)
stats("conv1d_weight L0", conv_w)

# Single token forward pass with instrumentation
print("\n=== Forward Pass (token_id=2, one step) ===")
cache = HybridCache(config)
token_id = mx.array([[2]], dtype=mx.int32)  # some token

# Embedding
h = model.embed_tokens(token_id)
mx.eval(h)
stats("embed_out", h)

# Process through first few layers with detailed inspection
for layer_idx in range(min(5, config.num_hidden_layers)):
    layer = model.layers[layer_idx]
    layer_type = config.layer_types[layer_idx]

    print(f"\n--- Layer {layer_idx} ({layer_type}) ---")

    # Pre-norm
    normed = layer.input_layernorm(h)
    mx.eval(normed)
    stats("input_norm", normed)

    # Attention
    attn_out = layer.attn(normed.reshape(h.shape[0], 1, -1) if normed.ndim == 2 else normed, cache)
    mx.eval(attn_out)
    stats("attn_out", attn_out)

    # Residual
    h_after_attn = h + attn_out
    mx.eval(h_after_attn)
    stats("after_attn_residual", h_after_attn)

    # Post-norm
    normed2 = layer.post_attention_layernorm(h_after_attn)
    mx.eval(normed2)
    stats("post_attn_norm", normed2)

    # MoE
    mlp_out = layer.mlp(normed2)
    mx.eval(mlp_out)
    stats("mlp_out", mlp_out)

    # Residual
    h = h_after_attn + mlp_out
    mx.eval(h)
    stats("layer_out", h)

    cache.advance(1)

# Continue remaining layers without detailed inspection
print(f"\n=== Remaining layers ===")
for layer_idx in range(5, config.num_hidden_layers):
    layer = model.layers[layer_idx]
    h = layer(h, cache)
    mx.eval(h)
    cache.advance(1)

    if layer_idx % 10 == 9 or layer_idx == config.num_hidden_layers - 1:
        stats(f"layer_{layer_idx}_out", h)

# Final norm and lm_head
h = model.norm(h)
mx.eval(h)
stats("final_norm", h)

logits = model.lm_head(h)
mx.eval(logits)
stats("logits", logits)

# Check top-k predictions
logits_1d = logits[0, 0, :]
top_k = mx.argpartition(-logits_1d, kth=10)[:10]
mx.eval(top_k)
top_ids = top_k.tolist()
top_vals = [logits_1d[i].item() for i in top_ids]
print(f"\nTop 10 predictions:")
for tid, val in sorted(zip(top_ids, top_vals), key=lambda x: -x[1]):
    try:
        tok = tokenizer.decode([tid])
    except:
        tok = "<?>"
    print(f"  token_id={tid} logit={val:.4f} text='{tok}'")
