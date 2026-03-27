"""Definitive test: load BF16 weights (no quantization) and run forward pass.

If BF16 model produces correct output but Q8 doesn't -> quantization issue.
If BF16 model also produces garbage -> model architecture/logic issue.
"""

import gc
import mlx.core as mx
import mlx.nn as nn
from pathlib import Path

from llm_16gb.config import ModelConfig
from llm_16gb.expert_store import ExpertStore
from llm_16gb.model.qwen35 import Qwen35MoE
from llm_16gb.cache import HybridCache
from llm_16gb.safetensors_reader import SafetensorsFile
from llm_16gb.tokenizer import ChatTokenizer


HF_SNAP = Path("/Volumes/SanDisk/ai-models/.hf-cache/models--Qwen--Qwen3.5-35B-A3B/"
               "snapshots/ec2d4ece1ffb563322cbee9a48fe0e3fcbce0307")
model_dir = Path('/Volumes/SanDisk/ai-models/qwen35-a3b')

config = ModelConfig.from_hf_config(model_dir / 'config.json')
config.expert_store_path = str(model_dir / 'experts')
config.non_expert_weights_path = str(model_dir / 'non_expert_weights.safetensors')

tokenizer = ChatTokenizer(model_dir)


def _map_hf_key(key: str) -> str | None:
    """Map HF key to our model parameter path."""
    # Strip multimodal prefix
    for prefix in ["model.language_model.model.", "model.language_model."]:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break

    # Skip visual/mtp
    if key.startswith("visual") or key.startswith("mtp."):
        return None

    # lm_head stays as is
    if key == "lm_head.weight":
        return key

    # Strip "model." prefix
    if key.startswith("model."):
        key = key[len("model."):]

    if not key.startswith("layers."):
        return key  # embed_tokens.weight, norm.weight

    parts = key.split(".", 2)
    if len(parts) < 3:
        return key
    layer_prefix = f"layers.{parts[1]}"
    suffix = parts[2]

    # Attention remapping
    if suffix.startswith("linear_attn."):
        rest = suffix[len("linear_attn."):]
        if rest == "conv1d.weight":
            return f"{layer_prefix}.attn.conv1d_weight"
        return f"{layer_prefix}.attn.{rest}"

    if suffix.startswith("self_attn."):
        rest = suffix[len("self_attn."):]
        return f"{layer_prefix}.attn.{rest}"

    # Router
    if suffix.startswith("mlp.gate."):
        rest = suffix[len("mlp.gate."):]
        return f"{layer_prefix}.mlp.router.{rest}"

    return f"{layer_prefix}.{suffix}"


# === Step 1: Build model WITHOUT quantization ===
print("=== Building BF16 model (no quantization) ===")
expert_store = ExpertStore(config, config.expert_store_path)
model = Qwen35MoE(config, expert_store)
# NOTE: NOT calling _quantize_model — all Linear layers stay as float16

# We need to also fix the embedding: it's QuantizedEmbedding by default
# Replace it with a regular Embedding
model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)


# === Step 2: Load BF16 weights from HF shards ===
print("\n=== Loading BF16 weights from HF shards ===")
params = []
n_loaded = 0
n_skipped = 0

for shard_idx in range(1, 15):
    shard_path = HF_SNAP / f"model.safetensors-{shard_idx:05d}-of-00014.safetensors"
    if not shard_path.exists():
        continue
    sf = SafetensorsFile(shard_path)
    for key in sf.keys():
        mlx_name = _map_hf_key(key)
        if mlx_name is None:
            continue

        # Skip expert weights (they're on SSD)
        if ".mlp.experts." in key:
            continue

        try:
            t = sf.get_tensor(key)
            # Convert BF16 -> float16 for memory efficiency
            t = t.astype(mx.float16)
            mx.eval(t)
            params.append((mlx_name, t))
            n_loaded += 1
        except Exception as e:
            print(f"  Error loading {key}: {e}")
            n_skipped += 1

    del sf
    gc.collect()
    print(f"  Shard {shard_idx}: {n_loaded} params loaded so far")

print(f"\nTotal: {n_loaded} loaded, {n_skipped} skipped")

# Load into model
model.load_weights(params, strict=False)
mx.eval(model.parameters())
del params
gc.collect()


# === Step 3: Quick sanity check on weights ===
print("\n=== Weight sanity checks ===")
# Check embedding
embed_w = model.embed_tokens.weight
mx.eval(embed_w)
print(f"  embed_tokens.weight: shape={embed_w.shape} dtype={embed_w.dtype}")
r = mx.sqrt(mx.mean(embed_w.astype(mx.float32) ** 2))
mx.eval(r)
print(f"    rms={r.item():.6f}")

# Check a few layer weights
for lidx in [0, 3, 10, 39]:
    layer = model.layers[lidx]
    lt = config.layer_types[lidx]
    if lt == "linear_attention":
        w = layer.attn.in_proj_qkv.weight
    else:
        w = layer.attn.q_proj.weight
    mx.eval(w)
    r = mx.sqrt(mx.mean(w.astype(mx.float32) ** 2))
    mx.eval(r)
    print(f"  L{lidx} ({lt[:3]}) attn weight: shape={w.shape} dtype={w.dtype} rms={r.item():.6f}")

# Check lm_head
lm_w = model.lm_head.weight
mx.eval(lm_w)
r = mx.sqrt(mx.mean(lm_w.astype(mx.float32) ** 2))
mx.eval(r)
print(f"  lm_head.weight: shape={lm_w.shape} dtype={lm_w.dtype} rms={r.item():.6f}")


# === Step 4: Forward pass on token_id=2 ===
print("\n=== BF16 Forward Pass (token_id=2) ===")
cache = HybridCache(config)
h = model.embed_tokens(mx.array([[2]], dtype=mx.int32))
mx.eval(h)
r = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2))
mx.eval(r)
print(f"  embed: rms={r.item():.6f}")

for layer_idx in range(config.num_hidden_layers):
    h = model.layers[layer_idx](h, cache)
    mx.eval(h)
    cache.advance(1)

    if layer_idx < 5 or layer_idx % 10 == 9 or layer_idx == config.num_hidden_layers - 1:
        r = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2))
        mx.eval(r)
        print(f"  L{layer_idx:02d}: rms={r.item():.6f}")

h = model.norm(h)
logits = model.lm_head(h)
mx.eval(logits)
r = mx.sqrt(mx.mean(logits.astype(mx.float32) ** 2))
mx.eval(r)
print(f"  logits: rms={r.item():.6f}")

# Top predictions
l1d = logits[0, 0, :]
top_k = mx.argpartition(-l1d, kth=10)[:10]
mx.eval(top_k)
tids = top_k.tolist()
tvals = [l1d[i].item() for i in tids]
print(f"\nBF16 Top 10 predictions for token_id=2:")
for tid, val in sorted(zip(tids, tvals), key=lambda x: -x[1]):
    try:
        tok = tokenizer.decode([tid])
    except:
        tok = "<?>"
    print(f"  token_id={tid:6d} logit={val:8.4f} text='{tok}'")


# === Step 5: Multi-token test ===
print("\n\n=== BF16 Multi-token: 'The capital of France is' ===")
cache2 = HybridCache(config)
test_tokens = tokenizer.encode("The capital of France is")
print(f"  Tokens: {test_tokens}")

for tid in test_tokens:
    input_ids = mx.array([[tid]], dtype=mx.int32)
    logits = model(input_ids, cache2)
    cache2.advance(1)
    mx.eval(logits)

l1d = logits[0, 0, :]
top_k = mx.argpartition(-l1d, kth=10)[:10]
mx.eval(top_k)
tids = top_k.tolist()
tvals = [l1d[i].item() for i in tids]
print(f"\nBF16 Top 10 after 'The capital of France is':")
for tid, val in sorted(zip(tids, tvals), key=lambda x: -x[1]):
    try:
        tok = tokenizer.decode([tid])
    except:
        tok = "<?>"
    print(f"  token_id={tid:6d} logit={val:8.4f} text='{tok}'")
