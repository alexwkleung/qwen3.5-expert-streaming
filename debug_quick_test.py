"""Quick test: does the model produce coherent output after the Q/gate fix?"""

import mlx.core as mx
from pathlib import Path

from llm_16gb.cli import load_non_expert_weights
from llm_16gb.config import ModelConfig
from llm_16gb.expert_store import ExpertStore
from llm_16gb.model.qwen35 import Qwen35MoE
from llm_16gb.cache import HybridCache
from llm_16gb.tokenizer import ChatTokenizer

model_dir = Path('/Volumes/SanDisk/ai-models/qwen35-a3b')
config = ModelConfig.from_hf_config(model_dir / 'config.json')
config.expert_store_path = str(model_dir / 'experts')
config.non_expert_weights_path = str(model_dir / 'non_expert_weights.safetensors')

expert_store = ExpertStore(config, config.expert_store_path)
model = Qwen35MoE(config, expert_store)
load_non_expert_weights(model, Path(config.non_expert_weights_path))
tokenizer = ChatTokenizer(model_dir)

# Test 1: Single token
print("=== Token id=2 ===")
cache = HybridCache(config)
logits = model(mx.array([[2]], dtype=mx.int32), cache)
cache.advance(1)
mx.eval(logits)

l1d = logits[0, 0, :]
top_k = mx.argpartition(-l1d, kth=10)[:10]
mx.eval(top_k)
for tid in sorted(top_k.tolist(), key=lambda t: -l1d[t].item()):
    print(f"  {tid:6d} logit={l1d[tid].item():8.4f} '{tokenizer.decode([tid])}'")

# Test 2: "The capital of France is"
print("\n=== 'The capital of France is' ===")
cache2 = HybridCache(config)
tokens = tokenizer.encode("The capital of France is")
print(f"  Tokens: {tokens}")
for tid in tokens:
    logits = model(mx.array([[tid]], dtype=mx.int32), cache2)
    cache2.advance(1)
    mx.eval(logits)

l1d = logits[0, 0, :]
top_k = mx.argpartition(-l1d, kth=10)[:10]
mx.eval(top_k)
for tid in sorted(top_k.tolist(), key=lambda t: -l1d[t].item()):
    print(f"  {tid:6d} logit={l1d[tid].item():8.4f} '{tokenizer.decode([tid])}'")

# Test 3: Generate a few tokens with greedy decoding
print("\n=== Generation: 'Hello, how are you?' ===")
cache3 = HybridCache(config)
prompt_tokens = tokenizer.apply_chat([{"role": "user", "content": "Hello, how are you?"}])
print(f"  Prompt tokens ({len(prompt_tokens)}): {prompt_tokens}")

for tid in prompt_tokens:
    logits = model(mx.array([[tid]], dtype=mx.int32), cache3)
    cache3.advance(1)
    mx.eval(logits)

# Greedy decode 30 tokens
generated = []
for _ in range(30):
    next_id = mx.argmax(logits[0, 0, :]).item()
    if next_id == tokenizer.eos_token_id:
        break
    generated.append(next_id)
    logits = model(mx.array([[next_id]], dtype=mx.int32), cache3)
    cache3.advance(1)
    mx.eval(logits)

print(f"  Generated: '{tokenizer.decode(generated)}'")
