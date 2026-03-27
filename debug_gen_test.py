"""Quick generation test with the fixed model."""

import time
from pathlib import Path
from llm_16gb.cli import load_non_expert_weights
from llm_16gb.config import ModelConfig
from llm_16gb.expert_store import ExpertStore
from llm_16gb.model.qwen35 import Qwen35MoE
from llm_16gb.generate import generate
from llm_16gb.tokenizer import ChatTokenizer

model_dir = Path('/Volumes/SanDisk/ai-models/qwen35-a3b')
config = ModelConfig.from_hf_config(model_dir / 'config.json')
config.expert_store_path = str(model_dir / 'experts')
config.non_expert_weights_path = str(model_dir / 'non_expert_weights.safetensors')

expert_store = ExpertStore(config, config.expert_store_path)
model = Qwen35MoE(config, expert_store)
load_non_expert_weights(model, Path(config.non_expert_weights_path))
tokenizer = ChatTokenizer(model_dir)

print("=== Test 1: Simple greeting ===")
generate(model, tokenizer, "Hello!", max_tokens=100, temperature=0.7)
print()

print("\n=== Test 2: Knowledge question ===")
generate(model, tokenizer, "What is the capital of Japan?", max_tokens=100, temperature=0.7)
print()

print("\n=== Test 3: Coding question ===")
generate(model, tokenizer, "Write a Python function that checks if a number is prime.", max_tokens=150, temperature=0.7)
print()
