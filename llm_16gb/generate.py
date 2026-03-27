"""Token generation loop with sampling."""

import time

import mlx.core as mx

from .cache import HybridCache
from .config import ModelConfig
from .model.qwen35 import Qwen35MoE
from .tokenizer import ChatTokenizer


def sample_token(
    logits: mx.array,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
) -> int :
    """Sample a token from logits with temperature, top-k, and top-p."""
    if temperature <= 0:
        return mx.argmax(logits, axis=-1).item()

    logits = logits / temperature

    # Top-K filtering
    if top_k > 0:
        top_k_values = mx.topk(logits, k=top_k)
        threshold = top_k_values[-1]
        logits = mx.where(logits < threshold, mx.array(float("-inf")), logits)

    # Top-P (nucleus) filtering
    if top_p < 1.0:
        sorted_indices = mx.argsort(-logits)
        sorted_logits = mx.take(logits, sorted_indices)
        probs = mx.softmax(sorted_logits)
        cumulative_probs = mx.cumsum(probs)
        mask = cumulative_probs - probs > top_p
        sorted_logits = mx.where(mask, mx.array(float("-inf")), sorted_logits)
        # Scatter back
        logits = mx.zeros_like(logits)
        logits = logits.at[sorted_indices].add(sorted_logits)

    probs = mx.softmax(logits)
    return mx.random.categorical(mx.log(probs + 1e-10)).item()


def generate(
    model: Qwen35MoE,
    tokenizer: ChatTokenizer,
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    stream: bool = True,
) -> str:
    """Generate text from a prompt.

    If stream=True, prints tokens as they are generated.
    """
    config = model.config

    # Tokenize
    messages = [{"role": "user", "content": prompt}]
    token_ids = tokenizer.apply_chat(messages)

    cache = HybridCache(config)
    generated_ids: list[int] = []

    print(f"\n[prompt: {len(token_ids)} tokens]")
    if stream:
        print("", end="", flush=True)

    t_start = time.perf_counter()
    prompt_time = 0.0

    # Process prompt tokens one at a time
    # (chunk processing for GatedDeltaNet would be faster but requires
    # the chunk algorithm; single-token recurrent mode works for now)
    if not token_ids:
        raise ValueError("Tokenizer produced empty token sequence")
    logits = None
    for i, tid in enumerate(token_ids):
        input_ids = mx.array([[tid]], dtype=mx.int32)
        logits = model(input_ids, cache)
        cache.advance(1)
        mx.eval(logits)

    prompt_time = time.perf_counter() - t_start
    print(f"[prompt processed in {prompt_time:.1f}s, "
          f"{len(token_ids) / prompt_time:.1f} tok/s]")

    # Generate
    t_gen_start = time.perf_counter()
    tokens_generated = 0

    for step in range(max_tokens):
        # Sample from last logits
        next_logits = logits[0, -1, :]  # (vocab_size,)
        next_id = sample_token(next_logits, temperature, top_p, top_k)

        if next_id == tokenizer.eos_token_id:
            break

        generated_ids.append(next_id)
        tokens_generated += 1

        if stream:
            token_str = tokenizer.decode([next_id])
            print(token_str, end="", flush=True)

        # Forward pass with new token
        input_ids = mx.array([[next_id]], dtype=mx.int32)
        logits = model(input_ids, cache)
        cache.advance(1)
        mx.eval(logits)

    t_gen_end = time.perf_counter()
    gen_time = t_gen_end - t_gen_start

    if stream:
        print()

    if tokens_generated > 0:
        print(f"\n[generated {tokens_generated} tokens in {gen_time:.1f}s, "
              f"{tokens_generated / gen_time:.2f} tok/s]")

    return tokenizer.decode(generated_ids)
