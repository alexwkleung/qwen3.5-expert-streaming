"""CLI entry point for interactive chat."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
from safetensors import safe_open

from .cache import HybridCache
from .config import ModelConfig
from .expert_store import ExpertStore
from .generate import generate
from .model.qwen35 import Qwen35MoE
from .tokenizer import ChatTokenizer


def _map_hf_name(name: str) -> str | None:
    """Map saved weight name to MLX model parameter path.

    Saved names (from prepare_weights):
        model.layers.{i}.linear_attn.in_proj_qkv.weight
        model.layers.{i}.self_attn.q_proj.weight
        model.layers.{i}.mlp.gate.weight  (router)
        model.embed_tokens.weight
        lm_head.weight
        model.norm.weight

    MLX model paths:
        layers.{i}.attn.in_proj_qkv.weight
        layers.{i}.attn.q_proj.weight
        layers.{i}.mlp.router.weight
        embed_tokens.weight
        lm_head.weight
        norm.weight
    """
    # Global weights
    if name == "lm_head.weight":
        return name
    if name.startswith("model."):
        name = name[len("model."):]

    # Not a layer weight
    if not name.startswith("layers."):
        return name  # embed_tokens.weight, norm.weight

    # Layer weights: extract layer index and suffix
    parts = name.split(".", 2)  # ["layers", "{i}", "rest..."]
    if len(parts) < 3:
        return name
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

    # Router: HF "mlp.gate" -> our "mlp.router"
    if suffix.startswith("mlp.gate."):
        rest = suffix[len("mlp.gate."):]
        return f"{layer_prefix}.mlp.router.{rest}"

    return f"{layer_prefix}.{suffix}"


def _quantize_model(model: Qwen35MoE):
    """Convert large Linear layers to QuantizedLinear (Q8, group_size=64).

    Must be called before loading quantized weights so shapes match.
    Small layers (min dim < 64) are kept as regular Linear (saved as float16).
    """
    import mlx.nn as nn

    def should_quantize(path: str, module: nn.Module) -> bool:
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            return False
        if isinstance(module, nn.Linear):
            return min(module.weight.shape) >= 64
        return False

    nn.quantize(model, group_size=64, bits=8, class_predicate=should_quantize)


def load_non_expert_weights(model: Qwen35MoE, weights_path: Path):
    """Load non-expert weights from safetensors into the model."""
    print(f"Loading non-expert weights from {weights_path}...")
    t0 = time.perf_counter()

    # Step 1: Convert model's large Linear layers to QuantizedLinear
    _quantize_model(model)

    # Step 2: Load weights — stream from safetensors to avoid double memory
    params = []
    with safe_open(str(weights_path), framework="numpy") as f:
        all_keys = set(f.keys())
        for name in sorted(all_keys):
            if name.endswith(".scales") or name.endswith(".biases"):
                continue

            mlx_name = _map_hf_name(name)
            if mlx_name is None:
                continue

            scales_key = f"{name}.scales"
            biases_key = f"{name}.biases"

            if scales_key in all_keys:
                # Quantized weight — load weight+scales+biases together
                if mlx_name.endswith(".weight"):
                    base = mlx_name[:-len(".weight")]
                else:
                    base = mlx_name
                params.append((f"{base}.weight", mx.array(f.get_tensor(name))))
                params.append((f"{base}.scales", mx.array(f.get_tensor(scales_key))))
                params.append((f"{base}.biases", mx.array(f.get_tensor(biases_key))))
            else:
                params.append((mlx_name, mx.array(f.get_tensor(name))))

    n_params = len(params)
    model.load_weights(params, strict=False)
    del params
    mx.eval(model.parameters())

    elapsed = time.perf_counter() - t0
    print(f"Loaded {n_params} parameters in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-35B-A3B inference on 16GB")
    parser.add_argument(
        "--model-dir", type=str,
        default="/Volumes/SanDisk/ai-models/qwen35-a3b",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--cache-size", type=int, default=256,
                        help="Number of experts to cache in RAM (each ~1.7MB)")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)

    # Load config
    config = ModelConfig.from_hf_config(model_dir / "config.json")
    config.expert_store_path = str(model_dir / "experts")
    config.non_expert_weights_path = str(model_dir / "non_expert_weights.safetensors")

    print(f"Qwen3.5-35B-A3B | 16GB mode")
    print(f"  Layers: {config.num_hidden_layers} ({config.num_linear_layers} linear + "
          f"{config.num_full_attn_layers} full attention)")
    print(f"  Experts: {config.num_experts} total, {config.num_experts_per_tok} active/token")
    print(f"  Expert store: {config.expert_store_path}")

    # Initialize expert store (opens file descriptors)
    expert_store = ExpertStore(config, config.expert_store_path, cache_size=args.cache_size)

    # Build model
    print("\nBuilding model...")
    model = Qwen35MoE(config, expert_store)

    # Load non-expert weights
    load_non_expert_weights(model, Path(config.non_expert_weights_path))

    # Load tokenizer
    tokenizer = ChatTokenizer(model_dir)

    # Interactive loop
    print("\nReady. Type your prompt (or 'quit' to exit).\n")

    while True:
        try:
            prompt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt or prompt.lower() in ("quit", "exit", "q"):
            break

        generate(
            model, tokenizer, prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        print()


if __name__ == "__main__":
    main()
