"""Download Qwen3.5-35B-A3B and split into SSD-optimized format.

Memory-efficient: loads ONE tensor at a time via safetensors lazy loading.
Peak memory ~1GB (one stacked expert tensor) instead of ~5GB (whole shard).

Expert weights -> Q4 quantized per-layer binary files on SSD.
Non-expert weights -> single safetensors file (Q8 for large, fp16 for small).

Layout on SSD:
  /Volumes/SanDisk/ai-models/qwen35-a3b/
    config.json
    tokenizer.json
    tokenizer_config.json
    non_expert_weights.safetensors
    experts/
      layer_00.bin   (~433 MB each, 256 experts at Q4)
      ...
      layer_39.bin
"""

import argparse
import gc
import os
import shutil
import struct
from pathlib import Path


def _load_dotenv():
    """Load .env file from project root if it exists."""
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download, HfApi
from safetensors.numpy import save_file as np_save_file

from .config import ModelConfig
from .expert_store import HEADER_MAGIC, HEADER_SIZE, HEADER_VERSION, compute_expert_sizes
from .safetensors_reader import SafetensorsFile

MODEL_ID = "Qwen/Qwen3.5-35B-A3B"


def is_expert_weight(name: str) -> bool:
    return ".mlp.experts." in name and ".shared_expert" not in name


def parse_expert_layer(name: str) -> int | None:
    parts = name.split(".")
    try:
        idx = parts.index("layers")
        return int(parts[idx + 1])
    except (ValueError, IndexError):
        return None


def quantize_q4_mx(weight: mx.array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = weight.astype(mx.float32)
    w_q, scales, biases = mx.quantize(w, group_size=64, bits=4)
    mx.eval(w_q, scales, biases)
    return (
        np.array(w_q, copy=False),
        np.array(scales.astype(mx.float16), copy=False),
        np.array(biases.astype(mx.float16), copy=False),
    )


def quantize_q8_mx(weight: mx.array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = weight.astype(mx.float32)
    w_q, scales, biases = mx.quantize(w, group_size=64, bits=8)
    mx.eval(w_q, scales, biases)
    return (
        np.array(w_q, copy=False),
        np.array(scales.astype(mx.float16), copy=False),
        np.array(biases.astype(mx.float16), copy=False),
    )


def init_layer_files(output_dir: Path, config: ModelConfig) -> list[int]:
    experts_dir = output_dir / "experts"
    experts_dir.mkdir(parents=True, exist_ok=True)

    sizes = compute_expert_sizes(config)
    fds = []

    for layer_idx in range(config.num_hidden_layers):
        path = experts_dir / f"layer_{layer_idx:02d}.bin"
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)

        header = struct.pack(
            "<4sIIIII II II Q",
            HEADER_MAGIC, HEADER_VERSION,
            config.num_experts, sizes["group_size"], sizes["bits"], 0,
            sizes["fused_intermediate"], sizes["hidden"],
            sizes["hidden"], sizes["intermediate"],
            sizes["expert_stride"],
        )
        header = header.ljust(HEADER_SIZE, b"\x00")
        os.write(fd, header)

        total_size = HEADER_SIZE + config.num_experts * sizes["expert_stride"]
        os.ftruncate(fd, total_size)
        fds.append(fd)

    return fds


def write_expert_gate_up(fd: int, expert_idx: int, sizes: dict, weight: mx.array):
    """Quantize and write just the gate_up portion of one expert."""
    q, s, b = quantize_q4_mx(weight)
    data = q.tobytes() + s.tobytes() + b.tobytes()
    offset = HEADER_SIZE + expert_idx * sizes["expert_stride"]
    os.pwrite(fd, data, offset)


def write_expert_down(fd: int, expert_idx: int, sizes: dict, weight: mx.array):
    """Quantize and write just the down portion of one expert."""
    q, s, b = quantize_q4_mx(weight)
    data = q.tobytes() + s.tobytes() + b.tobytes()
    gate_up_total = sizes["gate_up_w_size"] + sizes["gate_up_scales_size"] + sizes["gate_up_biases_size"]
    offset = HEADER_SIZE + expert_idx * sizes["expert_stride"] + gate_up_total
    os.pwrite(fd, data, offset)


def get_shard_files(model_id: str) -> list[str]:
    api = HfApi()
    files = api.list_repo_files(model_id)
    return sorted(f for f in files if f.endswith(".safetensors") and "model" in f)


def process_shard(
    shard_path: str,
    layer_fds: list[int],
    sizes: dict,
    config: ModelConfig,
    non_expert_weights: dict[str, np.ndarray],
):
    """Process one shard using direct safetensors reader (handles bfloat16).

    For expert tensors: loads ONE expert slice at a time (~4MB) via get_tensor_slice.
    For non-expert tensors: loads one tensor at a time.
    Peak memory: ~10MB per expert, well within 16GB budget.
    """
    sf = SafetensorsFile(shard_path)

    for key in sf.keys():
        # Skip vision encoder and MTP weights entirely
        if key.startswith("model.visual") or key.startswith("mtp."):
            continue

        if is_expert_weight(key):
            _process_expert_key(key, sf, layer_fds, sizes, config)
        else:

            tensor = sf.get_tensor(key)
            mx.eval(tensor)
            clean_key = key.replace("model.language_model.", "model.")
            np_tensor = np.array(tensor.astype(mx.float16), copy=False)
            print(f"  Non-expert: {clean_key} shape={np_tensor.shape} "
                  f"({np_tensor.nbytes / 1024 / 1024:.1f} MB)")
            non_expert_weights[clean_key] = np_tensor
            del tensor

    gc.collect()


def _process_expert_key(
    key: str,
    sf: SafetensorsFile,
    layer_fds: list[int],
    sizes: dict,
    config: ModelConfig,
):
    """Process one expert tensor by loading individual expert slices.

    Instead of loading the full (256, 1024, 2048) tensor (~1GB),
    loads one (1024, 2048) slice at a time (~4MB). Much safer on 16GB.
    """
    layer_idx = parse_expert_layer(key)
    if layer_idx is None:
        return

    info = sf.get_info(key)
    n_experts = info.shape[0]
    fd = layer_fds[layer_idx]

    print(f"  Expert: {key} shape={info.shape} dtype={info.dtype_str}")

    if "gate_up_proj" in key:
        # Check if shape needs transpose: need (n_experts, fused_intermediate, hidden)
        needs_transpose = (info.shape[1] != config.moe_intermediate_size * 2)

        for eidx in range(n_experts):
            expert_w = sf.get_tensor_slice(key, eidx)
            if needs_transpose:
                expert_w = mx.transpose(expert_w, (1, 0))
            mx.eval(expert_w)
            write_expert_gate_up(fd, eidx, sizes, expert_w)
            del expert_w

            if eidx % 64 == 63 or eidx == n_experts - 1:
                print(f"    Layer {layer_idx} gate_up: {eidx+1}/{n_experts}")
                gc.collect()

    elif "down_proj" in key:
        # Check if shape needs transpose: need (n_experts, hidden, intermediate)
        needs_transpose = (info.shape[1] != config.hidden_size)

        for eidx in range(n_experts):
            expert_w = sf.get_tensor_slice(key, eidx)
            if needs_transpose:
                expert_w = mx.transpose(expert_w, (1, 0))
            mx.eval(expert_w)
            write_expert_down(fd, eidx, sizes, expert_w)
            del expert_w

            if eidx % 64 == 63 or eidx == n_experts - 1:
                print(f"    Layer {layer_idx} down: {eidx+1}/{n_experts}")
                gc.collect()


def save_non_expert_weights(output_dir: Path, weights: dict[str, np.ndarray]):
    """Quantize non-expert weights to Q8 and save as safetensors."""
    output = {}
    for name, w in weights.items():
        if w.ndim < 2 or min(w.shape) < 64:
            output[name] = w.astype(np.float16)
        else:
            w_q, scales, biases = quantize_q8_mx(mx.array(w))
            output[name] = w_q
            output[f"{name}.scales"] = scales
            output[f"{name}.biases"] = biases

    path = output_dir / "non_expert_weights.safetensors"
    np_save_file(output, str(path))
    size_mb = path.stat().st_size / 1024 / 1024
    print(f"Saved non-expert weights: {path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Qwen3.5-35B-A3B weights for SSD-backed inference"
    )
    parser.add_argument(
        "--output-dir", type=str,
        default="/Volumes/SanDisk/ai-models/qwen35-a3b",
    )
    parser.add_argument(
        "--model-id", type=str, default=MODEL_ID,
    )
    parser.add_argument(
        "--cache-dir", type=str, default=None,
        help="HF cache directory (use SSD path to avoid filling internal disk)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Model: {args.model_id}")
    print(f"Cache: {args.cache_dir or 'default (~/.cache/huggingface)'}")

    # Step 1: Config and tokenizer
    print("\n=== Step 1: Downloading config and tokenizer ===")
    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json"]:
        local = hf_hub_download(args.model_id, fname, cache_dir=args.cache_dir)
        shutil.copy2(local, output_dir / fname)
        print(f"  {fname}")

    config = ModelConfig.from_hf_config(output_dir / "config.json")
    sizes = compute_expert_sizes(config)
    print(f"  Expert stride: {sizes['expert_stride'] / 1024 / 1024:.2f} MB")
    print(f"  Total expert data: {config.num_hidden_layers * config.num_experts * sizes['expert_stride'] / 1024**3:.1f} GB")

    # Step 2: Shard listing
    print("\n=== Step 2: Listing shards ===")
    shard_files = get_shard_files(args.model_id)
    print(f"  {len(shard_files)} shards")

    # Step 3: Initialize layer files
    print("\n=== Step 3: Initializing layer files ===")
    layer_fds = init_layer_files(output_dir, config)
    print(f"  {len(layer_fds)} layer files created")

    # Step 4: Process shards one at a time
    non_expert_weights: dict[str, np.ndarray] = {}

    for i, shard_name in enumerate(shard_files):
        print(f"\n=== Step 4.{i+1}/{len(shard_files)}: {shard_name} ===")
        shard_path = hf_hub_download(
            args.model_id, shard_name, cache_dir=args.cache_dir
        )
        process_shard(shard_path, layer_fds, sizes, config, non_expert_weights)

    for fd in layer_fds:
        os.close(fd)

    # Step 5: Save non-expert weights
    print(f"\n=== Step 5: Saving non-expert weights ({len(non_expert_weights)} tensors) ===")
    save_non_expert_weights(output_dir, non_expert_weights)

    # Summary
    expert_total = sum(
        (output_dir / "experts" / f"layer_{i:02d}.bin").stat().st_size
        for i in range(config.num_hidden_layers)
    )
    non_expert_size = (output_dir / "non_expert_weights.safetensors").stat().st_size

    print(f"\n=== Done ===")
    print(f"  Expert weights:     {expert_total / 1024**3:.2f} GB")
    print(f"  Non-expert weights: {non_expert_size / 1024**2:.0f} MB")
    print(f"  Total on SSD:       {(expert_total + non_expert_size) / 1024**3:.2f} GB")
    print(f"\nRun inference with:")
    print(f"  llm-16gb --model-dir {output_dir}")


if __name__ == "__main__":
    main()
