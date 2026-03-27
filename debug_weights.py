#!/usr/bin/env python3
"""Diagnostic: compare safetensors weight names against model parameter paths.

Finds weights that are silently dropped by strict=False loading.
"""

import argparse
import sys
from pathlib import Path
from unittest.mock import MagicMock

from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser(description="Debug weight mapping mismatches")
    parser.add_argument(
        "--weights",
        type=str,
        default="/Volumes/SanDisk/ai-models/qwen35-a3b/non_expert_weights.safetensors",
        help="Path to non_expert_weights.safetensors",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.json (default: same dir as weights)",
    )
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"ERROR: Weights file not found: {weights_path}")
        sys.exit(1)

    config_path = args.config
    if config_path is None:
        config_path = weights_path.parent / "config.json"
    config_path = Path(config_path)

    # ---- Step 1: List all weight names in the safetensors file ----
    print(f"Reading safetensors: {weights_path}")
    st_keys = []
    with safe_open(str(weights_path), framework="numpy") as f:
        st_keys = list(f.keys())
    print(f"  Found {len(st_keys)} keys in safetensors\n")

    # ---- Step 2: Build model without loading weights ----
    # We need a mock ExpertStore to avoid opening expert files from disk
    from llm_16gb.config import ModelConfig

    if config_path.exists():
        print(f"Loading config from {config_path}")
        config = ModelConfig.from_hf_config(config_path)
    else:
        print(f"Config not found at {config_path}, using defaults")
        config = ModelConfig()

    # Mock the ExpertStore so we don't need the actual expert files on disk
    mock_expert_store = MagicMock()

    from llm_16gb.model.qwen35 import Qwen35MoE

    print("Building model (no weights loaded)...")
    model = Qwen35MoE(config, mock_expert_store)

    # ---- Step 3: Quantize model (to match what load_non_expert_weights does) ----
    from llm_16gb.cli import _quantize_model

    _quantize_model(model)
    print("Model quantized (Q8, group_size=64)\n")

    # ---- Step 4: Get all model parameter paths ----
    model_params = set()
    for name, _ in model.parameters().items():
        # model.parameters() returns a nested dict; we need to flatten it
        pass

    # Use the tree_flatten utility to get flat parameter names
    import mlx.utils

    flat_params = dict(mlx.utils.tree_flatten(model.parameters()))
    model_params = set(flat_params.keys())
    print(f"Model has {len(model_params)} parameters\n")

    # ---- Step 5: Map each safetensors name through _map_hf_name ----
    from llm_16gb.cli import _map_hf_name

    # Reproduce the same logic as load_non_expert_weights:
    # - Skip .scales and .biases keys (they are loaded alongside their parent)
    # - For quantized weights (those with a .scales companion), generate
    #   base.weight, base.scales, base.biases
    # - For non-quantized weights, just use the mapped name directly

    mapped_names = {}  # mapped_name -> original safetensors key(s)
    generated_param_names = set()  # all param names we'd actually load

    for key in st_keys:
        if key.endswith(".scales") or key.endswith(".biases"):
            continue

        mapped = _map_hf_name(key)
        if mapped is None:
            print(f"  WARNING: _map_hf_name returned None for: {key}")
            continue

        mapped_names[mapped] = key

        # Check if this key has quantized companions
        scales_key = f"{key}.scales"
        has_scales = scales_key in st_keys

        if has_scales:
            # Quantized: generates base.weight, base.scales, base.biases
            if mapped.endswith(".weight"):
                base = mapped[: -len(".weight")]
            else:
                base = mapped
            generated_param_names.add(f"{base}.weight")
            generated_param_names.add(f"{base}.scales")
            generated_param_names.add(f"{base}.biases")
        else:
            generated_param_names.add(mapped)

    print(f"Safetensors has {len(mapped_names)} primary weight keys (excluding .scales/.biases)")
    print(f"After expansion (quantized -> weight/scales/biases), {len(generated_param_names)} param names generated\n")

    # ---- Step 6: Compare ----
    # Weights in file that don't match any model parameter
    file_only = generated_param_names - model_params
    # Model parameters that have no corresponding weight
    model_only = model_params - generated_param_names

    # Filter out parameters we expect to be missing (e.g. rope_freqs is precomputed, not loaded)
    expected_missing = set()
    for p in model_only:
        if "rope_freqs" in p:
            expected_missing.add(p)

    model_only_unexpected = model_only - expected_missing

    print("=" * 80)
    print("RESULTS")
    print("=" * 80)

    if file_only:
        print(f"\n*** DROPPED WEIGHTS: {len(file_only)} weight(s) in file but NO matching model parameter ***")
        print("    These are silently ignored by strict=False!")
        for name in sorted(file_only):
            orig = None
            # Find original safetensors key
            for mapped, orig_key in mapped_names.items():
                if name.startswith(mapped.replace(".weight", "")):
                    orig = orig_key
                    break
            suffix = f"  (from: {orig})" if orig else ""
            print(f"    {name}{suffix}")
    else:
        print("\nNo dropped weights (all file weights match a model parameter).")

    if model_only_unexpected:
        print(f"\n*** MISSING WEIGHTS: {len(model_only_unexpected)} model parameter(s) with NO weight in file ***")
        print("    These stay at their initial (random/zero) values!")
        for name in sorted(model_only_unexpected):
            # Show shape for context
            shape = flat_params[name].shape if name in flat_params else "?"
            print(f"    {name}  shape={shape}")
    else:
        print("\nNo missing weights (all model parameters have a corresponding weight).")

    if expected_missing:
        print(f"\n(Expected missing - precomputed, not loaded: {len(expected_missing)})")
        for name in sorted(expected_missing):
            print(f"    {name}")

    # ---- Step 7: Detailed mapping table (optional, for deep debugging) ----
    print("\n" + "=" * 80)
    print("FULL MAPPING TABLE (safetensors key -> mapped name -> in model?)")
    print("=" * 80)
    for key in sorted(st_keys):
        if key.endswith(".scales") or key.endswith(".biases"):
            continue
        mapped = _map_hf_name(key)

        scales_key = f"{key}.scales"
        is_quantized = scales_key in st_keys

        if is_quantized:
            if mapped and mapped.endswith(".weight"):
                base = mapped[: -len(".weight")]
            else:
                base = mapped
            w_in = f"{base}.weight" in model_params
            s_in = f"{base}.scales" in model_params
            b_in = f"{base}.biases" in model_params
            status = "OK" if (w_in and s_in and b_in) else "MISMATCH"
            if not w_in:
                status += " (no .weight)"
            if not s_in:
                status += " (no .scales)"
            if not b_in:
                status += " (no .biases)"
        else:
            in_model = mapped in model_params if mapped else False
            status = "OK" if in_model else "MISMATCH"

        marker = "  " if status == "OK" else ">>"
        print(f"  {marker} {key}")
        print(f"       -> {mapped}  [quantized={is_quantized}] [{status}]")

    # Summary
    print("\n" + "=" * 80)
    total_issues = len(file_only) + len(model_only_unexpected)
    if total_issues == 0:
        print("SUMMARY: All weights map correctly. No mismatches found.")
    else:
        print(f"SUMMARY: {total_issues} issue(s) found!")
        print(f"  - {len(file_only)} weight(s) in file with no model parameter (DROPPED)")
        print(f"  - {len(model_only_unexpected)} model parameter(s) with no weight (UNINITIALIZED)")
    print("=" * 80)

    return 1 if total_issues > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
