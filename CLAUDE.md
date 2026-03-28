# CLAUDE.md

## What This Is

MoE inference engine for Qwen3.5-35B-A3B on 16GB Apple Silicon. Expert weights (Q4) live on an external SSD, non-expert weights (Q8) in RAM. ~0.5-2.0 tok/s.

## Commands

```bash
pip install -e .                    # Install
llm-16gb --model-dir /Volumes/SanDisk/ai-models/qwen35-a3b   # CLI chat
llm-16gb-server --port 8000 --cache-size 2048                  # API server
llm-16gb-prepare --model-id Qwen/Qwen3.5-35B-A3B --output-dir <path>  # Prepare weights
```

## Critical Gotchas

- **RMSNorm uses `(1 + weight)` offset**: Qwen3.5 stores RMSNorm weights as offsets from zero. The forward is `(1 + weight) * norm(x)`, NOT `weight * norm(x)`. RMSNormGated is different — it uses direct `weight * norm(x)`. Do not unify these.
- **Expert cache size must exceed 320**: Each token loads 8 experts x 40 layers = 320 experts. A cache smaller than 320 will thrash to 0% hit rate.
- **Memory pressure is real**: On 16GB, cache sizes above ~2048 slots (~3.4GB) risk pushing into swap, which kills performance. Check `sysctl vm.swapusage` before increasing.
- **Server generation must run in a thread**: MLX inference is synchronous and will deadlock the async event loop if run directly in a FastAPI handler. Always use `run_in_executor`.

## Architecture

- 40 decoder layers: 30 GatedDeltaNet (linear attention) + 10 full softmax attention (3:1 pattern)
- 256 experts per layer, top-8 routed + 1 shared expert always active
- hidden_size=2048, moe_intermediate_size=512, head_dim=256
- GatedDeltaNet: recurrent state (B, 32, 128, 128), no KV cache needed
- Full attention: Q outputs 2x (Q + gate interleaved per-head), partial RoPE (64/256 dims), GQA (16Q/2KV)

## Key Files

- `llm_16gb/model/layers.py` — RMSNorm (offset) and RMSNormGated (direct), RoPE
- `llm_16gb/expert_store.py` — SSD I/O with LRU cache, pread, thread pool
- `llm_16gb/model/moe.py` — Router, expert forward with `mx.quantized_matmul`
- `llm_16gb/model/gated_deltanet.py` — Linear attention with numerically stable softplus
- `llm_16gb/server.py` — OpenAI-compatible API with streaming, tool calls, reasoning output

## Weight Location

Model weights expected at `/Volumes/SanDisk/ai-models/qwen35-a3b/` (external SSD).
