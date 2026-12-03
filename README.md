# qwen3.5-expert-streaming

Running Qwen3.5-35B-A3B on a 16GB M2 MacBook Air by streaming MoE expert weights from an external SSD.

> [!NOTE]
> **March 2026.** An early, rough experiment, kept as a record. It isn't maintained and the code is as I left it, debug scripts and all, so I wouldn't build on it. Inspired by [flash-moe](https://github.com/danveloper/flash-moe). Since then, projects like [colibri](https://github.com/JustVugg/colibri), along with inference engine improvements in general, have made expert streaming much more practical.

**Result:** ~0.5-2.0 tok/s generation with Q4 experts on SSD + Q8 non-expert weights in RAM. Coherent output with minimal quality loss. Not practical for daily use, but it works.

Built with [Claude](https://claude.ai): the design, implementation, debugging and this README came out of back-and-forth conversation, including the hunt for the RMSNorm weight offset bug.

## Why

Most quantized LLMs that fit in 16GB top out around 7-14B parameters. MoE models like Qwen3.5-35B-A3B are interesting because they have 35B total parameters but only activate ~3B per token, so 90%+ of the weights are idle at any given moment. The question was: can you keep the idle weights on cheap external storage and still get usable inference?

This isn't a new idea. flash-moe was the starting point, and expert offloading shows up in other projects too. This is a from-scratch version to see the tradeoffs firsthand: where the bottlenecks actually are, what cache sizes matter, and whether Q4 experts hurt quality in practice.

## The Idea

Qwen3.5-35B-A3B is a 35B parameter Mixture-of-Experts model that only activates ~3B parameters per token. Most of those 35B parameters are expert FFN weights sitting idle at any given time. This project exploits that sparsity: keep the always-needed weights (attention, norms, embeddings, shared expert, router) in RAM at Q8, and load only the 8 active experts per layer from SSD at Q4 as needed.

**Memory budget:**

- Non-expert weights (Q8): ~4GB in unified memory
- Expert LRU cache: ~1.7-3.4GB in RAM (configurable)
- OS + framework overhead: ~3GB
- Total: fits in 16GB

**Storage:** ~17GB of Q4 expert weights on an external SSD, organized as one binary file per layer with direct `pread` access.

## Architecture

### Qwen3.5-35B-A3B

This model has some interesting architectural choices:

- **40 decoder layers** in a 3:1 repeating pattern: 30 GatedDeltaNet (linear attention) + 10 full softmax attention
- **GatedDeltaNet linear attention**: Recurrent state `(B, 32, 128, 128)` with gated delta rule updates, causal depthwise conv1d, L2-normalized Q/K. No KV cache needed - state is fixed size regardless of sequence length
- **Full attention with output gate**: Q projection outputs 2x width (Q + gate interleaved per-head), partial RoPE on 64 of 256 head dims, GQA with 16 query / 2 KV heads
- **MoE**: 256 total experts, top-8 routed + 1 shared expert always active per token. Each expert is a small gated FFN (hidden=2048, intermediate=512)

### Expert Offloading Pipeline

```
Token → Attention → Router → [top-8 expert IDs] → LRU Cache check
                                                      ↓ miss
                                                   pread from SSD
                                                      ↓
                                                   Parse Q4 weights
                                                      ↓
                                            mx.quantized_matmul × 2
                                                      ↓
                                              Weighted sum + shared expert
```

- **pread, not mmap**: Direct file reads avoid per-page fault overhead
- **Thread pool**: 8 threads for parallel expert loading (one per active expert)
- **LRU cache**: Hot experts stay in RAM. At 2048 slots (~3.4GB), hit rates reach ~70%+
- **Per-layer binary files**: `layer_00.bin` through `layer_39.bin`, each containing all 256 experts contiguously. 64-byte header + expert data at predictable offsets

### Quantization

| Component                          | Bits | Group Size | Format                                                        |
| ---------------------------------- | ---- | ---------- | ------------------------------------------------------------- |
| Expert FFN weights                 | Q4   | 64         | `mx.quantized_matmul` (uint32 packed + float16 scales/biases) |
| Attention, norms, embeddings, etc. | Q8   | 64         | `nn.QuantizedLinear`                                          |
| Embedding table                    | Q8   | 64         | `nn.QuantizedEmbedding`                                       |

## Performance

Measured on an M2 MacBook Air (16GB, 8-core GPU) with a SanDisk Extreme external SSD over USB-C (~500MB/s):

| Metric                  | Value                                       |
| ----------------------- | ------------------------------------------- |
| Prompt processing       | ~2 tok/s (single-token recurrent mode)      |
| Generation              | ~0.5-2.0 tok/s (varies with cache hit rate) |
| Expert cache hit rate   | ~70% at 2048 slots, ~89% at 4096 slots      |
| Expert size (Q4)        | ~1.7MB each                                 |
| Non-expert weights (Q8) | ~4GB total                                  |
| Total SSD storage       | ~17GB                                       |

The bottleneck at this point is split between SSD I/O for cache misses and sequential compute through 40 layers (320 expert loads per token).

## Lessons Learned

### What Worked

1. **MoE sparsity is real**: Only 8 of 256 experts activate per token. The working set is small enough to cache effectively.
2. **Q4 experts with Q8 non-experts**: Quality is surprisingly good. The model produces coherent multi-step reasoning with `<think>` blocks. Verified against PyTorch reference at cos_sim > 0.999 per layer.
3. **pread with thread pool**: Simple and effective. OS page cache provides a second layer of caching for free.
4. **LRU cache matters a lot**: 256 slots (smaller than one token's 320 expert loads) = 0% hit rate (total thrash). 2048 slots = 71% hit rate. The cache size must exceed the per-token expert load count.

### What Bit Us

1. **RMSNorm weight offset**: Qwen3.5 uses `(1 + weight) * norm(x)`, not `weight * norm(x)`. The stored weights are small offsets (~0.028) from zero. Using them directly caused ~35x attenuation at every norm layer, producing complete gibberish. RMSNormGated (used in GatedDeltaNet) uses the standard convention. This was the root cause of long debugging.

2. **Cache thrashing**: The naive cache size of 256 was smaller than the 320 expert loads per token (8 experts x 40 layers), causing 0% hit rate. Every token evicted the entire cache.

3. **Blocking the event loop**: Running synchronous MLX inference inside async FastAPI handlers deadlocked the server. Fixed by running generation in a thread pool with `run_in_executor`.

4. **Memory pressure**: A 4096-slot cache (6.8GB) pushed the system into 13.6GB of swap, making everything slower than a smaller cache. The sweet spot is constrained by actual free RAM, not theoretical capacity.

### What Could Be Better

- **Chunked prefill**: Processing the prompt one token at a time is painfully slow. A chunked algorithm for GatedDeltaNet could process 64-256 tokens per step.
- **Expert prefetching**: Run the router for the next MoE layer while the current one computes, start SSD reads before they're needed.
- **Speculative decoding**: Use a small draft model in RAM to predict multiple tokens, verify with the full model.
- **Custom Metal kernels**: Fused operations for the many small matmuls could reduce GPU dispatch overhead.

## Setup

### Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4+, 16GB+)
- External SSD with ~20GB free space
- Python 3.11+
- Access to `Qwen/Qwen3.5-35B-A3B` on HuggingFace

### Install

```bash
git clone https://github.com/alexwkleung/qwen3.5-expert-streaming.git
cd qwen3.5-expert-streaming
pip install -e .
```

The package and commands still use the original `llm-16gb` name.

### Prepare Weights

Download the model, quantize experts to Q4 and non-expert weights to Q8, and organize on SSD:

```bash
llm-16gb-prepare \
  --model-id Qwen/Qwen3.5-35B-A3B \
  --output-dir /Volumes/YourSSD/ai-models/qwen35-a3b
```

This creates:

```
/Volumes/YourSSD/ai-models/qwen35-a3b/
├── config.json                    # Model config (copied from HF)
├── tokenizer.json                 # Tokenizer (copied from HF)
├── tokenizer_config.json          # Tokenizer config (copied from HF)
├── non_expert_weights.safetensors # Q8 attention/norms/embeddings (~4GB)
└── experts/                       # Q4 expert weights (~17GB)
    ├── layer_00.bin
    ├── layer_01.bin
    ├── ...
    └── layer_39.bin
```

### Run (CLI)

```bash
llm-16gb --model-dir /Volumes/YourSSD/ai-models/qwen35-a3b
```

Options: `--temperature 0.7`, `--top-p 0.9`, `--top-k 40`, `--max-tokens 512`, `--cache-size 2048`

### Run (API Server)

```bash
llm-16gb-server \
  --model-dir /Volumes/YourSSD/ai-models/qwen35-a3b \
  --port 8000 \
  --cache-size 2048
```

OpenAI-compatible API at `http://127.0.0.1:8000/v1`:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-35b-a3b","messages":[{"role":"user","content":"Hello!"}]}'
```

Supports:

- `/v1/chat/completions` - Chat completions (streaming + non-streaming)
- `/v1/models` - Model list
- `/v1/cache/stats` - Expert cache hit rate
- Streaming with `reasoning_content` for thinking preview
- Tool calling (Qwen3.5 native format, mapped to OpenAI format)

## Project Structure

```
llm_16gb/
├── cli.py                 # Interactive CLI entry point
├── server.py              # OpenAI-compatible API server
├── config.py              # Model configuration
├── cache.py               # Hybrid cache (recurrent + KV)
├── expert_store.py        # SSD I/O with LRU cache
├── generate.py            # Token generation + sampling
├── tokenizer.py           # Chat template + tool formatting
├── prepare_weights.py     # HF → SSD weight conversion
├── safetensors_reader.py  # BF16 safetensors reader
└── model/
    ├── qwen35.py           # Top-level model
    ├── decoder.py          # Decoder layer
    ├── attention.py        # Full softmax attention
    ├── gated_deltanet.py   # GatedDeltaNet linear attention
    ├── moe.py              # MoE with SSD expert loading
    └── layers.py           # RMSNorm, RoPE, etc.
```

## References

- [Qwen3.5 Technical Report](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- [GatedDeltaNet: Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [MLX Framework](https://github.com/ml-explore/mlx)
- [flash-moe](https://github.com/danveloper/flash-moe) - Inspiration for pread-based expert loading
- HF Transformers `Qwen3_5Moe` implementation (`transformers==5.4.0`)
