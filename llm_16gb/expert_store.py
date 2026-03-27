"""SSD-backed expert weight store with parallel pread I/O and LRU cache.

Key design decisions:
- Use pread, NOT mmap (mmap incurs per-page fault overhead)
- LRU cache for hot experts in RAM (~1.7MB per expert at Q4)
- Pre-opened file descriptors (avoid open/close per inference step)
- Thread pool for parallel expert loading (one thread per expert)
"""

import os
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from .config import ModelConfig

HEADER_MAGIC = b"FMOE"
HEADER_VERSION = 1
HEADER_SIZE = 64


@dataclass
class ExpertData:
    gate_up_w: mx.array      # uint32, quantized weights
    gate_up_scales: mx.array  # float16
    gate_up_biases: mx.array  # float16
    down_w: mx.array          # uint32, quantized weights
    down_scales: mx.array     # float16
    down_biases: mx.array     # float16


def compute_expert_sizes(config: ModelConfig) -> dict:
    """Compute byte sizes for each component of a Q4 expert."""
    fused_intermediate = config.moe_intermediate_size * 2  # gate + up fused
    hidden = config.hidden_size
    intermediate = config.moe_intermediate_size
    group_size = 64
    bits = 4

    gate_up_w_size = fused_intermediate * (hidden * bits // 32) * 4  # uint32
    gate_up_scales_size = fused_intermediate * (hidden // group_size) * 2  # float16
    gate_up_biases_size = gate_up_scales_size

    down_w_size = hidden * (intermediate * bits // 32) * 4  # uint32
    down_scales_size = hidden * (intermediate // group_size) * 2  # float16
    down_biases_size = down_scales_size

    expert_stride = (gate_up_w_size + gate_up_scales_size + gate_up_biases_size +
                     down_w_size + down_scales_size + down_biases_size)

    return {
        "fused_intermediate": fused_intermediate,
        "hidden": hidden,
        "intermediate": intermediate,
        "group_size": group_size,
        "bits": bits,
        "gate_up_w_size": gate_up_w_size,
        "gate_up_scales_size": gate_up_scales_size,
        "gate_up_biases_size": gate_up_biases_size,
        "down_w_size": down_w_size,
        "down_scales_size": down_scales_size,
        "down_biases_size": down_biases_size,
        "expert_stride": expert_stride,
    }


def write_layer_header(fd: int, config: ModelConfig, sizes: dict):
    """Write the 64-byte header for a layer file."""
    header = struct.pack(
        "<4sIIIII II II Q",
        HEADER_MAGIC,
        HEADER_VERSION,
        config.num_experts,
        sizes["group_size"],
        sizes["bits"],
        0,  # reserved
        sizes["fused_intermediate"], sizes["hidden"],       # gate_up shape
        sizes["hidden"], sizes["intermediate"],              # down shape
        sizes["expert_stride"],
    )
    header = header.ljust(HEADER_SIZE, b"\x00")
    os.pwrite(fd, header, 0)


class ExpertStore:
    """Loads expert weights from per-layer binary files on SSD with LRU caching."""

    def __init__(
        self,
        config: ModelConfig,
        expert_dir: str | Path,
        cache_size: int = 256,
    ):
        self.config = config
        self.expert_dir = Path(expert_dir)
        self.sizes = compute_expert_sizes(config)
        self.expert_stride = self.sizes["expert_stride"]
        self._cache_size = cache_size

        # LRU cache: (layer_idx, expert_id) -> ExpertData
        self._cache: OrderedDict[tuple[int, int], ExpertData] = OrderedDict()
        self._hits = 0
        self._misses = 0

        # Pre-open file descriptors for all 40 layers
        self._fds: list[int] = []
        for layer_idx in range(config.num_hidden_layers):
            path = self.expert_dir / f"layer_{layer_idx:02d}.bin"
            fd = os.open(str(path), os.O_RDONLY)
            self._fds.append(fd)

        # Thread pool for parallel pread (one thread per expert)
        self._pool = ThreadPoolExecutor(max_workers=config.num_experts_per_tok)

        expert_mb = self.expert_stride / 1024 / 1024
        print(f"  Expert cache: {cache_size} slots ({cache_size * expert_mb:.0f} MB max)")

    def close(self):
        for fd in self._fds:
            os.close(fd)
        self._fds.clear()
        self._pool.shutdown(wait=False)
        self._cache.clear()

    def __del__(self):
        self.close()

    @property
    def cache_stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total else 0,
            "cached": len(self._cache),
            "capacity": self._cache_size,
        }

    def _read_expert(self, layer_idx: int, expert_id: int) -> bytes:
        """Read one expert's raw bytes via pread."""
        offset = HEADER_SIZE + expert_id * self.expert_stride
        fd = self._fds[layer_idx]
        return os.pread(fd, self.expert_stride, offset)

    def _parse_expert(self, raw: bytes) -> ExpertData:
        """Parse raw bytes into MLX arrays for quantized matmul."""
        s = self.sizes
        pos = 0

        # gate_up weights (uint32)
        gate_up_w_bytes = raw[pos:pos + s["gate_up_w_size"]]
        pos += s["gate_up_w_size"]
        gate_up_scales_bytes = raw[pos:pos + s["gate_up_scales_size"]]
        pos += s["gate_up_scales_size"]
        gate_up_biases_bytes = raw[pos:pos + s["gate_up_biases_size"]]
        pos += s["gate_up_biases_size"]

        # down weights (uint32)
        down_w_bytes = raw[pos:pos + s["down_w_size"]]
        pos += s["down_w_size"]
        down_scales_bytes = raw[pos:pos + s["down_scales_size"]]
        pos += s["down_scales_size"]
        down_biases_bytes = raw[pos:pos + s["down_biases_size"]]

        fused = s["fused_intermediate"]
        hidden = s["hidden"]
        intermediate = s["intermediate"]
        group_size = s["group_size"]
        bits = s["bits"]

        return ExpertData(
            gate_up_w=mx.array(np.frombuffer(gate_up_w_bytes, dtype=np.uint32).reshape(
                fused, hidden * bits // 32)),
            gate_up_scales=mx.array(np.frombuffer(gate_up_scales_bytes, dtype=np.float16).reshape(
                fused, hidden // group_size)),
            gate_up_biases=mx.array(np.frombuffer(gate_up_biases_bytes, dtype=np.float16).reshape(
                fused, hidden // group_size)),
            down_w=mx.array(np.frombuffer(down_w_bytes, dtype=np.uint32).reshape(
                hidden, intermediate * bits // 32)),
            down_scales=mx.array(np.frombuffer(down_scales_bytes, dtype=np.float16).reshape(
                hidden, intermediate // group_size)),
            down_biases=mx.array(np.frombuffer(down_biases_bytes, dtype=np.float16).reshape(
                hidden, intermediate // group_size)),
        )

    def load_experts(self, layer_idx: int, expert_ids: list[int]) -> list[ExpertData]:
        """Load multiple experts, serving from cache when possible."""
        results: list[ExpertData | None] = [None] * len(expert_ids)
        miss_indices: list[int] = []  # indices into expert_ids that need loading

        # Check cache
        for i, eid in enumerate(expert_ids):
            key = (layer_idx, eid)
            if key in self._cache:
                self._cache.move_to_end(key)
                results[i] = self._cache[key]
                self._hits += 1
            else:
                miss_indices.append(i)
                self._misses += 1

        if not miss_indices:
            return results

        # Load cache misses in parallel
        futures = [
            self._pool.submit(self._read_expert, layer_idx, expert_ids[i])
            for i in miss_indices
        ]

        for idx, future in zip(miss_indices, futures):
            expert = self._parse_expert(future.result())
            results[idx] = expert

            # Add to cache
            key = (layer_idx, expert_ids[idx])
            self._cache[key] = expert
            # Evict oldest if over capacity
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

        return results
