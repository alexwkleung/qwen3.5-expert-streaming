"""Direct safetensors reader that handles bfloat16 without numpy dtype issues.

Reads tensor metadata from the safetensors header, then loads raw bytes
and converts bfloat16 -> float32 manually.
"""

import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

# safetensors dtype string -> (numpy dtype for raw bytes, element size, needs bf16 conversion)
_DTYPE_MAP = {
    "F32": (np.float32, 4, False),
    "F16": (np.float16, 2, False),
    "BF16": (np.uint16, 2, True),  # Read as uint16, convert to float32
    "I32": (np.int32, 4, False),
    "I64": (np.int64, 8, False),
    "U8": (np.uint8, 1, False),
    "I8": (np.int8, 1, False),
    "BOOL": (np.bool_, 1, False),
    "U32": (np.uint32, 4, False),
}


class TensorInfo:
    __slots__ = ("name", "dtype_str", "shape", "start", "end")

    def __init__(self, name: str, dtype_str: str, shape: list[int], start: int, end: int):
        self.name = name
        self.dtype_str = dtype_str
        self.shape = shape
        self.start = start
        self.end = end


class SafetensorsFile:
    """Lazy reader for safetensors files. Loads one tensor at a time."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            header_bytes = f.read(header_size)
        self._data_offset = 8 + header_size

        header = json.loads(header_bytes)
        self._tensors: dict[str, TensorInfo] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            self._tensors[name] = TensorInfo(
                name=name,
                dtype_str=meta["dtype"],
                shape=meta["shape"],
                start=meta["data_offsets"][0],
                end=meta["data_offsets"][1],
            )

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def get_info(self, name: str) -> TensorInfo:
        return self._tensors[name]

    def get_tensor(self, name: str) -> mx.array:
        """Load a single tensor as an MLX array, handling bfloat16."""
        info = self._tensors[name]
        np_dtype, elem_size, is_bf16 = _DTYPE_MAP[info.dtype_str]
        byte_count = info.end - info.start

        with open(self.path, "rb") as f:
            f.seek(self._data_offset + info.start)
            raw = f.read(byte_count)

        arr = np.frombuffer(raw, dtype=np_dtype).reshape(info.shape)

        if is_bf16:
            # bfloat16 -> float32: pad the 16-bit mantissa to 32-bit
            arr32 = arr.astype(np.uint32) << 16
            arr_f32 = arr32.view(np.float32)
            return mx.array(arr_f32)
        else:
            return mx.array(arr)

    def get_tensor_slice(self, name: str, idx: int) -> mx.array:
        """Load a single slice along the first dimension (for stacked expert tensors).

        Much more memory-efficient: loads ~4MB instead of ~1GB.
        """
        info = self._tensors[name]
        np_dtype, elem_size, is_bf16 = _DTYPE_MAP[info.dtype_str]

        if len(info.shape) < 2:
            raise ValueError(f"Cannot slice 1D tensor {name}")

        # Compute byte range for one slice along dim 0
        inner_shape = info.shape[1:]
        inner_elements = 1
        for s in inner_shape:
            inner_elements *= s
        slice_bytes = inner_elements * elem_size

        slice_start = info.start + idx * slice_bytes
        with open(self.path, "rb") as f:
            f.seek(self._data_offset + slice_start)
            raw = f.read(slice_bytes)

        arr = np.frombuffer(raw, dtype=np_dtype).reshape(inner_shape)

        if is_bf16:
            arr32 = arr.astype(np.uint32) << 16
            arr_f32 = arr32.view(np.float32)
            return mx.array(arr_f32)
        else:
            return mx.array(arr)
