"""Model file readers (safetensors and GGUF) and float conversions.

A model file is seen as: a *prefix* (header bytes, kept verbatim) followed by
*regions*, one per tensor, each spanning from the tensor's offset to the next
tensor (so alignment padding is covered too). Rebuilding a file is just writing
the prefix and then every region in order.
"""
from __future__ import annotations

import gc
import json
import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FLOAT_ES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
MODEL_SUFFIXES = (".safetensors", ".gguf")


@dataclass
class Region:
    name: str
    dtype: str  # F32/F16/BF16/F64, or opaque (e.g. GGML_12 = Q4_K)
    shape: tuple
    offset: int  # absolute offset in the file
    length: int  # bytes until the next tensor (or EOF)
    nbytes: int  # bytes of the tensor itself (<= length; the rest is padding)

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def is_float(self) -> bool:
        return self.dtype in FLOAT_ES and self.nbytes == self.numel * FLOAT_ES[self.dtype]


@dataclass
class ModelFile:
    path: Path
    fmt: str
    size: int
    mm: mmap.mmap
    prefix_len: int
    regions: list = field(default_factory=list)
    fh: object = None

    def close(self):
        close_mmap(self.mm, self.fh)

    def raw(self, offset: int, n: int) -> np.ndarray:
        return np.frombuffer(self.mm, dtype=np.uint8, count=n, offset=offset)


def close_mmap(mm, fh):
    """Release a memory map and its file. On Windows an open map locks the file,
    so this must run before the file can be moved or deleted."""
    try:
        mm.close()
    except BufferError:  # numpy views still alive: collect them and retry
        gc.collect()
        try:
            mm.close()
        except BufferError:
            pass
    if fh is not None:
        fh.close()


def close_all(objs):
    gc.collect()
    seen = set()
    for o in objs:
        if id(o) not in seen:
            seen.add(id(o))
            o.close()


def _finish_regions(items, size):
    """items: [(name, dtype, shape, abs_offset, nbytes|None)] -> contiguous regions."""
    items.sort(key=lambda t: t[3])
    regions = []
    for i, (name, dt, shape, off, nb) in enumerate(items):
        end = items[i + 1][3] if i + 1 < len(items) else size
        if nb is None or nb > end - off:
            nb = end - off
        regions.append(Region(name, dt, tuple(shape), off, end - off, nb))
    return regions


def _open_safetensors(path, mm, size):
    (n,) = struct.unpack_from("<Q", mm, 0)
    if n <= 0 or n > size - 8:
        raise ValueError(f"{path}: not a safetensors or GGUF file")
    header = json.loads(bytes(mm[8 : 8 + n]))
    header.pop("__metadata__", None)
    base = 8 + n
    items = []
    for name, info in header.items():
        s, e = info["data_offsets"]
        items.append((name, info["dtype"], info["shape"], base + s, e - s))
    regions = _finish_regions(items, size)
    return ModelFile(Path(path), "safetensors", size, mm, regions[0].offset if regions else size, regions)


_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
                7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_GGML_FLOAT = {0: "F32", 1: "F16", 30: "BF16", 28: "F64"}


def _open_gguf(path, mm, size):
    pos = 4

    def rd(fmt):
        nonlocal pos
        (v,) = struct.unpack_from(fmt, mm, pos)
        pos += struct.calcsize(fmt)
        return v

    def rstr():
        nonlocal pos
        n = rd("<Q")
        s = bytes(mm[pos : pos + n]).decode("utf-8", "replace")
        pos += n
        return s

    def rval(t):
        nonlocal pos
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("<I"), rd("<Q")
            if et in _GGUF_SCALAR:
                pos += n * struct.calcsize(_GGUF_SCALAR[et])
            else:
                for _ in range(n):
                    rval(et)
            return None
        return rd(_GGUF_SCALAR[t])

    version = rd("<I")
    if version < 2:
        raise ValueError(f"GGUF version {version} is not supported")
    n_tensors, n_kv = rd("<Q"), rd("<Q")
    alignment = 32
    for _ in range(n_kv):
        key = rstr()
        val = rval(rd("<I"))
        if key == "general.alignment" and isinstance(val, int):
            alignment = val
    infos = []
    for _ in range(n_tensors):
        name = rstr()
        dims = [rd("<Q") for _ in range(rd("<I"))]
        t = rd("<I")
        infos.append((name, dims, t, rd("<Q")))
    data_start = (pos + alignment - 1) // alignment * alignment
    items = []
    for name, dims, t, off in infos:
        shape = tuple(reversed(dims))  # ne[0] is the innermost dimension
        if t in _GGML_FLOAT:
            dt = _GGML_FLOAT[t]
            nb = int(np.prod(shape, dtype=np.int64)) * FLOAT_ES[dt]
        else:
            dt, nb = f"GGML_{t}", None
        items.append((name, dt, shape, data_start + off, nb))
    regions = _finish_regions(items, size)
    return ModelFile(Path(path), "gguf", size, mm, regions[0].offset if regions else size, regions)


def open_model(path) -> ModelFile:
    f = open(path, "rb")
    size = os.fstat(f.fileno()).st_size
    if size < 16:
        raise ValueError(f"{path}: file too small")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        m = _open_gguf(path, mm, size) if mm[:4] == b"GGUF" else _open_safetensors(path, mm, size)
    except BaseException:
        close_mmap(mm, f)
        raise
    m.fh = f
    return m


def find_models(paths) -> list:
    """Expand files/directories into a sorted list of model files."""
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix in MODEL_SUFFIXES)
        else:
            out.append(p)
    return out


def elem_view(raw: np.ndarray, dtype: str) -> np.ndarray:
    return raw.view({"BF16": "<u2", "F16": "<f2", "F32": "<f4", "F64": "<f8"}[dtype])


def to_f32(raw: np.ndarray, dtype: str) -> np.ndarray:
    """bytes -> float32 (always a new, writable array)."""
    if dtype == "BF16":
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return raw.view("<f2").astype(np.float32)
    if dtype == "F32":
        return raw.view("<f4").astype(np.float32, copy=True)
    if dtype == "F64":
        return raw.view("<f8").astype(np.float32)
    raise ValueError(dtype)


def elems_to_f32(ev: np.ndarray, dtype: str) -> np.ndarray:
    """Element view (from elem_view) -> float32."""
    if dtype == "BF16":
        return (ev.astype(np.uint32) << 16).view(np.float32)
    return ev.astype(np.float32)


def from_f32(x: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":  # round to nearest even
        u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")
    return x.astype({"F16": "<f2", "F32": "<f4", "F64": "<f8"}[dtype])
