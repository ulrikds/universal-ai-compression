"""Low-level codecs: entropy backend, bit-plane split, scalar and vector quantization."""
from __future__ import annotations

import lzma

import numpy as np

# ---------------------------------------------------------------------------
# Entropy backend: zstd (stdlib on Python 3.14+, else the `zstandard` package)
# ---------------------------------------------------------------------------
try:
    from compression import zstd as _z

    def _zc(b, level):
        return _z.compress(b, level=level)

    def _zd(b):
        return _z.decompress(b)

    HAS_ZSTD = True
except ImportError:
    try:
        import zstandard as _zs

        def _zc(b, level):
            return _zs.ZstdCompressor(level=level).compress(b)

        def _zd(b):
            return _zs.ZstdDecompressor().decompressobj().decompress(b)

        HAS_ZSTD = True
    except ImportError:
        HAS_ZSTD = False

CODEC = "z" if HAS_ZSTD else "x"  # z = zstd, x = lzma, r = stored


def compress(data, level: int) -> bytes:
    if CODEC == "z":
        return _zc(data, level)
    return lzma.compress(data, preset=min(9, max(0, level // 2)))


def decompress(data, codec: str) -> bytes:
    if codec == "r":
        return bytes(data)
    if codec == "z":
        if not HAS_ZSTD:
            raise RuntimeError("this file uses zstd: use Python 3.14+ or `pip install zstandard`")
        return _zd(data)
    if codec == "x":
        return lzma.decompress(data)
    raise ValueError(f"unknown codec: {codec}")


class Blob:
    """A segment ready to be written: (possibly compressed) bytes + codec."""

    __slots__ = ("data", "codec", "raw")

    def __init__(self, data, codec, raw):
        self.data, self.codec, self.raw = data, codec, raw


def blob(arr, level: int, try_compress: bool = True) -> Blob:
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    if try_compress and mv.nbytes >= 64:
        c = compress(mv, level)
        if len(c) < mv.nbytes * 0.995:
            return Blob(c, CODEC, mv.nbytes)
    return Blob(bytes(mv), "r", mv.nbytes)


# ---------------------------------------------------------------------------
# Bit planes (lossless): exponent | sign+mantissa
# ---------------------------------------------------------------------------
def split_planes(raw: np.ndarray, dtype: str) -> list:
    u8 = np.uint8
    if dtype == "BF16":  # s eeeeeeee mmmmmmm
        u = raw.view("<u2")
        return [((u >> 7) & 0xFF).astype(u8), (((u >> 8) & 0x80) | (u & 0x7F)).astype(u8)]
    if dtype == "F16":  # s eeeee mmmmmmmmmm
        u = raw.view("<u2")
        return [((u >> 10) & 0x1F).astype(u8),
                (((u >> 15) << 2) | ((u >> 8) & 0x3)).astype(u8),
                (u & 0xFF).astype(u8)]
    if dtype == "F32":  # s eeeeeeee m(23)
        u = raw.view("<u4")
        return [((u >> 23) & 0xFF).astype(u8),
                (((u >> 24) & 0x80) | ((u >> 16) & 0x7F)).astype(u8),
                ((u >> 8) & 0xFF).astype(u8),
                (u & 0xFF).astype(u8)]
    es = {"F64": 8}.get(dtype, 1)
    if es == 1:
        return [raw]
    return [np.ascontiguousarray(raw.reshape(-1, es).T[i]) for i in range(es)]


def merge_planes(planes: list, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        exp, sm = (p.astype(np.uint16) for p in planes)
        return (((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)).astype("<u2").view(np.uint8)
    if dtype == "F16":
        exp, hi, lo = (p.astype(np.uint16) for p in planes)
        return (((hi >> 2) << 15) | (exp << 10) | ((hi & 0x3) << 8) | lo).astype("<u2").view(np.uint8)
    if dtype == "F32":
        exp, p1, p2, p3 = (p.astype(np.uint32) for p in planes)
        u = ((p1 & 0x80) << 24) | (exp << 23) | ((p1 & 0x7F) << 16) | (p2 << 8) | p3
        return u.astype("<u4").view(np.uint8)
    if len(planes) == 1:
        return planes[0]
    return np.ascontiguousarray(np.stack(planes, axis=1)).reshape(-1)


# ---------------------------------------------------------------------------
# Shared helpers for lossy codecs
# ---------------------------------------------------------------------------
def scale_dtype(x: np.ndarray):
    """fp16 scales when the value range allows it, else fp32 (e.g. tiny deltas)."""
    m = float(np.abs(x).max()) if x.size else 0.0
    return np.float16 if 1e-2 <= m < 6e4 else np.float32


def take_outliers(x: np.ndarray, frac: float):
    """Zero the largest |x| in place and return (indices, exact values)."""
    n = x.size
    k = int(n * frac)
    if k <= 0:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    a = np.abs(x)
    thr = np.partition(a, n - k)[n - k]
    if thr <= 0:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    idx = np.flatnonzero(a >= thr)
    vals = x[idx].copy()
    x[idx] = 0.0
    return idx, vals


def code_entropy(codes: np.ndarray, k: int) -> float:
    hist = np.bincount(codes.reshape(-1), minlength=k)
    p = hist[hist > 0] / codes.size
    return float(-(p * np.log2(p)).sum())


# ---------------------------------------------------------------------------
# Scalar group quantization
# ---------------------------------------------------------------------------
def clip_grid(bits: int) -> tuple:
    if bits <= 3:
        return (1.0, 0.9, 0.8, 0.7, 0.6)
    if bits == 4:
        return (1.0, 0.95, 0.9, 0.85, 0.8)
    if bits <= 6:
        return (1.0, 0.95, 0.9)
    return (1.0,)


def quant_groups(xg: np.ndarray, bits: int, sdt=np.float16):
    """Asymmetric quantization of the rows of xg (G, g), picking per group the
    clipping ratio with the lowest error. Scales/minimums are rounded to sdt
    *before* quantizing, so the measured error is the real stored error."""
    qmax = (1 << bits) - 1
    mn, mx = xg.min(1), xg.max(1)
    best = None
    for c in clip_grid(bits):
        lo = (mn * c).astype(sdt).astype(np.float32)
        s = (mx * c - lo) / qmax
        s = np.maximum(s, 1e-7 if sdt == np.float16 else 1e-30).astype(sdt).astype(np.float32)
        q = np.clip(np.rint((xg - lo[:, None]) / s[:, None]), 0, qmax)
        err = np.square(q * s[:, None] + lo[:, None] - xg).sum(1)
        if best is None:
            best = [err, q.astype(np.uint8), s, lo]
        else:
            m = err < best[0]
            if m.any():
                best[0] = np.where(m, err, best[0])
                best[1][m] = q[m].astype(np.uint8)
                best[2] = np.where(m, s, best[2])
                best[3] = np.where(m, lo, best[3])
    err, q, s, lo = best
    return q, s, lo, err


def pack_bits(codes: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:
        return codes
    pad = (-codes.size) % 8
    if pad:
        codes = np.concatenate([codes, np.zeros(pad, np.uint8)])
    out, step = [], 1 << 22
    for i in range(0, codes.size, step):
        b = np.unpackbits(codes[i : i + step].reshape(-1, 1), axis=1, bitorder="little")[:, :bits]
        out.append(np.packbits(b.reshape(-1), bitorder="little"))
    return np.concatenate(out)


def unpack_bits(buf: np.ndarray, bits: int, n: int) -> np.ndarray:
    if bits == 8:
        return buf[:n]
    out, step = [], 1 << 22  # multiple of 8 -> whole bytes per step
    for i in range(0, n, step):
        m = min(step, n - i)
        start = i * bits // 8
        b = np.unpackbits(buf[start : start + (m * bits + 7) // 8], bitorder="little")[: m * bits]
        out.append(np.packbits(b.reshape(m, bits), axis=1, bitorder="little").reshape(-1))
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# Vector quantization (extreme mode): 4-D vectors, 256-entry codebook per
# tensor = 2 bits/weight before entropy coding. Groups of 64 weights are
# normalized by their RMS; after assignment the scale is refit by least squares.
# ---------------------------------------------------------------------------
VQ_DIM, VQ_K, VQ_GROUP = 4, 256, 64


def vq_assign(v: np.ndarray, cb: np.ndarray) -> np.ndarray:
    cn = (cb * cb).sum(1)
    out = np.empty(len(v), np.uint8)
    step = 1 << 17
    for i in range(0, len(v), step):
        d = v[i : i + step] @ cb.T
        d *= -2.0
        d += cn
        out[i : i + step] = d.argmin(1)
    return out


def vq_normalize(xg: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.mean(xg * xg, 1))
    return xg / np.maximum(s, 1e-30)[:, None]


def vq_train(xg: np.ndarray, rng, iters: int = 12) -> np.ndarray:
    v = vq_normalize(xg).reshape(-1, VQ_DIM)
    n = len(v)
    cb = v[rng.choice(n, VQ_K, replace=n < VQ_K)].copy()
    for _ in range(iters):
        a = vq_assign(v, cb)
        cnt = np.bincount(a, minlength=VQ_K)
        sums = np.stack([np.bincount(a, weights=v[:, j], minlength=VQ_K) for j in range(VQ_DIM)], 1)
        full = cnt > 0
        cb[full] = sums[full] / cnt[full, None]
        if (~full).any():
            cb[~full] = v[rng.choice(n, int((~full).sum()))]
    return cb.astype(np.float16).astype(np.float32)


def vq_encode(xg: np.ndarray, cb: np.ndarray, sdt=np.float16):
    codes = vq_assign(vq_normalize(xg).reshape(-1, VQ_DIM), cb)
    c = cb[codes].reshape(xg.shape)
    den = (c * c).sum(1)
    s = np.where(den > 0, (xg * c).sum(1) / np.maximum(den, 1e-30), 0.0)
    s = s.astype(sdt).astype(np.float32)
    err = np.square(c * s[:, None] - xg).sum(1)
    return codes, s, err


def vq_decode(codes: np.ndarray, s: np.ndarray, cb: np.ndarray) -> np.ndarray:
    return (cb[codes].reshape(len(s), VQ_GROUP) * s[:, None]).reshape(-1)
