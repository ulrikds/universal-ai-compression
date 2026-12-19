""".zia container and the compress / decompress / verify / inspect operations.

Layout of a .zia file:

    MAGIC (8 bytes) | segments ... | footer (zlib JSON) | u64 footer length | MAGIC

Every segment is described in the footer as [offset, length, raw_length, codec].
The footer keeps the original header bytes ("prefix") and, per tensor, how it
was encoded. Chunks are encoded/decoded in parallel threads but written in order.
"""
from __future__ import annotations

import json
import mmap
import os
import shutil
import struct
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from . import __version__
from . import codecs as C
from .formats import FLOAT_ES, close_all, close_mmap, find_models, from_f32, open_model, to_f32
from .planner import Config, allocate, analyze, build_items, format_plan

MAGIC = b"ZIA\x00\x01\x00\x00\x00"
EXT = ".zia"
CHUNK = 1 << 23  # elements per chunk
RAW_CHUNK = 64 << 20  # bytes per chunk for opaque data


class Cancelled(Exception):
    pass


class ZiaError(Exception):
    pass


# ---------------------------------------------------------------------------
# Container I/O
# ---------------------------------------------------------------------------
class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.f.write(MAGIC)
        self.pos = len(MAGIC)

    def write(self, b: C.Blob) -> list:
        self.f.write(b.data)
        seg = [self.pos, len(b.data), b.raw, b.codec]
        self.pos += len(b.data)
        return seg

    def tree(self, obj):
        """Write every Blob inside obj, replacing it by its segment descriptor."""
        if isinstance(obj, C.Blob):
            return self.write(obj)
        if isinstance(obj, dict):
            return {k: self.tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.tree(v) for v in obj]
        return obj

    def close(self, footer: dict):
        data = zlib.compress(json.dumps(footer, separators=(",", ":")).encode(), 9)
        self.f.write(data)
        self.f.write(struct.pack("<Q", len(data)))
        self.f.write(MAGIC)
        self.f.close()


class Reader:
    def __init__(self, path):
        self.path = Path(path)
        self.f = open(path, "rb")
        self.size = os.fstat(self.f.fileno()).st_size
        if self.size < 24:
            self.f.close()
            raise ZiaError(f"{path}: not a .zia file")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.mm[:8] != MAGIC or self.mm[-8:] != MAGIC:
            close_mmap(self.mm, self.f)
            raise ZiaError(f"{path}: not a .zia file (or truncated)")
        (n,) = struct.unpack_from("<Q", self.mm, self.size - 16)
        self.footer = json.loads(zlib.decompress(self.mm[self.size - 16 - n : self.size - 16]))

    def close(self):
        close_mmap(self.mm, self.f)

    def get(self, seg) -> np.ndarray:
        o, n, _, codec = seg
        return np.frombuffer(bytearray(C.decompress(self.mm[o : o + n], codec)), dtype=np.uint8)


def seg_bytes(obj) -> int:
    if isinstance(obj, list) and len(obj) == 4 and isinstance(obj[0], int) and isinstance(obj[3], str):
        return obj[1]
    if isinstance(obj, list):
        return sum(seg_bytes(v) for v in obj)
    if isinstance(obj, dict):
        return sum(seg_bytes(v) for v in obj.values())
    return 0


def _pipeline(jobs, workers, consume, cancel):
    """Run (fn, *ctx) jobs in a thread pool, consuming results in order."""
    with ThreadPoolExecutor(workers) as ex:
        window = deque()
        try:
            for fn, *ctx in jobs:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                window.append((ex.submit(fn), ctx))
                if len(window) >= workers + 2:
                    fut, c = window.popleft()
                    consume(fut.result(), *c)
            while window:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                fut, c = window.popleft()
                consume(fut.result(), *c)
        except BaseException:
            for fut, _ in window:
                fut.cancel()
            raise


def _workers(cfg_workers=0):
    return cfg_workers or max(1, min(os.cpu_count() or 1, 16))


# ---------------------------------------------------------------------------
# Chunk encoders (run in worker threads; return dicts that may contain Blobs)
# ---------------------------------------------------------------------------
def _xor_base(data, base, off, n):
    return data ^ base[0].raw(base[1].offset + off, n) if base else data


def _enc_raw(m, r, o, n, base, level):
    data = m.raw(r.offset + o, n)
    crc = zlib.crc32(data)
    return {"o": o, "c": crc, "d": C.blob(_xor_base(data, base, o, n), level)}


def _enc_split(m, r, e0, n, base, level):
    es = FLOAT_ES[r.dtype]
    data = m.raw(r.offset + e0 * es, n * es)
    crc = zlib.crc32(data)
    planes = C.split_planes(_xor_base(data, base, e0 * es, n * es), r.dtype)
    return {"o": e0, "c": crc, "p": [C.blob(p, level) for p in planes]}


def _load_f32(m, r, e0, n, base):
    es = FLOAT_ES[r.dtype]
    x = to_f32(m.raw(r.offset + e0 * es, n * es), r.dtype)
    if base:
        x -= to_f32(base[0].raw(base[1].offset + e0 * es, n * es), r.dtype)
    return x


def _outlier_blobs(ch, idx, vals, level):
    if idx.size:
        ch["oi"] = C.blob(np.diff(idx, prepend=0).astype("<u4"), level)
        ch["ov"] = C.blob(vals.astype("<f4"), level)
    return ch


def _enc_q(m, r, e0, n, base, cfg, bits):
    g = cfg.group
    x = _load_f32(m, r, e0, n, base)
    idx, vals = C.take_outliers(x, cfg.outliers)
    if n % g:
        x = np.concatenate([x, np.zeros((-n) % g, np.float32)])
    xg = x.reshape(-1, g)
    sdt = C.scale_dtype(xg)
    q, s, lo, _ = C.quant_groups(xg, bits, sdt)
    q = q.reshape(-1)
    zc = C.compress(q, cfg.level)  # bell-shaped codes: entropy < nominal bits
    packed = C.pack_bits(q, bits)
    if len(zc) < packed.nbytes:
        codes, cf = C.Blob(zc, C.CODEC, q.nbytes), "u8"
    else:
        codes, cf = C.Blob(packed.tobytes(), "r", packed.nbytes), "packed"
    ch = {"o": e0, "n": n, "codes": codes, "cf": cf, "sdt": np.dtype(sdt).str,
          "s": C.blob(s.astype(sdt), cfg.level), "lo": C.blob(lo.astype(sdt), cfg.level)}
    return _outlier_blobs(ch, idx, vals, cfg.level)


def _enc_vq(m, r, e0, n, base, cfg, cb):
    g = C.VQ_GROUP
    x = _load_f32(m, r, e0, n, base)
    idx, vals = C.take_outliers(x, cfg.outliers)
    if n % g:
        x = np.concatenate([x, np.zeros((-n) % g, np.float32)])
    xg = x.reshape(-1, g)
    sdt = C.scale_dtype(xg)
    codes, s, _ = C.vq_encode(xg, cb, sdt)
    ch = {"o": e0, "n": n, "codes": C.blob(codes, cfg.level), "sdt": np.dtype(sdt).str,
          "s": C.blob(s.astype(sdt), cfg.level)}
    return _outlier_blobs(ch, idx, vals, cfg.level)


# ---------------------------------------------------------------------------
# Chunk decoder
# ---------------------------------------------------------------------------
def _dec_chunk(a: Reader, ent: dict, ch: dict, base) -> np.ndarray:
    mode, dt = ent["mode"], ent["dtype"]
    if mode in ("raw", "split"):
        if mode == "raw":
            data, off = a.get(ch["d"]), ch["o"]
        else:
            data, off = C.merge_planes([a.get(s) for s in ch["p"]], dt), ch["o"] * FLOAT_ES[dt]
        if base:
            data = data ^ base[0].raw(base[1].offset + off, data.size)
        if zlib.crc32(data) != ch["c"]:
            raise ZiaError(f"checksum mismatch in {ent['name']} (corrupted file or wrong base model)")
        return data
    n = ch["n"]
    s = a.get(ch["s"]).view(ch["sdt"]).astype(np.float32)
    if mode == "q":
        b, g = ent["bits"], ent["group"]
        total = n + (-n) % g
        buf = a.get(ch["codes"])
        q = buf[:total] if ch["cf"] == "u8" else C.unpack_bits(buf, b, total)
        lo = a.get(ch["lo"]).view(ch["sdt"]).astype(np.float32)
        x = (q.reshape(-1, g).astype(np.float32) * s[:, None] + lo[:, None]).reshape(-1)[:n]
    else:  # vq
        cb = ent["_cb"]
        x = C.vq_decode(a.get(ch["codes"]), s, cb)[:n]
    if "oi" in ch:
        x[np.cumsum(a.get(ch["oi"]).view("<u4").astype(np.int64))] = a.get(ch["ov"]).view("<f4")
    if base:
        es = FLOAT_ES[dt]
        x += to_f32(base[0].raw(base[1].offset + ch["o"] * es, n * es), dt)
    return from_f32(x, dt).view(np.uint8)


# ---------------------------------------------------------------------------
# Base model (delta mode)
# ---------------------------------------------------------------------------
def base_index(base_path) -> dict:
    idx = {}
    for p in find_models([base_path]):
        m = open_model(p)
        for r in m.regions:
            idx.setdefault(r.name, (m, r))
    if not idx:
        raise ZiaError(f"no model found at base path {base_path}")
    return idx


def _base_crc(base) -> int:
    return zlib.crc32(base[0].raw(base[1].offset, base[1].nbytes))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def fmt_size(n) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n} B" if u == "B" else f"{n:.2f} {u}"
        n /= 1024


def _noop(*a, **k):
    pass


def plan(inputs, cfg: Config, base=None, log=print, progress=_noop, cancel=None, _keep_open=False):
    """Open the models, analyze and allocate. Returns (models, items); with
    _keep_open the files stay mapped and a list of opened files is returned too."""
    paths = find_models(inputs)
    if not paths:
        raise ZiaError("no .safetensors / .gguf model found")
    opened = []
    try:
        models, items = _plan(paths, opened, cfg, base, log, progress, cancel)
    except BaseException:
        close_all(opened)
        raise
    if _keep_open:
        return models, items, opened
    close_all(opened)
    return models, items


def _plan(paths, opened, cfg, base, log, progress, cancel):
    models = []
    for p in paths:
        models.append(open_model(p))
        opened.append(models[-1])
    bidx = base_index(base) if base else None
    if bidx:
        opened += [m for m, _ in bidx.values()]
    items = build_items(models, cfg, bidx)
    qs = [it for it in items if it.mode == "q"]
    mode = "lossless" if cfg.lossless else f"target {cfg.bits or cfg.bpw} bits/weight"
    log(f"{len(models)} file(s), {len(items)} tensors, {len(qs)} quantizable ({mode})")
    if qs:
        t0 = time.time()
        for i, it in enumerate(qs):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            analyze(it, models, cfg)
            progress(i + 1, len(qs), "analyzing")
        log(f"analysis: {time.time() - t0:.1f}s")
        allocate(items, cfg, log)
    log(format_plan(items, cfg))
    return models, items


def compress(inputs, output=None, cfg: Config | None = None, base=None, preset="custom",
             log=print, progress=_noop, cancel=None) -> list:
    """Compress model file(s) into .zia. Returns [(source, dest, in_size, out_size)]."""
    cfg = cfg or Config()
    if cfg.group % 8 or CHUNK % cfg.group:
        raise ZiaError("group size must be a multiple of 8 that divides 8M (e.g. 32, 64, 128, 256)")
    models, items, opened = plan(inputs, cfg, base, log, progress, cancel, _keep_open=True)
    try:
        return _compress(inputs, output, cfg, base, preset, log, progress, cancel, models, items)
    finally:
        close_all(opened)


def _compress(inputs, output, cfg, base, preset, log, progress, cancel, models, items):
    workers = _workers(cfg.workers)
    multi = len(models) > 1 or any(Path(p).is_dir() for p in inputs)
    if multi:
        src_dir = models[0].path.parent
        out = Path(output) if output else src_dir.with_name(src_dir.name + "-zia")
        out.mkdir(parents=True, exist_ok=True)
        targets = [out / (m.path.name + EXT) for m in models]
    else:
        targets = [Path(output) if output else models[0].path.with_name(models[0].path.name + EXT)]

    total = sum(m.size for m in models)
    done = [0]
    results = []
    for mi, (m, dst) in enumerate(zip(models, targets)):
        t0 = time.time()
        w = Writer(dst)
        try:
            footer = {"v": 1, "tool": f"zia {__version__}", "format": m.fmt, "source": m.path.name,
                      "size": m.size, "preset": preset, "lossless": True,
                      "prefix": w.write(C.blob(m.raw(0, m.prefix_len), cfg.level)),
                      "prefix_crc": zlib.crc32(m.raw(0, m.prefix_len)),
                      "base": None, "regions": []}
            done[0] += m.prefix_len
            if base:
                footer["base"] = {"path_hint": Path(base).name}

            def jobs():
                for it in (x for x in items if x.model == mi):
                    r = it.region
                    ent = {"name": r.name, "dtype": r.dtype, "shape": list(r.shape), "len": r.length,
                           "nbytes": r.nbytes, "role": it.role, "mode": it.mode, "chunks": []}
                    if it.base:
                        ent["delta"] = True
                        ent["bc"] = _base_crc(it.base)
                    footer["regions"].append(ent)
                    if it.mode == "raw":
                        for o in range(0, r.length if not it.base else r.nbytes, RAW_CHUNK):
                            n = min(RAW_CHUNK, (r.length if not it.base else r.nbytes) - o)
                            yield partial(_enc_raw, m, r, o, n, it.base, cfg.level), ent, n
                    elif it.mode == "split":
                        for e0 in range(0, r.numel, CHUNK):
                            n = min(CHUNK, r.numel - e0)
                            yield partial(_enc_split, m, r, e0, n, it.base, cfg.level), ent, n * FLOAT_ES[r.dtype]
                    else:
                        footer["lossless"] = False
                        opt = it.choice
                        if opt.key == "vq":
                            ent["mode"] = "vq"
                            ent["cb"] = w.write(C.blob(opt.cb.astype("<f2"), cfg.level))
                            fn = partial(_enc_vq, cfg=cfg, cb=opt.cb)
                        else:
                            ent.update(bits=int(opt.key[1:]), group=cfg.group)
                            fn = partial(_enc_q, cfg=cfg, bits=ent["bits"])
                        ent["est_err"] = round(opt.err, 7)
                        for e0 in range(0, r.numel, CHUNK):
                            n = min(CHUNK, r.numel - e0)
                            yield partial(fn, m, r, e0, n, it.base), ent, n * FLOAT_ES[r.dtype]
                    consumed = r.nbytes if (it.mode != "raw" or it.base) else r.length
                    if r.length > consumed:
                        ent["tail"] = w.write(C.blob(m.raw(r.offset + consumed, r.length - consumed), cfg.level))
                        done[0] += r.length - consumed

            def consume(res, ent, nb):
                ent["chunks"].append(w.tree(res))
                done[0] += nb
                progress(done[0], total, f"compressing {m.path.name}")

            _pipeline(jobs(), workers, consume, cancel)
            w.close(footer)
        except BaseException:
            w.f.close()
            dst.unlink(missing_ok=True)
            raise
        size = dst.stat().st_size
        results.append((m.path, dst, m.size, size))
        log(f"{m.path.name}: {fmt_size(m.size)} -> {fmt_size(size)} "
            f"({100 * size / m.size:.1f}%, {time.time() - t0:.1f}s) -> {dst}")
    if multi:  # config.json, tokenizer, etc.
        for p in models[0].path.parent.iterdir():
            if p.is_file() and p.suffix not in (".safetensors", ".gguf") and p.stat().st_size < 200 << 20:
                shutil.copy2(p, targets[0].parent / p.name)
        tin, tout = sum(r[2] for r in results), sum(r[3] for r in results)
        log(f"total: {fmt_size(tin)} -> {fmt_size(tout)} ({100 * tout / tin:.1f}%)")
    return results


def _decode_jobs(a: Reader, bidx):
    for ent in a.footer["regions"]:
        base = None
        if ent.get("delta"):
            if not bidx or ent["name"] not in bidx:
                raise ZiaError(f"{a.path.name} was compressed against a base model "
                               f"({(a.footer.get('base') or {}).get('path_hint')}): provide it with --base")
            base = bidx[ent["name"]]
            if _base_crc(base) != ent["bc"]:
                raise ZiaError(f"base model tensor {ent['name']} differs from the one used to compress")
        if ent["mode"] == "vq":
            ent["_cb"] = a.get(ent["cb"]).view("<f2").astype(np.float32).reshape(C.VQ_K, C.VQ_DIM)
        for ch in ent["chunks"]:
            yield partial(_dec_chunk, a, ent, ch, base), ent, ch
        if "tail" in ent:
            yield partial(a.get, ent["tail"]), ent, None


def decompress_file(path, output=None, base=None, force=False, log=print, progress=_noop,
                    cancel=None, workers=0, bidx=None) -> Path:
    a = Reader(path)
    try:
        return _decompress_file(a, output, base, force, log, progress, cancel, workers, bidx)
    finally:
        a.close()


def _decompress_file(a, output, base, force, log, progress, cancel, workers, bidx):
    ft = a.footer
    dst = Path(output) if output else a.path.with_name(ft["source"])
    if dst.is_dir():
        dst = dst / ft["source"]
    if dst.exists() and not force:
        raise ZiaError(f"{dst} already exists (use --force / overwrite)")
    if ft.get("base") and bidx is None:
        if not base:
            raise ZiaError(f"{a.path.name} needs its base model ({ft['base'].get('path_hint')}): use --base")
        bidx = base_index(base)
        try:
            return _write_restored(a, ft, dst, bidx, log, progress, cancel, workers)
        finally:
            close_all({id(m): m for m, _ in bidx.values()}.values())
    return _write_restored(a, ft, dst, bidx, log, progress, cancel, workers)


def _write_restored(a, ft, dst, bidx, log, progress, cancel, workers):
    t0 = time.time()
    tmp = dst.with_name(dst.name + ".part")
    done = [0]
    try:
        with open(tmp, "wb") as f:
            pre = a.get(ft["prefix"])
            if zlib.crc32(pre) != ft["prefix_crc"]:
                raise ZiaError("header checksum mismatch (corrupted file)")
            f.write(pre)
            done[0] += pre.size

            def consume(arr, ent, ch):
                f.write(arr)
                done[0] += arr.size
                progress(done[0], ft["size"], f"decompressing {a.path.name}")

            _pipeline(_decode_jobs(a, bidx), _workers(workers), consume, cancel)
        if tmp.stat().st_size != ft["size"]:
            raise ZiaError(f"output size {tmp.stat().st_size} != original {ft['size']}")
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    log(f"{a.path.name} -> {dst} ({fmt_size(ft['size'])}, {time.time() - t0:.1f}s)")
    return dst


def decompress(inputs, output=None, base=None, force=False, log=print, progress=_noop, cancel=None) -> list:
    """Decompress .zia file(s) or a folder of them."""
    files, extra = [], []
    for p in map(Path, inputs):
        if p.is_dir():
            files += sorted(p.glob("*" + EXT))
            extra += [q for q in p.iterdir() if q.is_file() and q.suffix != EXT]
        else:
            files.append(p)
    if not files:
        raise ZiaError("no .zia file found")
    out = Path(output) if output else None
    if len(files) > 1 or extra:
        out = out or files[0].parent.with_name(files[0].parent.name.removesuffix("-zia") + "-restored")
        out.mkdir(parents=True, exist_ok=True)
    bidx = base_index(base) if base else None
    try:
        res = [decompress_file(f, out, base, force, log, progress, cancel, bidx=bidx) for f in files]
    finally:
        if bidx:
            close_all({id(m): m for m, _ in bidx.values()}.values())
    for p in extra:
        shutil.copy2(p, out / p.name)
    return res


def inspect(path) -> dict:
    a = Reader(path)
    ft = a.footer
    a.close()
    rows = {}
    for e in ft["regions"]:
        enc = {"q": f"q{e.get('bits')}", "vq": "vq", "split": "lossless", "raw": "zstd"}[e["mode"]]
        if e.get("delta"):
            enc += "+delta"
        d = rows.setdefault((e["role"], enc), [0, 0, 0])
        d[0] += 1
        d[1] += e["len"]
        d[2] += seg_bytes(e["chunks"]) + seg_bytes(e.get("tail")) + seg_bytes(e.get("cb"))
    return {"source": ft["source"], "format": ft["format"], "preset": ft.get("preset"),
            "tool": ft.get("tool"), "original": ft["size"], "compressed": a.size,
            "lossless": ft["lossless"], "base": ft.get("base"),
            "rows": [[r, e, *v] for (r, e), v in sorted(rows.items())]}


def format_inspect(info: dict) -> str:
    kind = "lossless (bit-exact)" if info["lossless"] else "lossy"
    lines = [f"source:  {info['source']} ({info['format']}), preset {info['preset']}, {kind}",
             f"size:    {fmt_size(info['original'])} -> {fmt_size(info['compressed'])} "
             f"({100 * info['compressed'] / info['original']:.1f}%)"]
    if info["base"]:
        lines.append(f"delta:   needs base model {info['base'].get('path_hint')}")
    lines.append(f"\n{'role':<10} {'encoding':<16} {'tensors':>7} {'original':>11} {'stored':>11} {'%':>6}")
    for role, enc, cnt, o, c in info["rows"]:
        lines.append(f"{role:<10} {enc:<16} {cnt:>7} {fmt_size(o):>11} {fmt_size(c):>11} {100 * c / max(o, 1):>6.1f}")
    return "\n".join(lines)


def verify(original, path, base=None, log=print, progress=_noop, cancel=None) -> dict:
    """Decode the .zia and compare against the original model, tensor by tensor."""
    m = open_model(original)
    opened = [m]
    try:
        a = Reader(path)
        opened.append(a)
        bidx = base_index(base) if base else None
        if bidx:
            opened += [bm for bm, _ in bidx.values()]
        return _verify(m, a, bidx, log, progress, cancel)
    finally:
        close_all(opened)


def _verify(m, a, bidx, log, progress, cancel):
    by_name = {r.name: r for r in m.regions}
    stats = {}

    def check(ent, ch):
        dec = _dec_chunk(a, ent, ch, bidx[ent["name"]] if ent.get("delta") else None) if ch \
            else a.get(ent["tail"])
        r = by_name[ent["name"]]
        if ch is None:
            o = r.offset + r.length - dec.size
        elif ent["mode"] == "raw":
            o = r.offset + ch["o"]
        else:
            o = r.offset + ch["o"] * FLOAT_ES[ent["dtype"]]
        orig = m.raw(o, dec.size)
        if ent["mode"] in ("raw", "split") or ch is None:
            return ("exact", bool(np.array_equal(dec, orig)))
        x = to_f32(orig, ent["dtype"]).astype(np.float64)
        y = to_f32(dec, ent["dtype"]).astype(np.float64)
        return ("lossy", float(np.square(x - y).sum()), float(np.square(x).sum()),
                float((x * y).sum()), float(np.square(y).sum()))

    def jobs():
        for fn, ent, ch in _decode_jobs(a, bidx):
            yield partial(check, ent, ch), ent

    total = sum(len(e["chunks"]) for e in a.footer["regions"])
    done = [0]

    def consume(res, ent):
        s = stats.setdefault(ent["name"], {"mode": ent["mode"], "bits": ent.get("bits"), "ok": True,
                                           "err": 0.0, "ref": 0.0, "xy": 0.0, "yy": 0.0})
        if res[0] == "exact":
            s["ok"] &= res[1]
        else:
            for k, v in zip(("err", "ref", "xy", "yy"), res[1:]):
                s[k] += v
        done[0] += 1
        progress(min(done[0], total), total, "verifying")

    _pipeline(jobs(), _workers(), consume, cancel)
    lossy = {n: s for n, s in stats.items() if s["mode"] in ("q", "vq")}
    bad = [n for n, s in stats.items() if not s["ok"]]
    E = sum(s["err"] for s in lossy.values())
    R = sum(s["ref"] for s in lossy.values()) or 1e-30
    worst = sorted(((s["err"] / (s["ref"] or 1e-30), s["xy"] / (np.sqrt(s["ref"] * s["yy"]) or 1e-30), n,
                     s["mode"] if s["mode"] == "vq" else f"q{s['bits']}") for n, s in lossy.items()), reverse=True)
    rep = {"tensors": len(stats), "exact": len(stats) - len(lossy), "mismatched": bad,
           "lossy": len(lossy), "rel_error": E / R if lossy else 0.0,
           "min_cosine": min((w[1] for w in worst), default=1.0), "worst": worst[:10]}
    log(format_verify(rep))
    return rep


def format_verify(rep: dict) -> str:
    lines = [f"{rep['tensors']} tensors: {rep['exact']} lossless "
             f"({len(rep['mismatched'])} mismatched), {rep['lossy']} lossy"]
    if rep["lossy"]:
        lines += [f"global relative error ||W-W'||^2/||W||^2: {rep['rel_error']:.3e}",
                  f"worst cosine similarity: {rep['min_cosine']:.6f}", "highest-error tensors:"]
        lines += [f"  {enc:<4} err={e:.3e} cos={c:.6f}  {n}" for e, c, n, enc in rep["worst"]]
    lines += [f"  MISMATCH: {n}" for n in rep["mismatched"]]
    if not rep["mismatched"] and not rep["lossy"]:
        lines.append("OK: bit-exact")
    return "\n".join(lines)
