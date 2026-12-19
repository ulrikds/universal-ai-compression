"""Round-trip tests. Run with `python -m pytest` or `python tests/test_zia.py`."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic import finetune, llama_tensors, write_gguf, write_safetensors  # noqa: E402
from zia import codecs as C  # noqa: E402
from zia.archive import ZiaError, compress, decompress, inspect, verify  # noqa: E402
from zia.planner import PRESETS, Config  # noqa: E402

quiet = lambda *a, **k: None  # noqa: E731


def _assert_released(*paths):
    """Files must not stay memory-mapped after an operation (Windows locks them)."""
    maps = Path("/proc/self/maps")
    if maps.exists():
        text = maps.read_text()
        for p in paths:
            if p is not None:
                assert str(Path(p).resolve()) not in text, f"{p} is still mapped"


def _roundtrip(src: Path, tmp: Path, preset: str, base=None):
    tag = preset + ("-delta" if base else "")
    z = tmp / (src.name + f".{tag}.zia")
    out = tmp / f"out-{tag}"
    out.mkdir(exist_ok=True)
    compress([src], z, Config.from_preset(preset), base, preset, log=quiet)
    restored = decompress([z], out, base, force=True, log=quiet)[0]
    rep = verify(src, z, base, log=quiet)
    _assert_released(src, z, restored, base)
    return z, restored, rep


def test_codecs():
    rng = np.random.default_rng(0)
    for bits in (2, 3, 4, 5, 6, 8):
        codes = rng.integers(0, 1 << bits, 1001, dtype=np.uint8)
        assert np.array_equal(C.unpack_bits(C.pack_bits(codes, bits), bits, codes.size), codes)
    for dt, es in (("BF16", 2), ("F16", 2), ("F32", 4), ("F64", 8)):
        raw = rng.integers(0, 256, es * 999, dtype=np.uint8)
        assert np.array_equal(C.merge_planes(C.split_planes(raw, dt), dt), raw), dt


def test_safetensors_all_presets():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src = tmp / "model.safetensors"
        write_safetensors(src, llama_tensors())
        sizes = {}
        for preset in PRESETS:
            z, restored, rep = _roundtrip(src, tmp, preset)
            sizes[preset] = z.stat().st_size
            assert restored.stat().st_size == src.stat().st_size
            assert not rep["mismatched"]
            if preset == "lossless":
                assert restored.read_bytes() == src.read_bytes()
                assert inspect(z)["lossless"]
            else:
                assert rep["rel_error"] < 0.15, (preset, rep["rel_error"])
        assert sizes["lossless"] > sizes["near-lossless"] > sizes["high"] > sizes["balanced"] > sizes["aggressive"]
        assert sizes["lossless"] < 0.75 * src.stat().st_size


def test_gguf_lossless_and_lossy():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src = tmp / "model.gguf"
        write_gguf(src, llama_tensors(layers=2))
        _, restored, _ = _roundtrip(src, tmp, "lossless")
        assert restored.read_bytes() == src.read_bytes()
        _, restored, rep = _roundtrip(src, tmp, "balanced")
        assert restored.stat().st_size == src.stat().st_size and not rep["mismatched"]
        assert rep["rel_error"] < 0.02


def test_delta_against_base():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        base_t = llama_tensors()
        base, ft = tmp / "base.safetensors", tmp / "ft.safetensors"
        write_safetensors(base, base_t)
        write_safetensors(ft, finetune(base_t))
        plain, _, _ = _roundtrip(ft, tmp, "lossless")
        z, restored, _ = _roundtrip(ft, tmp, "lossless", base)
        assert restored.read_bytes() == ft.read_bytes()
        assert z.stat().st_size < 0.5 * plain.stat().st_size
        z, _, rep = _roundtrip(ft, tmp, "balanced", base)
        assert rep["rel_error"] < 1e-4
        try:
            decompress([z], tmp / "x", None, force=True, log=quiet)
            raise AssertionError("decompressing a delta archive without its base must fail")
        except ZiaError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
