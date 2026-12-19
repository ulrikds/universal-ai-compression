<p align="center">
  <img src="assets/banner.png" alt="ZIA — Universal AI Compression" width="100%">
</p>

<p align="center">
  <a href="../../actions/workflows/build.yml"><img src="../../actions/workflows/build.yml/badge.svg" alt="build"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Ubuntu-22d3ee" alt="platforms">
  <img src="https://img.shields.io/badge/python-3.10%2B-a855f7" alt="python">
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="license">
</p>

**ZIA (Universal AI Compression)** compresses AI model weights into `.zia` archives. It reads
`.safetensors` and `.gguf` files and offers **lossless** (bit-exact) modes and **lossy** modes
from near-lossless down to roughly 2 bits per weight. Decompressing gives you back a normal
`.safetensors` / `.gguf` file with the original layout, ready for transformers, llama.cpp,
Ollama or LM Studio.

Generic compressors (zip, 7z, zstd) treat a model as random bytes and save very little.
ZIA understands the file: which tensor is the embedding, which is `v_proj`, which is a norm,
how the bits of each float are distributed. It uses that to decide how to store each tensor.

<p align="center"><img src="assets/screenshot.png" alt="ZIA desktop app" width="760"></p>

## Results

Measured on a real model, `Nemotron-3.5-Bolt-E4B` drafter in BF16 GGUF (703 MB, 360M weights),
on a 16-thread CPU:

| Mode | Size | % of original | Relative weight error | Time |
|---|---:|---:|---:|---:|
| zstd -6 (for comparison) | 542 MB | 77.1% | — | — |
| **Lossless** | 481 MB | **68.5%** | 0 (bit-exact) | 2 s |
| Near-lossless | 351 MB | 50.0% | 3.1e-5 | 4 s |
| High quality | 257 MB | 36.6% | 8.9e-4 | 8 s |
| Balanced | 202 MB | 28.8% | 6.4e-3 | 12 s |
| Aggressive | 148 MB | 21.1% | 3.2e-2 | 13 s |
| Extreme | 105 MB | 14.9% | 8.7e-2 | 44 s |

**Delta mode** (store only the difference to a base model), measured on two real fine-tunes
of the same 94 MB Q8_0 drafter:

| | Size |
|---|---:|
| zstd alone | 81.6% |
| ZIA lossless + `--base` | **31.5%** (bit-exact) |

On a synthetic BF16 fine-tune, delta mode reaches 21% lossless, or 14% lossy with a weight
error of 6e-6 (practically identical).

> The error column is `‖W − Ŵ‖² / ‖W‖²` over all quantized weights. It measures the weights,
> not the model's output: for lossy modes, check perplexity (e.g. `llama-perplexity`) on the
> restored model before relying on it.

## Install

Download from the [Releases](../../releases) page:

| System | File |
|---|---|
| Windows 10/11 | `ZIA-Setup-x.y.z.exe` (installer, associates `.zia` files) or the portable `.zip` |
| Ubuntu / Debian | `zia_x.y.z_amd64.deb` (`sudo apt install ./zia_*.deb`) |
| Other Linux | `zia-x.y.z-linux-x86_64.tar.gz`, then run `./install.sh` (no root needed) |

From source (any OS with Python 3.10+):

```bash
git clone https://github.com/ulrikds/universal-ai-compression
cd universal-ai-compression
pip install .
zia            # opens the app
```

On Python 3.14+ zstd comes with the standard library; older versions install `zstandard`.
The only other dependency is numpy.

## Usage

### Desktop app

Run `zia` with no arguments, or open the **ZIA** app from the menu. Double-clicking a `.zia`
file opens it ready to decompress.

1. **Compress**: pick a model file or a folder (sharded Hugging Face models work; `config.json`,
   tokenizer files, etc. are copied along), choose a mode, then click **Compress**.
   **Analyze** shows the bit plan without writing anything.
2. **Decompress**: pick a `.zia` file and a destination folder.
3. **Inspect & Verify**: see how each part was stored, or compare a `.zia` against the
   original model tensor by tensor.

### Command line

On Windows the command is `zia-cli`.

```bash
zia compress model.safetensors                       # balanced (default) -> model.safetensors.zia
zia compress model.gguf -p lossless                  # bit-exact
zia compress model.gguf -p extreme                   # smallest
zia compress model.gguf --bpw 3.8                    # custom bits-per-weight budget
zia compress ./my-hf-model/ -o ./my-hf-model-zia     # whole folder (all shards)
zia compress finetune.gguf --base base.gguf -p lossless   # store only the difference
zia compress model.gguf -p balanced --plan           # just print the bit plan

zia decompress model.gguf.zia -o ./restored/
zia decompress finetune.gguf.zia --base base.gguf
zia inspect model.gguf.zia
zia verify model.gguf model.gguf.zia
```

Main options: `-p/--preset`, `--bpw`, `--bits` (fixed width), `--group`, `--outliers`,
`--min-bits`, `--vq`, `--keep REGEX` (tensors to keep lossless), `--level` (zstd), `--workers`.

## Modes

| Preset | What it does |
|---|---|
| `lossless` | Bit-exact. Floats are split into exponent / sign+mantissa planes before zstd. |
| `near-lossless` | 8-bit group quantization (groups of 64). |
| `high` | Mixed precision, 6 bits/weight budget. |
| `balanced` | Mixed precision, 4.5 bits/weight budget. |
| `aggressive` | Mixed precision, 3.25 bits/weight budget, 2-bit tensors allowed. |
| `extreme` | 2.4 bits/weight budget with 2-bit vector quantization (4-D codebooks). |

Any preset can be combined with `--base` (delta mode).

## How it works

### Lossless: bit planes

A BF16 weight is `sign | 8-bit exponent | 7-bit mantissa`. In trained models weights cluster
near zero, so the exponent carries only about **2.6 bits** of information out of 8, while the
mantissa is almost pure noise (7.97 of 8 bits). Stored side by side, the two hide each other's
structure. ZIA splits every float into separate byte streams (exponent, sign+mantissa) and
compresses each one with zstd. The theoretical order-0 limit for BF16 weights is about 66% of
the original size; ZIA reaches 68.5%. Every chunk carries a CRC32.

For F16 and F32 the same idea applies with 3 and 4 planes. Already-quantized GGUF tensors
(Q4_K, Q8_0, IQ…) are stored with plain zstd: their redundancy has already been removed.

### Lossy: LM-aware mixed precision

1. **Roles.** Each tensor is classified by name (Hugging Face and GGUF conventions): embedding,
   lm_head, q/k/v/o projections, gate/up/down MLP, norm, MoE router. Norms, biases, 1-D and
   small tensors are always kept lossless.
2. **Sensitivity.** Each role has a weight and a bit floor, following the LLM quantization
   literature (llama.cpp k-quants, GPTQ/AWQ, HAWQ): `v_proj` and `down_proj` matter more than
   q/k; `lm_head` gets at least 5 bits, the embedding at least 4, a MoE router 8. A tied
   embedding is treated as the output head. MoE experts weigh less (each sees only some tokens).
   The first two and last two layers weigh 1.5×.
3. **Outliers.** The largest 0.05% of weights in each chunk are stored exactly. LLMs have a few
   huge "super weights" that break the model if rounded.
4. **Group quantization.** Groups of 128 weights, asymmetric, with a per-group search over
   clipping ratios that minimizes the reconstruction error. Scales are rounded to fp16 before
   quantizing, so the measured error is the real stored error.
5. **Vector quantization** (extreme). Groups of 64 weights are RMS-normalized and cut into 4-D
   vectors, each replaced by one of 256 codebook entries trained per tensor with k-means
   (2 bits/weight). The group scale is then refit by least squares. At the same size it gives
   about half the error of 2-bit scalar quantization.
6. **Analysis.** For every tensor, ZIA quantizes a random sample at 2, 3, 4, 5, 6 and 8 bits
   (plus VQ) and measures both the error and the **entropy of the resulting codes**.
7. **Allocation.** The bit budget is split across tensors to minimize
   `Σ sensitivity × error`, like a knapsack problem: a greedy loop repeatedly buys the upgrade
   with the most error removed per bit spent. It stops spending on a tensor once its error is
   negligible.
8. **Entropy coding.** Quantized codes are bell-shaped, so zstd stores 5-bit codes in about
   4.7 bits. The allocator already plans with these real costs.

### Delta mode

With `--base`, each tensor that also exists in the base model (same name, dtype and shape) is
stored as a difference:

- lossless: bitwise XOR with the base. Unchanged high bits become zeros and compress away;
  frozen tensors cost almost nothing.
- lossy: the arithmetic difference `W − W_base` is quantized. It is small, so even 2-3 bits
  give an error far below 1e-4 relative to `W`.

The archive records a checksum of every base tensor it used. Decompressing needs the base,
and a wrong base is detected.

## The `.zia` format

```
"ZIA\0" 01 00 00 00 | segments ... | footer | u64 footer length | "ZIA\0" 01 00 00 00
```

Each segment is a zstd frame (or stored bytes) described in the footer as
`[offset, length, raw length, codec]`. The footer is zlib-compressed JSON with:

- the original header bytes of the model file (`prefix`), kept verbatim;
- one entry per tensor: name, dtype, shape, role, encoding (`raw`, `split`, `q`, `vq`),
  bits/group, delta flag, and its chunks (8M weights each) with their segments and CRC32.

Chunks are encoded and decoded in parallel threads; memory use depends on the number of
threads, not on the model size.

## Limitations

- Lossy modes restore a model of the **original size** (BF16 with approximated values): ZIA
  is for storing and transferring models. To *run* a model in less memory, use a quantized
  runtime format (GGUF Q4_K, AWQ, …).
- Already-quantized GGUFs gain little (zstd only) unless you use delta mode against another
  version of the same model.
- Error is measured on weights. Sensitivity comes from fixed rules per role, not from
  calibration data.

## Roadmap

- Calibration-aware sensitivity (activation statistics, AWQ/GPTQ-style).
- Lossless context modeling of the exponent plane (predict from neighbors).
- Dequantize GGUF k-quants for delta mode between different quantizations.

## Development

```bash
pip install -r requirements.txt pytest
python -m pytest tests          # round-trip tests: every preset, GGUF, delta
python assets/make_logo.py      # regenerate logo, icons and banner (needs Pillow)
```

Releases are built by GitHub Actions (`.github/workflows/build.yml`) when a `v*` tag is
pushed: PyInstaller binaries, a `.deb`, a Linux tarball, and a Windows installer (Inno Setup).

## License

[MIT](LICENSE)
