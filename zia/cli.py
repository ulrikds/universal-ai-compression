"""Command line interface. With no arguments (or a single .zia file) it opens the GUI."""
from __future__ import annotations

import argparse
import sys
import time

from . import __version__
from .archive import Cancelled, ZiaError, compress, decompress, format_inspect, inspect, plan, verify
from .planner import PRESET_INFO, PRESETS, Config


class Bar:
    """Minimal progress bar on stderr."""

    def __init__(self):
        self.last = 0.0
        self.label = ""

    def __call__(self, done, total, label=""):
        now = time.time()
        if now - self.last < 0.2 and done < total:
            return
        self.last = now
        if label != self.label and self.label:
            sys.stderr.write("\n")
        self.label = label
        frac = done / total if total else 1.0
        n = int(frac * 30)
        sys.stderr.write(f"\r{label[:40]:<40} [{'#' * n}{'.' * (30 - n)}] {100 * frac:5.1f}%")
        if done >= total:
            sys.stderr.write("\n")
            self.label = ""
        sys.stderr.flush()


def _config(args) -> Config:
    return Config.from_preset(args.preset, bpw=args.bpw, bits=args.bits, group=args.group,
                              outliers=args.outliers, min_bits=args.min_bits, level=args.level,
                              vq=True if args.vq else None, keep=args.keep, workers=args.workers)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or (len(argv) == 1 and argv[0].lower().endswith(".zia")) or argv[0] == "gui":
        from .gui import main as gui_main
        files = [a for a in argv if a != "gui"]
        return gui_main(files[0] if files else None)

    presets = "\n".join(f"  {k:<14} {v}" for k, v in PRESET_INFO.items())
    ap = argparse.ArgumentParser(
        prog="zia", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="ZIA — Universal AI Compression. Compresses AI model weights "
                    "(.safetensors, .gguf) into .zia files.",
        epilog=f"presets:\n{presets}\n\nRun `zia` with no arguments to open the graphical app.")
    ap.add_argument("--version", action="version", version=f"zia {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compress", help="compress model file(s) or a model folder")
    c.add_argument("inputs", nargs="+")
    c.add_argument("-o", "--output", help="output .zia file (or folder for many files)")
    c.add_argument("-p", "--preset", default="balanced", choices=list(PRESETS))
    c.add_argument("--base", help="base model (file/folder): store only the difference to it")
    c.add_argument("--bpw", type=float, help="bits-per-weight budget for mixed precision")
    c.add_argument("--bits", type=int, choices=[2, 3, 4, 5, 6, 8], help="fixed bits for every tensor")
    c.add_argument("--group", type=int, help="weights per quantization group (default 128)")
    c.add_argument("--outliers", type=float, help="fraction of weights stored exactly (default 0.0005)")
    c.add_argument("--min-bits", type=int, help="lowest bit width any tensor may get")
    c.add_argument("--vq", action="store_true", help="allow 2-bit vector quantization")
    c.add_argument("--keep", action="append", help="regex of tensors to keep lossless (repeatable)")
    c.add_argument("--level", type=int, help="zstd level 1-22 (default 6)")
    c.add_argument("--workers", type=int, help="threads (default: all CPUs)")
    c.add_argument("--plan", action="store_true", help="only analyze and print the bit plan")

    d = sub.add_parser("decompress", help="restore the original model file(s)")
    d.add_argument("inputs", nargs="+")
    d.add_argument("-o", "--output")
    d.add_argument("--base", help="base model, if the file was compressed with --base")
    d.add_argument("-f", "--force", action="store_true", help="overwrite existing files")

    i = sub.add_parser("inspect", help="summary of a .zia file")
    i.add_argument("input")

    v = sub.add_parser("verify", help="compare a .zia against the original model")
    v.add_argument("original")
    v.add_argument("archive")
    v.add_argument("--base")

    g = sub.add_parser("gui", help="open the graphical app")
    g.add_argument("file", nargs="?")

    args = ap.parse_args(argv)
    bar = Bar()
    try:
        if args.cmd == "compress":
            cfg = _config(args)
            if args.plan:
                plan(args.inputs, cfg, args.base, progress=bar)
            else:
                compress(args.inputs, args.output, cfg, args.base, args.preset, progress=bar)
        elif args.cmd == "decompress":
            decompress(args.inputs, args.output, args.base, args.force, progress=bar)
        elif args.cmd == "inspect":
            print(format_inspect(inspect(args.input)))
        elif args.cmd == "verify":
            rep = verify(args.original, args.archive, args.base, progress=bar)
            if rep["mismatched"]:
                sys.exit(1)
    except (ZiaError, ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    except (Cancelled, KeyboardInterrupt):
        sys.exit("\ncancelled")


if __name__ == "__main__":
    main()
