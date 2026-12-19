"""ZIA desktop app (Tkinter: ships with Python on Windows and Ubuntu)."""
from __future__ import annotations

import queue
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .archive import (EXT, Cancelled, ZiaError, compress, decompress, fmt_size, format_inspect,
                      inspect, plan, verify)
from .planner import PRESET_INFO, PRESETS, Config

BG = "#0b1020"
PANEL = "#141b2d"
FIELD = "#1c2540"
FG = "#e6e9f2"
MUTED = "#8b93a7"
ACCENT = "#22d3ee"
ACCENT2 = "#a855f7"
MODEL_TYPES = [("AI models", "*.safetensors *.gguf"), ("All files", "*")]
ZIA_TYPES = [("ZIA archives", "*" + EXT), ("All files", "*")]

LOSSLESS_PRESETS = ["lossless"]
LOSSY_PRESETS = ["near-lossless", "high", "balanced", "aggressive", "extreme"]
PRESET_TITLES = {"lossless": "Lossless", "near-lossless": "Near-lossless", "high": "High quality",
                 "balanced": "Balanced", "aggressive": "Aggressive", "extreme": "Extreme"}


def asset(name: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    for p in (base / "zia" / "assets" / name, Path(__file__).resolve().parent / "assets" / name):
        if p.exists():
            return p
    return Path(__file__).resolve().parent / "assets" / name


class App:
    def __init__(self, root: tk.Tk, open_file: str | None = None):
        self.root = root
        self.q: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        root.title("ZIA — Universal AI Compression")
        root.geometry("1000x880")
        root.minsize(900, 700)
        root.configure(bg=BG)
        try:
            self.icon = tk.PhotoImage(file=str(asset("icon-256.png")))
            root.iconphoto(True, self.icon)
        except tk.TclError:
            pass
        self._style()
        self._header()
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=False, padx=16, pady=(8, 0))
        self.nb = nb
        self._tab_compress(nb)
        self._tab_decompress(nb)
        self._tab_tools(nb)
        self._bottom()
        root.after(100, self._poll)
        if open_file:
            self.d_in.set(open_file)
            self._auto_d_out()
            nb.select(1)

    # ----------------------------------------------------------------- look
    def _style(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        font = ("Segoe UI", 10) if sys.platform == "win32" else ("Ubuntu", 10)
        self.mono = ("Consolas", 9) if sys.platform == "win32" else ("DejaVu Sans Mono", 9)
        self.root.option_add("*Font", font)
        s.configure(".", background=PANEL, foreground=FG, fieldbackground=FIELD, bordercolor="#2a3557",
                    lightcolor=PANEL, darkcolor=PANEL, troughcolor=FIELD, font=font)
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(18, 8), borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", ACCENT)])
        s.configure("TFrame", background=PANEL)
        s.configure("Bg.TFrame", background=BG)
        s.configure("TLabel", background=PANEL, foreground=FG)
        s.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
        s.configure("Bg.TLabel", background=BG, foreground=MUTED)
        s.configure("Section.TLabel", background=PANEL, foreground=ACCENT, font=(font[0], 10, "bold"))
        s.configure("TLabelframe", background=PANEL, bordercolor="#2a3557")
        s.configure("TLabelframe.Label", background=PANEL, foreground=ACCENT, font=(font[0], 10, "bold"))
        s.configure("TEntry", fieldbackground=FIELD, foreground=FG, insertcolor=FG, padding=5)
        s.configure("TSpinbox", fieldbackground=FIELD, foreground=FG, arrowcolor=FG, padding=3)
        s.configure("TCombobox", fieldbackground=FIELD, foreground=FG, arrowcolor=FG, padding=3)
        s.map("TCombobox", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", FG)])
        s.configure("TButton", background=FIELD, foreground=FG, padding=(12, 6), borderwidth=0)
        s.map("TButton", background=[("active", "#2a3557"), ("disabled", PANEL)],
              foreground=[("disabled", MUTED)])
        s.configure("Accent.TButton", background=ACCENT, foreground="#04121a", font=(font[0], 10, "bold"))
        s.map("Accent.TButton", background=[("active", "#67e8f9"), ("disabled", "#2a3557")])
        s.configure("TRadiobutton", background=PANEL, foreground=FG, indicatorbackground=FIELD)
        s.map("TRadiobutton", indicatorbackground=[("selected", ACCENT)], background=[("active", PANEL)])
        s.configure("TCheckbutton", background=PANEL, foreground=FG, indicatorbackground=FIELD)
        s.map("TCheckbutton", indicatorbackground=[("selected", ACCENT)], background=[("active", PANEL)])
        s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=FIELD, thickness=10)
        s.configure("Vertical.TScrollbar", background=FIELD, troughcolor=PANEL, arrowcolor=MUTED)

    def _header(self):
        h = ttk.Frame(self.root, style="Bg.TFrame")
        h.pack(fill="x", padx=16, pady=(14, 4))
        try:
            self.logo = tk.PhotoImage(file=str(asset("icon-64.png")))
            tk.Label(h, image=self.logo, bg=BG).pack(side="left", padx=(0, 12))
        except tk.TclError:
            pass
        t = ttk.Frame(h, style="Bg.TFrame")
        t.pack(side="left")
        tk.Label(t, text="ZIA", bg=BG, fg=FG, font=(self._font(), 22, "bold")).pack(anchor="w")
        tk.Label(t, text="Universal AI Compression", bg=BG, fg=ACCENT, font=(self._font(), 11)).pack(anchor="w")
        tk.Label(h, text=f"v{__version__}", bg=BG, fg=MUTED).pack(side="right", anchor="n")

    def _font(self):
        return "Segoe UI" if sys.platform == "win32" else "Ubuntu"

    def _path_row(self, parent, row, label, var, buttons, hint=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(12, 8), pady=5)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", pady=5)
        bf = ttk.Frame(parent)
        bf.grid(row=row, column=2, sticky="w", padx=(6, 12))
        for text, cmd in buttons:
            ttk.Button(bf, text=text, command=cmd).pack(side="left", padx=2)
        if hint:
            ttk.Label(parent, text=hint, style="Muted.TLabel").grid(row=row + 1, column=1, sticky="w")

    # ------------------------------------------------------------- compress
    def _tab_compress(self, nb):
        f = ttk.Frame(nb, padding=(4, 10))
        nb.add(f, text="  Compress  ")
        f.columnconfigure(1, weight=1)
        self.c_in, self.c_out, self.c_base = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.c_in.trace_add("write", lambda *a: self._auto_c_out())
        self._path_row(f, 0, "Model", self.c_in, [
            ("File…", lambda: self._pick(self.c_in, MODEL_TYPES)),
            ("Folder…", lambda: self._pick_dir(self.c_in))])
        self._path_row(f, 1, "Save as", self.c_out, [("Browse…", self._pick_c_out)])
        self._path_row(f, 2, "Base model", self.c_base, [
            ("File…", lambda: self._pick(self.c_base, MODEL_TYPES)),
            ("Folder…", lambda: self._pick_dir(self.c_base))],
            hint="Optional. For fine-tunes: stores only the difference to this model (it is needed to decompress).")

        modes = ttk.Labelframe(f, text="Mode", padding=(10, 4))
        modes.grid(row=4, column=0, columnspan=3, sticky="ew", padx=12, pady=(10, 0))
        modes.columnconfigure(1, weight=1)
        self.preset = tk.StringVar(value="balanced")
        self.preset.trace_add("write", lambda *a: self._load_preset())
        row = 0
        for title, names in (("LOSSLESS", LOSSLESS_PRESETS), ("LOSSY", LOSSY_PRESETS)):
            ttk.Label(modes, text=title, style="Muted.TLabel").grid(row=row, column=0, sticky="w", pady=(4, 0))
            row += 1
            for name in names:
                ttk.Radiobutton(modes, text=PRESET_TITLES[name], value=name, variable=self.preset).grid(
                    row=row, column=0, sticky="w", padx=(8, 16), pady=1)
                ttk.Label(modes, text=PRESET_INFO[name], style="Muted.TLabel").grid(row=row, column=1, sticky="w")
                row += 1

        adv = ttk.Labelframe(f, text="Fine tuning", padding=(10, 6))
        adv.grid(row=5, column=0, columnspan=3, sticky="ew", padx=12, pady=(10, 0))
        self.v_bpw, self.v_group = tk.DoubleVar(), tk.StringVar()
        self.v_minbits, self.v_out = tk.IntVar(), tk.StringVar()
        self.v_vq, self.v_level, self.v_keep = tk.BooleanVar(), tk.IntVar(), tk.StringVar()
        self.v_fixed = tk.StringVar()
        cells = [
            ("Bits/weight", ttk.Spinbox(adv, from_=1.5, to=8.0, increment=0.25, width=6, textvariable=self.v_bpw)),
            ("Fixed bits", ttk.Combobox(adv, values=["auto", "2", "3", "4", "5", "6", "8"], width=5,
                                        state="readonly", textvariable=self.v_fixed)),
            ("Group", ttk.Combobox(adv, values=["32", "64", "128", "256"], width=5, state="readonly",
                                   textvariable=self.v_group)),
            ("Min bits", ttk.Spinbox(adv, from_=2, to=8, width=4, textvariable=self.v_minbits)),
            ("Outliers", ttk.Entry(adv, width=8, textvariable=self.v_out)),
            ("zstd level", ttk.Spinbox(adv, from_=1, to=22, width=4, textvariable=self.v_level)),
        ]
        for i, (lab, w) in enumerate(cells):
            ttk.Label(adv, text=lab).grid(row=0, column=2 * i, sticky="w", padx=(0 if i == 0 else 12, 4))
            w.grid(row=0, column=2 * i + 1, sticky="w")
        ttk.Checkbutton(adv, text="Vector quantization (2-bit codebooks)", variable=self.v_vq).grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(8, 0))
        ttk.Label(adv, text="Keep lossless (regex)").grid(row=1, column=6, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Entry(adv, textvariable=self.v_keep, width=20).grid(row=1, column=8, columnspan=4, sticky="ew",
                                                               pady=(8, 0))
        self.adv_widgets = [w for _, w in cells]
        self._load_preset()

        bar = ttk.Frame(f)
        bar.grid(row=6, column=0, columnspan=3, sticky="e", padx=12, pady=(12, 4))
        self.b_plan = ttk.Button(bar, text="Analyze", command=self._do_plan)
        self.b_plan.pack(side="left", padx=4)
        self.b_comp = ttk.Button(bar, text="Compress", style="Accent.TButton", command=self._do_compress)
        self.b_comp.pack(side="left", padx=4)

    def _load_preset(self):
        cfg = Config.from_preset(self.preset.get())
        self.v_bpw.set(cfg.bpw)
        self.v_fixed.set(str(cfg.bits) if cfg.bits else "auto")
        self.v_group.set(str(cfg.group))
        self.v_minbits.set(cfg.min_bits)
        self.v_out.set(f"{cfg.outliers:g}")
        self.v_vq.set(cfg.vq)
        self.v_level.set(cfg.level)
        state = "disabled" if cfg.lossless else "normal"
        for w in getattr(self, "adv_widgets", []):
            w.configure(state="readonly" if (state == "normal" and isinstance(w, ttk.Combobox)) else state)

    def _config(self) -> Config:
        p = self.preset.get()
        if p == "lossless":
            return Config.from_preset(p, level=int(self.v_level.get()))
        fixed = self.v_fixed.get()
        keep = [k.strip() for k in self.v_keep.get().split(",") if k.strip()]
        return Config.from_preset(p, bpw=float(self.v_bpw.get()), bits=None if fixed == "auto" else int(fixed),
                                  group=int(self.v_group.get()), min_bits=int(self.v_minbits.get()),
                                  outliers=float(self.v_out.get()), vq=bool(self.v_vq.get()),
                                  level=int(self.v_level.get()), keep=keep)

    def _auto_c_out(self):
        p = Path(self.c_in.get().strip())
        if not self.c_in.get().strip():
            return
        self.c_out.set(str(p.with_name(p.name + "-zia")) if p.is_dir() else str(p.with_name(p.name + EXT)))

    def _pick_c_out(self):
        p = filedialog.asksaveasfilename(defaultextension=EXT, filetypes=ZIA_TYPES,
                                         initialfile=Path(self.c_out.get() or "model.zia").name)
        if p:
            self.c_out.set(p)

    # ----------------------------------------------------------- decompress
    def _tab_decompress(self, nb):
        f = ttk.Frame(nb, padding=(4, 10))
        nb.add(f, text="  Decompress  ")
        f.columnconfigure(1, weight=1)
        self.d_in, self.d_out, self.d_base = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.d_force = tk.BooleanVar(value=False)
        self.d_in.trace_add("write", lambda *a: self._auto_d_out())
        self._path_row(f, 0, "ZIA file", self.d_in, [
            ("File…", lambda: self._pick(self.d_in, ZIA_TYPES)),
            ("Folder…", lambda: self._pick_dir(self.d_in))])
        self._path_row(f, 1, "Restore to", self.d_out, [("Browse…", lambda: self._pick_dir(self.d_out))],
                       hint="Folder. The original file name is restored.")
        self._path_row(f, 3, "Base model", self.d_base, [
            ("File…", lambda: self._pick(self.d_base, MODEL_TYPES)),
            ("Folder…", lambda: self._pick_dir(self.d_base))],
            hint="Only if the file was compressed against a base model.")
        ttk.Checkbutton(f, text="Overwrite existing files", variable=self.d_force).grid(
            row=5, column=1, sticky="w", pady=8)
        bar = ttk.Frame(f)
        bar.grid(row=6, column=0, columnspan=3, sticky="e", padx=12, pady=(12, 4))
        self.b_dec = ttk.Button(bar, text="Decompress", style="Accent.TButton", command=self._do_decompress)
        self.b_dec.pack(side="left", padx=4)

    def _auto_d_out(self):
        p = Path(self.d_in.get().strip())
        if self.d_in.get().strip():
            self.d_out.set(str(p.parent if p.is_file() or p.suffix == EXT else p.with_name(p.name + "-restored")))

    # ---------------------------------------------------------------- tools
    def _tab_tools(self, nb):
        f = ttk.Frame(nb, padding=(4, 10))
        nb.add(f, text="  Inspect & Verify  ")
        f.columnconfigure(1, weight=1)
        self.t_zia, self.t_orig, self.t_base = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self._path_row(f, 0, "ZIA file", self.t_zia, [("File…", lambda: self._pick(self.t_zia, ZIA_TYPES))])
        self._path_row(f, 1, "Original model", self.t_orig, [("File…", lambda: self._pick(self.t_orig, MODEL_TYPES))],
                       hint="Needed for Verify: compares every tensor with the decoded one.")
        self._path_row(f, 3, "Base model", self.t_base, [("File…", lambda: self._pick(self.t_base, MODEL_TYPES))])
        bar = ttk.Frame(f)
        bar.grid(row=5, column=0, columnspan=3, sticky="e", padx=12, pady=(12, 4))
        self.b_insp = ttk.Button(bar, text="Inspect", command=self._do_inspect)
        self.b_insp.pack(side="left", padx=4)
        self.b_ver = ttk.Button(bar, text="Verify", style="Accent.TButton", command=self._do_verify)
        self.b_ver.pack(side="left", padx=4)

    # --------------------------------------------------------------- bottom
    def _bottom(self):
        b = ttk.Frame(self.root, style="Bg.TFrame")
        b.pack(fill="both", expand=True, padx=16, pady=(10, 14))
        row = ttk.Frame(b, style="Bg.TFrame")
        row.pack(fill="x")
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(row, textvariable=self.status, style="Bg.TLabel").pack(side="left")
        self.b_cancel = ttk.Button(row, text="Cancel", command=self.cancel.set, state="disabled")
        self.b_cancel.pack(side="right")
        self.pbar = ttk.Progressbar(b, maximum=1000)
        self.pbar.pack(fill="x", pady=(6, 8))
        lf = ttk.Frame(b)
        lf.pack(fill="both", expand=True)
        self.log = tk.Text(lf, bg="#070b16", fg="#cbd5e1", insertbackground=FG, relief="flat", wrap="none",
                           font=self.mono, padx=10, pady=8, height=10)
        sb = ttk.Scrollbar(lf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set, state="disabled")
        sb.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self._log("Pick a model (.safetensors or .gguf) and a mode. Analyze shows the bit plan "
                  "without writing anything.")

    # -------------------------------------------------------------- helpers
    def _pick(self, var, types):
        p = filedialog.askopenfilename(filetypes=types)
        if p:
            var.set(p)

    def _pick_dir(self, var):
        p = filedialog.askdirectory()
        if p:
            var.set(p)

    def _log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                kind, *payload = self.q.get_nowait()
                if kind == "log":
                    self._log(payload[0])
                elif kind == "progress":
                    done, total, label = payload
                    self.pbar["value"] = 1000 * done / total if total else 0
                    self.status.set(f"{label}… {100 * done / max(total, 1):.1f}%")
                elif kind == "done":
                    self._set_busy(False)
                    self.status.set(payload[0])
                    if payload[1]:
                        messagebox.showinfo("ZIA", payload[0])
                elif kind == "error":
                    self._set_busy(False)
                    self.status.set("Error.")
                    self._log("ERROR: " + payload[0])
                    messagebox.showerror("ZIA", payload[0])
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _set_busy(self, busy):
        self.busy = busy
        for b in (self.b_plan, self.b_comp, self.b_dec, self.b_insp, self.b_ver):
            b.configure(state="disabled" if busy else "normal")
        self.b_cancel.configure(state="normal" if busy else "disabled")
        if not busy:
            self.pbar["value"] = 0

    def _run(self, title, fn):
        if self.busy:
            return
        self.cancel.clear()
        self._set_busy(True)
        self.status.set(title + "…")
        self._log(f"\n── {title} ──")
        last = [0.0]

        def progress(done, total, label=""):
            now = time.time()
            if now - last[0] > 0.1 or done >= total:
                last[0] = now
                self.q.put(("progress", done, total, label))

        def work():
            t0 = time.time()
            try:
                msg = fn(lambda s: self.q.put(("log", s)), progress)
                self.q.put(("done", f"{msg} ({time.time() - t0:.1f}s)" if msg else "Done.", bool(msg)))
            except Cancelled:
                self.q.put(("done", "Cancelled.", False))
            except (ZiaError, ValueError, OSError) as e:
                self.q.put(("error", str(e)))
            except Exception:
                self.q.put(("error", traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _need(self, var, what):
        v = var.get().strip()
        if not v:
            messagebox.showwarning("ZIA", f"Choose {what} first.")
            return None
        if not Path(v).exists():
            messagebox.showwarning("ZIA", f"Not found: {v}")
            return None
        return v

    # -------------------------------------------------------------- actions
    def _do_plan(self):
        src = self._need(self.c_in, "a model")
        if not src:
            return
        cfg, base = self._config(), self.c_base.get().strip() or None
        self._run("Analyze", lambda log, prog: plan([src], cfg, base, log, prog, self.cancel) and None)

    def _do_compress(self):
        src = self._need(self.c_in, "a model")
        if not src:
            return
        cfg, base, preset = self._config(), self.c_base.get().strip() or None, self.preset.get()
        out = self.c_out.get().strip() or None

        def fn(log, prog):
            res = compress([src], out, cfg, base, preset, log, prog, self.cancel)
            tin, tout = sum(r[2] for r in res), sum(r[3] for r in res)
            return f"Compressed: {fmt_size(tin)} → {fmt_size(tout)} ({100 * tout / tin:.1f}%)"

        self._run("Compress", fn)

    def _do_decompress(self):
        src = self._need(self.d_in, "a .zia file")
        if not src:
            return
        out, base, force = self.d_out.get().strip() or None, self.d_base.get().strip() or None, self.d_force.get()

        def fn(log, prog):
            res = decompress([src], out, base, force, log, prog, self.cancel)
            return f"Restored {len(res)} file(s) to {res[0].parent}"

        self._run("Decompress", fn)

    def _do_inspect(self):
        src = self._need(self.t_zia, "a .zia file")
        if src:
            self._run("Inspect", lambda log, prog: log(format_inspect(inspect(src))))

    def _do_verify(self):
        src, orig = self._need(self.t_zia, "a .zia file"), self._need(self.t_orig, "the original model")
        if not (src and orig):
            return
        base = self.t_base.get().strip() or None

        def fn(log, prog):
            rep = verify(orig, src, base, log, prog, self.cancel)
            if rep["mismatched"]:
                raise ZiaError(f"{len(rep['mismatched'])} tensor(s) do not match!")
            return "Verified: bit-exact." if not rep["lossy"] else \
                f"Verified. Relative error {rep['rel_error']:.5f}, worst cosine {rep['min_cosine']:.4f}"

        self._run("Verify", fn)


def main(open_file: str | None = None):
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("zia.universal-ai-compression")
        except Exception:
            pass
    root = tk.Tk(className="zia")
    App(root, open_file)
    root.mainloop()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
