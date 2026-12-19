"""LM-aware planning: tensor roles, sensitivity, error analysis and bit allocation."""
from __future__ import annotations

import heapq
import re
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import codecs as C
from .formats import FLOAT_ES, elem_view, elems_to_f32

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
PRESETS = {
    "lossless": dict(lossless=True),
    "near-lossless": dict(bits=8, group=64),
    "high": dict(bpw=6.0),
    "balanced": dict(bpw=4.5),
    "aggressive": dict(bpw=3.25, min_bits=2),
    "extreme": dict(bpw=2.4, min_bits=2, vq=True),
}

PRESET_INFO = {
    "lossless": "Bit-exact. Splits floats into exponent / mantissa planes. ~66-70% on BF16.",
    "near-lossless": "8-bit groups of 64. Error ~3e-5, practically identical outputs. ~50%.",
    "high": "Mixed precision, 6 bits/weight budget. Very close to the original. ~37%.",
    "balanced": "Mixed precision, 4.5 bits/weight. Quality similar to good Q4/Q5 GGUFs. ~29%.",
    "aggressive": "Mixed precision, 3.25 bits/weight, 2-bit allowed. Noticeable quality loss. ~21%.",
    "extreme": "Vector quantization (2 bits/weight codebooks) + mixed precision. Big loss. ~15%.",
}


@dataclass
class Config:
    lossless: bool = False
    bpw: float = 4.5
    bits: int | None = None  # fixed bits (disables mixed allocation)
    group: int = 128
    outliers: float = 0.0005
    level: int = 6
    keep: list = field(default_factory=list)  # regexes of tensors kept lossless
    min_numel: int = 16384
    min_bits: int = 3
    vq: bool = False
    err_floor: float = 2e-5  # stop spending bits once a tensor is this accurate
    candidates: tuple = (2, 3, 4, 5, 6, 8)
    sample_groups: int = 4096
    workers: int = 0  # 0 = all CPUs
    seed: int = 0

    @classmethod
    def from_preset(cls, name: str, **overrides):
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; choose from {', '.join(PRESETS)}")
        kw = dict(PRESETS[name])
        kw.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kw)


# ---------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------
_ROLE_RULES = [
    ("norm", r"norm|(^|[._])ln(_\d+|_f)?([._]|$)|layernorm|rms"),
    ("router", r"router|\.gate\.weight$|ffn_gate_inp|expert_bias|score_correction"),
    ("lm_head", r"lm_head|embed_out|(^|\.)output\.weight$"),
    ("embed", r"embed_tokens|(^|\.)wte\.|tok_embeddings|word_embeddings|token_embd|wpe|position_embd|embeddings?\.weight$"),
    ("attn_qkv", r"qkv|c_attn|query_key_value"),
    ("attn_q", r"q_proj|q_a_proj|q_b_proj|attn_q(_a|_b)?\.|\.wq\.|\.query\."),
    ("attn_k", r"k_proj|attn_k\.|\.wk\.|\.key\.|kv_a_proj|kv_b_proj|attn_kv"),
    ("attn_v", r"v_proj|attn_v\.|\.wv\.|\.value\."),
    ("attn_o", r"o_proj|out_proj|attn_output|\.wo\.|attention\.dense|self_attn\.dense|attn\.c_proj"),
    ("mlp_gate", r"gate_proj|ffn_gate|\.w1\.|gate_up"),
    ("mlp_up", r"up_proj|ffn_up|\.w3\.|c_fc|fc1|dense_h_to_4h"),
    ("mlp_down", r"down_proj|ffn_down|\.w2\.|mlp\.c_proj|fc2|dense_4h_to_h"),
]
_ROLE_RULES = [(r, re.compile(p, re.I)) for r, p in _ROLE_RULES]

# (sensitivity, fixed minimum bits or None = use Config.min_bits).
# From the LLM quantization literature (llama.cpp k-quants, GPTQ/AWQ, HAWQ):
# v_proj and down_proj suffer more than q/k; embeddings and lm_head more still;
# a MoE router decides the whole path and stays at 8 bits.
ROLE_PARAMS = {
    "router": (4.0, 8),
    "lm_head": (2.0, 5),
    "embed": (1.5, 4),
    "attn_qkv": (1.1, None),
    "attn_q": (0.8, None),
    "attn_k": (0.8, None),
    "attn_v": (1.4, None),
    "attn_o": (1.1, None),
    "mlp_gate": (0.9, None),
    "mlp_up": (0.9, None),
    "mlp_down": (1.3, None),
    "other": (1.0, None),
}
_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|layer|h|blk|blocks|block)\.(\d+)\.")


def classify(name: str) -> str:
    for role, rx in _ROLE_RULES:
        if rx.search(name):
            return role
    return "other"


def layer_index(name: str):
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Plan items
# ---------------------------------------------------------------------------
@dataclass
class Option:
    key: str  # "q4" (scalar 4 bits) or "vq" (vector quantization)
    err: float  # relative squared error on the sample
    cost: float  # estimated stored bits per weight (entropy + side info)
    cb: object = None  # VQ codebook trained during analysis


@dataclass
class Item:
    model: int
    region: object
    role: str
    mode: str  # "q" (lossy), "split" (lossless planes), "raw" (opaque bytes)
    sens: float = 1.0
    min_bits: int = 3
    base: object = None  # (ModelFile, Region) of the base model, if any
    options: list = field(default_factory=list)
    choice: Option | None = None


def build_items(models, cfg: Config, base_index: dict | None = None) -> list:
    names = [r.name for m in models for r in m.regions]
    layers = [li for li in map(layer_index, names) if li is not None]
    n_layers = max(layers) + 1 if layers else 0
    tied = not any(classify(n) == "lm_head" for n in names)
    keep = [re.compile(k) for k in cfg.keep]
    items = []
    for mi, m in enumerate(models):
        for r in m.regions:
            role = classify(r.name)
            base = None
            if base_index:
                b = base_index.get(r.name)
                if b and b[1].dtype == r.dtype and b[1].shape == r.shape and b[1].nbytes == r.nbytes:
                    base = b
            if not r.is_float:
                items.append(Item(mi, r, role, "raw", base=base))
                continue
            quantizable = (not cfg.lossless and role != "norm" and len(r.shape) >= 2
                           and r.numel >= cfg.min_numel and not any(k.search(r.name) for k in keep))
            if not quantizable:
                items.append(Item(mi, r, role, "split", base=base))
                continue
            sens, mb = ROLE_PARAMS.get(role, ROLE_PARAMS["other"])
            if role == "embed" and tied:  # shared embedding is also the output head
                sens, mb = ROLE_PARAMS["lm_head"]
            low = r.name.lower()
            if ("expert" in low or "_exps" in low) and "shared" not in low and "shexp" not in low:
                sens *= 0.7  # each expert only sees part of the tokens
            li = layer_index(r.name)
            if li is not None and n_layers >= 8 and (li < 2 or li >= n_layers - 2):
                sens *= 1.5
            min_bits = max(mb or 0, cfg.min_bits)
            if base:  # the delta to a base is small: error vs W is tiny even at 2 bits
                min_bits = 2
            items.append(Item(mi, r, role, "q", sens, min_bits, base=base))
    return items


def _sample(m, r, gi, g):
    ev = elem_view(m.raw(r.offset, r.nbytes), r.dtype)
    return elems_to_f32(ev[(gi[:, None] * g + np.arange(g)).reshape(-1)], r.dtype)


def analyze(item: Item, models, cfg: Config):
    """Measure, on a sample of groups, the relative error and code entropy of
    every candidate encoding of the tensor."""
    r = item.region
    rng = np.random.default_rng(zlib.crc32(r.name.encode()) ^ cfg.seed)
    m = models[item.model]

    def sample(g, k_groups):
        G = r.numel // g
        k = min(G, k_groups)
        gi = np.sort(rng.choice(G, k, replace=False))
        x = _sample(m, r, gi, g)
        ref = float(np.square(x, dtype=np.float64).sum()) or 1e-30
        if item.base:
            x = x - _sample(item.base[0], item.base[1], gi, g)
        C.take_outliers(x, cfg.outliers)
        return x.reshape(k, g), ref

    side = cfg.outliers * 48.0
    bits_list = [b for b in cfg.candidates if b >= item.min_bits] or [8]
    if cfg.bits:
        bits_list = [max(cfg.bits, item.min_bits)]
    xg, ref = sample(cfg.group, cfg.sample_groups)
    sdt = C.scale_dtype(xg)
    for b in bits_list:
        q, _, _, err = C.quant_groups(xg, b, sdt)
        cost = min(float(b), C.code_entropy(q, 1 << b) + 0.03) + 2 * 8 * sdt().itemsize / cfg.group + side
        item.options.append(Option(f"q{b}", float(err.sum()) / ref, cost))
    if cfg.vq and not cfg.bits and item.min_bits <= 2:
        xg, ref = sample(C.VQ_GROUP, cfg.sample_groups * 2)
        sdt = C.scale_dtype(xg)
        cb = C.vq_train(xg, rng)
        codes, _, err = C.vq_encode(xg, cb, sdt)
        cost = (min(8.0, C.code_entropy(codes, C.VQ_K) + 0.03) / C.VQ_DIM
                + 8 * sdt().itemsize / C.VQ_GROUP + side + C.VQ_K * C.VQ_DIM * 16 / r.numel)
        item.options.append(Option("vq", float(err.sum()) / ref, cost, cb))


def allocate(items: list, cfg: Config, log=print):
    """Pick one option per tensor minimizing sum(sens * rel_error) subject to
    sum(numel * cost) <= bpw * numel. Greedy on marginal gain (error avoided
    per bit spent), jumping to whichever higher option has the best ratio."""
    qs = [it for it in items if it.mode == "q"]
    if not qs:
        return
    for it in qs:
        it.options.sort(key=lambda o: o.cost)
        it.choice = it.options[0]
    if cfg.bits:
        return
    total = sum(it.region.numel for it in qs)
    budget = cfg.bpw * total
    used = sum(it.region.numel * it.choice.cost for it in qs)
    if used > budget:
        log(f"warning: {cfg.bpw} bits/weight is below the minimum possible "
            f"({used / total:.2f}); using the minimum.")
    heap, version = [], [0] * len(qs)

    def push(i):
        it = qs[i]
        cur, best = it.choice, None
        if cur.err <= cfg.err_floor:
            return
        for o in it.options:
            dc = it.region.numel * (o.cost - cur.cost)
            if dc <= 0 or o.err >= cur.err or used + dc > budget:
                continue
            ratio = it.sens * (cur.err - o.err) / dc
            if best is None or ratio > best[0]:
                best = (ratio, o, dc)
        if best:
            heapq.heappush(heap, (-best[0], i, version[i], best[1].key, best[2]))

    for i in range(len(qs)):
        push(i)
    while heap:
        _, i, ver, key, dc = heapq.heappop(heap)
        if ver != version[i]:
            continue
        if used + dc > budget:
            push(i)  # look for a smaller upgrade that still fits
            continue
        qs[i].choice = next(o for o in qs[i].options if o.key == key)
        version[i] += 1
        used += dc
        push(i)


def plan_rows(items: list) -> list:
    """Summary per (role, mode): [role, mode, tensors, params, avg_bits, err]."""
    acc = {}
    for it in items:
        d = acc.setdefault((it.role, it.mode), [0, 0, 0.0, 0.0, {}])
        n = it.region.numel if it.region.is_float else it.region.nbytes
        d[0] += 1
        d[1] += n
        if it.mode == "q":
            d[2] += n * it.choice.cost
            d[3] += n * it.choice.err
            d[4][it.choice.key] = d[4].get(it.choice.key, 0) + 1
    rows = []
    for (role, mode), (cnt, n, c, e, keys) in sorted(acc.items()):
        if mode == "q":
            mix = " ".join(f"{k}x{v}" for k, v in sorted(keys.items()))
            rows.append([role, mix, cnt, n, c / n, e / n])
        else:
            rows.append([role, "lossless" if mode == "split" else "zstd", cnt, n, None, 0.0])
    return rows


def format_plan(items: list, cfg: Config) -> str:
    lines = [f"{'role':<10} {'encoding':<16} {'tensors':>7} {'params/bytes':>14} {'bits/w':>7} {'rel.err':>9}"]
    for role, mode, cnt, n, bits, err in plan_rows(items):
        b = f"{bits:7.2f}" if bits is not None else f"{'-':>7}"
        e = f"{err:9.5f}" if bits is not None else f"{'exact':>9}"
        lines.append(f"{role:<10} {mode:<16} {cnt:>7} {n:>14,} {b} {e}")
    qs = [it for it in items if it.mode == "q"]
    if qs:
        n = sum(it.region.numel for it in qs)
        est = sum(it.region.numel * it.choice.cost for it in qs) / n
        err = sum(it.region.numel * it.choice.err for it in qs) / n
        lines.append(f"\nquantized part: {n:,} weights, ~{est:.2f} bits/weight, mean rel. error {err:.5f}")
    if any(it.base for it in items):
        lines.append(f"delta vs base model: {sum(1 for it in items if it.base)} tensors matched")
    return "\n".join(lines)
