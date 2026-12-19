"""Synthetic Llama-like models (safetensors and GGUF) for tests and demos."""
import json
import struct
import sys

import numpy as np


def bf16(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def llama_tensors(d=256, ff=704, layers=4, vocab=4003, kv=64, seed=1):
    rng = np.random.default_rng(seed)

    def w(*shape, std=0.02):
        x = rng.standard_t(5, size=shape).astype(np.float32) * std  # heavy tails
        flat = x.reshape(-1)
        flat[rng.choice(flat.size, max(1, flat.size // 20000), replace=False)] *= 40  # "super weights"
        return x

    t = {"model.embed_tokens.weight": w(vocab, d)}
    for i in range(layers):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = 1 + 0.1 * rng.standard_normal(d).astype(np.float32)
        t[p + "self_attn.q_proj.weight"] = w(d, d)
        t[p + "self_attn.k_proj.weight"] = w(kv, d)
        t[p + "self_attn.v_proj.weight"] = w(kv, d)
        t[p + "self_attn.o_proj.weight"] = w(d, d)
        t[p + "post_attention_layernorm.weight"] = 1 + 0.1 * rng.standard_normal(d).astype(np.float32)
        t[p + "mlp.gate_proj.weight"] = w(ff, d)
        t[p + "mlp.up_proj.weight"] = w(ff, d)
        t[p + "mlp.down_proj.weight"] = w(d, ff)
    t["model.norm.weight"] = np.ones(d, np.float32)
    t["lm_head.weight"] = w(vocab, d)
    return t


def finetune(tensors, rel=0.01, seed=5, frozen=("embed",)):
    rng = np.random.default_rng(seed)
    return {k: v if any(f in k for f in frozen) else v + v * rng.normal(0, rel, v.shape).astype(np.float32)
            for k, v in tensors.items()}


def write_safetensors(path, tensors, dtype="BF16"):
    header, blobs, off = {"__metadata__": {"format": "pt"}}, [], 0
    for k, v in tensors.items():
        b = (bf16(v) if dtype == "BF16" else v.astype({"F16": "<f2", "F32": "<f4"}[dtype])).tobytes()
        header[k] = {"dtype": dtype, "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * ((-len(h)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def write_gguf(path, tensors, alignment=32):
    """Minimal GGUF v3: BF16 matrices, F32 vectors, plus one opaque Q8_0 tensor."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    entries = []
    for k, v in tensors.items():
        name = (k.replace("model.layers.", "blk.").replace("self_attn.q_proj", "attn_q")
                .replace("self_attn.k_proj", "attn_k").replace("self_attn.v_proj", "attn_v")
                .replace("self_attn.o_proj", "attn_output").replace("mlp.gate_proj", "ffn_gate")
                .replace("mlp.up_proj", "ffn_up").replace("mlp.down_proj", "ffn_down")
                .replace("input_layernorm", "attn_norm").replace("post_attention_layernorm", "ffn_norm")
                .replace("model.embed_tokens", "token_embd").replace("model.norm", "output_norm")
                .replace("lm_head", "output"))
        if v.ndim == 1:
            entries.append((name, v.shape, 0, v.astype("<f4").tobytes()))
        else:
            entries.append((name, v.shape, 30, bf16(v).tobytes()))
    rng = np.random.default_rng(3)
    q8 = rng.integers(0, 256, 34 * 64, dtype=np.uint8).tobytes()  # 64 blocks of Q8_0 (34 bytes each)
    entries.append(("blk.0.extra_q8.weight", (32, 64), 8, q8))

    kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
    kv += s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", alignment)
    kv += s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", 3)
    kv += s("a") + s("bb") + s("ccc")
    infos, data = b"", b""
    for name, shape, t, blob in entries:
        data += b"\0" * ((-len(data)) % alignment)
        dims = list(reversed(shape))
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<I", t) + struct.pack("<Q", len(data))
        data += blob
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(entries)) + struct.pack("<Q", 3) + kv + infos
    head += b"\0" * ((-len(head)) % alignment)
    with open(path, "wb") as f:
        f.write(head + data + b"\0" * 7)  # trailing padding exercises the "tail" path


if __name__ == "__main__":
    write_safetensors(sys.argv[1], llama_tensors(d=512, ff=1408, vocab=8003, kv=128))
