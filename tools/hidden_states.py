#!/usr/bin/env python3
"""Write a Llama-style model's final hidden states, for measuring the prescreen.

    python3 tools/hidden_states.py MODEL_DIR OUT.f32 [N_TOKENS]

Needs numpy (the only file in this repository that does). MODEL_DIR holds a
`config.json` and one `model.safetensors` of a Llama-architecture model with
bfloat16 weights, such as SmolLM2-135M-Instruct. The input is a fixed sequence
of token ids, so no tokenizer is needed: ids 1000, 1001, ... (N_TOKENS of them,
256 by default). The model is run with full causal attention, and the hidden
state after the final RMSNorm is written one token per row, in token order.
Each row contains hidden_size little-endian binary32 values without a header.
These are the vectors read by tools/measure_argmax.c for vocabulary projection.
This tool uses split-half rotary embeddings with a top-level rope_theta and
supports ordinary positions or a constant linear rope_scaling factor.
"""
import json
import math
import os
import struct
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        length = f.read(8)
        if len(length) != 8:
            raise ValueError("missing safetensors header length")
        n = struct.unpack("<Q", length)[0]
        if n == 0 or n > 100_000_000 or n > os.fstat(f.fileno()).st_size - 8:
            raise ValueError("invalid safetensors header length")
        hdr = json.loads(f.read(n))
    base = 8 + n
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, m in hdr.items():
        if k == "__metadata__":
            continue
        if m["dtype"] != "BF16":
            raise SystemExit(f"{k}: dtype {m['dtype']}, expected BF16")
        s, e = m["data_offsets"]
        shape = m["shape"]
        if any(type(v) is not int or v < 0 for v in (s, e, *shape)) or not (
            0 <= s <= e <= len(buf)-base and e-s == 2*math.prod(shape)
        ):
            raise ValueError(f"{k}: invalid tensor range or shape")
        raw = np.frombuffer(buf[base + s:base + e], dtype="<u2")
        out[k] = (raw.astype(np.uint32) << 16).view(np.float32).reshape(m["shape"])
    return out


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    mdir, out_path = argv[0], argv[1]
    T = int(argv[2]) if len(argv) > 2 else 256
    if T <= 0:
        raise ValueError("N_TOKENS must be positive")
    with open(os.path.join(mdir, "config.json"), encoding="utf-8") as config:
        cfg = json.load(config)
    L, d, H, KV = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    if min(d, H, KV) <= 0 or L < 0:
        raise ValueError("expected positive model dimensions and a nonnegative layer count")
    hd, eps = d // H, cfg["rms_norm_eps"]
    if d % H or H % KV or hd % 2:
        raise ValueError("expected complete attention heads and even rotary width")
    if cfg.get("rope_interleaved") or cfg.get("rope_parameters") is not None:
        raise ValueError("expected split-half rotary embeddings configured with rope_theta and rope_scaling")
    theta = cfg["rope_theta"]
    rotary_scale = 1
    scaling = cfg.get("rope_scaling")
    if scaling is not None:
        if not isinstance(scaling, dict):
            raise ValueError("expected a rotary scaling configuration")
        mode = scaling.get("rope_type", scaling.get("type"))
        if mode == "linear":
            rotary_scale = scaling.get("factor")
            if (type(rotary_scale) not in (int, float) or not math.isfinite(rotary_scale)
                    or rotary_scale <= 0):
                raise ValueError("linear rotary scaling requires a positive finite factor")
        elif mode != "default":
            raise ValueError(f"unsupported rotary scaling mode: {mode!r}")
    w = load(os.path.join(mdir, "model.safetensors"))

    def rms(x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g

    def rope(x, pos):
        half = hd // 2
        inv = np.float32(1.0) / (np.float32(theta) ** (np.arange(0, half, dtype=np.float32) / np.float32(half)))
        ang = np.outer(pos, inv).astype(np.float32)
        c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], -1).astype(np.float32)

    ids = np.arange(1000, 1000 + T)
    if 1000 + T > len(w["model.embed_tokens.weight"]):
        raise ValueError("requested token IDs exceed the embedding vocabulary")
    pos = np.arange(T, dtype=np.float32) / np.float32(rotary_scale)
    x = w["model.embed_tokens.weight"][ids]
    mask = np.tril(np.ones((T, T), dtype=bool))
    for l in range(L):
        p = f"model.layers.{l}."
        h = rms(x, w[p + "input_layernorm.weight"])
        q = (h @ w[p + "self_attn.q_proj.weight"].T).reshape(T, H, hd)
        k = (h @ w[p + "self_attn.k_proj.weight"].T).reshape(T, KV, hd)
        v = (h @ w[p + "self_attn.v_proj.weight"].T).reshape(T, KV, hd)
        q, k = rope(q, pos), rope(k, pos)
        k = np.repeat(k, H // KV, axis=1)
        v = np.repeat(v, H // KV, axis=1)
        att = np.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
        att = np.where(mask[None], att, -1e30)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", att, v).reshape(T, d) @ w[p + "self_attn.o_proj.weight"].T
        x = x + o
        h = rms(x, w[p + "post_attention_layernorm.weight"])
        g = h @ w[p + "mlp.gate_proj.weight"].T
        u = h @ w[p + "mlp.up_proj.weight"].T
        x = x + ((g / (1 + np.exp(-g))) * u) @ w[p + "mlp.down_proj.weight"].T
    x = rms(x, w["model.norm.weight"]).astype(np.float32)
    x.astype("<f4").tofile(out_path)
    print(f"{T} hidden states of {d} float32 values written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
