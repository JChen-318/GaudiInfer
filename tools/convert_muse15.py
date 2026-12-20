#!/usr/bin/env python3
"""Convert meta-models/Muse-Glimmer-1.5-30B (BF16) into a Gaudi2 g2e weight pack (.g2w).

Single-pass BF16 -> Gaudi2 native fp8_143 (max = 240.0, per-output-row F32 scale) quantization,
avoiding the double-quantization error of re-quantizing a community block-128 E4M3FN checkpoint.

Usage:
    python3 tools/convert_muse15.py <model_dir> <out.g2w> [--workers 8] [--kv-bf16] [--bf16-all] [--limit-layers L]

Pack layout ("G2EW0001", 4096-aligned tensors starting at DATA_START = 4 MiB):
  - embed          bf16 [202048, 6656]   (raw; weight-less RMSNorm applied at target input, raw fed to DFlash2)
  - lm_head        bf16 [202048, 6656]   (kept BF16 for exact logits & tanh softcap)
  - final_norm     bf16 [6656]           (standard RMSNorm: x_norm * w, eps = rms_norm_eps)
  Per layer i in [0, 52):
    - L{i}.in_norm        bf16 [6656]    (CenteredRMSNorm: 1 + w, eps = rms_norm_eps = 1e-5)
    - L{i}.post_attn_norm bf16 [6656]    (CenteredRMSNorm: 1 + w, eps = post_norm_eps = 1e-8)
    - L{i}.pre_ffn_norm   bf16 [6656]    (CenteredRMSNorm: 1 + w, eps = rms_norm_eps = 1e-5)
    - L{i}.post_ffn_norm  bf16 [6656]    (CenteredRMSNorm: 1 + w, eps = post_norm_eps = 1e-8)
    - L{i}.qkvg.{w,s}     f8   [8704, 6656] + f32 [8704]   ([q(4096); k(256); v(256); gate(4096)])
                          (or with --kv-bf16: L{i}.qg.{w,s} [8192,6656] + L{i}.kv bf16 [512,6656])
    - L{i}.o.{w,s}        f8   [6656, 4096] + f32 [6656]
    - L{i}.gate_up.{w,s}  f8   [39936, 6656] + f32 [39936] ([gate_proj(19968); up_proj(19968)])
    - L{i}.down.{w,s}     f8   [6656, 19968] + f32 [6656]
"""
import argparse
import json
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ALIGN = 4096
DATA_START = 4 << 20
FP8_MAX = 240.0


def bf16_round(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


def from_bf16_bits(b):
    return (np.asarray(b, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def _build_fp8_143_lut():
    lut = np.zeros(256, np.float32)
    for v in range(256):
        s, e, m = v >> 7, (v >> 3) & 15, v & 7
        if e == 0:
            x = (m / 8.0) * (2.0 ** -6)
        else:
            x = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[v] = -x if s else x
    return lut


FP8_143 = _build_fp8_143_lut()


def to_fp8_143(x):
    """float32 -> uint8 Gaudi2 fp8_143 (bias 7), RNE, saturating at +-240.0 (code 0x77)."""
    x = np.asarray(x, np.float32)
    sign = (np.signbit(x).astype(np.uint8) << np.uint8(7))
    a = np.minimum(np.abs(x), np.float32(FP8_MAX))
    u = a.view(np.uint32)
    r = (u + np.uint32(0x7FFFF) + ((u >> np.uint32(20)) & np.uint32(1))) & np.uint32(0xFFF00000)
    exp = (r >> np.uint32(23)).astype(np.int32) - 127 + 7
    man = ((r >> np.uint32(20)) & np.uint32(7)).astype(np.int32)
    normal = np.clip(exp, 0, 15) * 8 + man
    sub = np.rint(a * np.float32(512.0)).astype(np.int32)
    code = np.where(a < np.float32(2.0 ** -6), sub, normal)
    code = np.minimum(code, 0x77).astype(np.uint8)
    return code | sign


def quant_rows_fp8_143(w_bf16_u16):
    """Quantize BF16 [N, K] directly to Gaudi2 fp8_143 [N, K] + F32 per-row scale [N].
    Returns (codes u8, scales f32, rel_l2 float, max_abs_err float).
    """
    w = from_bf16_bits(w_bf16_u16)
    peak = np.abs(w).max(axis=1)
    scale = np.maximum(peak, np.float32(1e-8)) / np.float32(FP8_MAX)
    inv = np.float32(1.0) / scale
    codes = to_fp8_143(w * inv[:, None])
    # Measure exact reconstruction error against original BF16
    deq = FP8_143[codes] * scale[:, None]
    diff = deq - w
    wn = float(np.linalg.norm(w))
    rel_l2 = float(np.linalg.norm(diff)) / wn if wn > 0 else 0.0
    max_err = float(np.abs(diff).max())
    return codes, scale.astype(np.float32), rel_l2, max_err


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self.where = {}
        idx_path = os.path.join(root, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            shards = sorted(set(json.load(open(idx_path))["weight_map"].values()))
        else:
            shards = sorted(f for f in os.listdir(root) if f.endswith(".safetensors"))
        for f in shards:
            with open(os.path.join(root, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            for name, info in h.items():
                self.where[name] = (f, 8 + n, info)

    def get_bf16(self, name):
        f, base, info = self.where[name]
        assert info["dtype"] == "BF16", f"{name}: expected BF16, got {info['dtype']}"
        a, b = info["data_offsets"]
        with open(os.path.join(self.root, f), "rb") as fh:
            fh.seek(base + a)
            buf = fh.read(b - a)
        return np.frombuffer(buf, np.uint16).reshape(info["shape"]).copy()


CKPT = None


def _init(root):
    global CKPT
    CKPT = Checkpoint(root)


def run_job(job):
    kind = job[0]
    if kind == "bf16":
        _, out_name, parts = job
        arrs = [CKPT.get_bf16(p) for p in parts]
        arr = np.concatenate(arrs, axis=0) if len(arrs) > 1 else arrs[0]
        return [(out_name, "bf16", np.ascontiguousarray(arr))], []
    if kind == "fp8":
        _, out_name, parts = job
        codes, scales, stats = [], [], []
        for p in parts:
            w = CKPT.get_bf16(p)
            c, s, rel, mx = quant_rows_fp8_143(w)
            codes.append(c)
            scales.append(s)
            stats.append((p, rel, mx))
        return [
            (out_name + ".w", "f8", np.ascontiguousarray(np.concatenate(codes, axis=0))),
            (out_name + ".s", "f32", np.ascontiguousarray(np.concatenate(scales, axis=0))),
        ], stats
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--kv-bf16", action="store_true", help="Keep k_proj/v_proj in BF16 (0.33 GiB total)")
    ap.add_argument("--bf16-all", action="store_true", help="Keep all target projections in BF16 (reference)")
    ap.add_argument("--limit-layers", type=int, default=0)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model_dir, "config.json")))
    tc = cfg["text_config"]
    L = int(tc["num_hidden_layers"])
    if args.limit_layers > 0:
        L = min(L, args.limit_layers)

    pre = "model.language_model."
    jobs = [
        ("bf16", "embed", [pre + "embed_tokens.weight"]),
        ("bf16", "final_norm", [pre + "norm.weight"]),
        ("bf16", "lm_head", ["lm_head.weight"]),
    ]

    proj_kind = "bf16" if args.bf16_all else "fp8"
    for i in range(L):
        p = f"{pre}layers.{i}."
        o = f"L{i}."
        jobs.append(("bf16", o + "in_norm", [p + "input_layernorm.weight"]))
        jobs.append(("bf16", o + "post_attn_norm", [p + "post_attention_layernorm.weight"]))
        jobs.append(("bf16", o + "pre_ffn_norm", [p + "pre_feedforward_layernorm.weight"]))
        jobs.append(("bf16", o + "post_ffn_norm", [p + "post_feedforward_layernorm.weight"]))
        a = p + "self_attn."
        if args.kv_bf16 and not args.bf16_all:
            jobs.append(("fp8", o + "qg", [a + "q_proj.weight", a + "gate_proj.weight"]))
            jobs.append(("bf16", o + "kv", [a + "k_proj.weight", a + "v_proj.weight"]))
        else:
            jobs.append((proj_kind, o + "qkvg", [a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight", a + "gate_proj.weight"]))
        jobs.append((proj_kind, o + "o", [a + "o_proj.weight"]))
        m = p + "mlp."
        jobs.append((proj_kind, o + "gate_up", [m + "gate_proj.weight", m + "up_proj.weight"]))
        jobs.append((proj_kind, o + "down", [m + "down_proj.weight"]))

    t0 = time.time()
    entries = {}
    all_stats = []
    offset = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f, ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.model_dir,)) as ex:
        f.seek(DATA_START)
        for done, (outs, stats) in enumerate(ex.map(run_job, jobs), 1):
            for name, dtype, arr in outs:
                raw = arr.tobytes()
                pad = (-offset) % ALIGN
                if pad:
                    f.write(b"\0" * pad)
                    offset += pad
                entries[name] = {
                    "dtype": dtype,
                    "shape": list(arr.shape),
                    "offset": offset,
                    "bytes": len(raw),
                }
                f.write(raw)
                offset += len(raw)
            all_stats.extend(stats)
            if done % 40 == 0 or done == len(jobs):
                print(f"  [{done:3d}/{len(jobs)}] wrote {offset / (1024**3):.2f} GiB ({time.time() - t0:.1f}s)", flush=True)

        pad = (-offset) % ALIGN
        if pad:
            f.write(b"\0" * pad)
            offset += pad

        gen_cfg = {}
        gc_path = os.path.join(args.model_dir, "generation_config.json")
        if os.path.exists(gc_path):
            gen_cfg = json.load(open(gc_path))

        header = {
            "format": "g2e-weights-1",
            "model_type": "muse15",
            "pack_version": 1,
            "model": os.path.basename(os.path.normpath(args.model_dir)),
            "quant": "bf16" if args.bf16_all else "fp8_143_per_row",
            "kv_bf16": bool(args.kv_bf16),
            "layers": L,
            "hidden": int(tc["hidden_size"]),
            "intermediate": int(tc["intermediate_size"]),
            "heads": int(tc["num_attention_heads"]),
            "kv_heads": int(tc["num_key_value_heads"]),
            "head_dim": int(tc["head_dim"]),
            "vocab": int(tc["vocab_size"]),
            "sliding_window": int(tc.get("sliding_window", 2048)),
            "max_position_embeddings": int(tc.get("max_position_embeddings", 1048576)),
            "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-5)),
            "post_norm_eps": float(tc.get("post_norm_eps", 1e-8)),
            "qk_scale_factor": float(tc.get("qk_scale_factor", 1.0)),
            "output_multiplier": float(tc.get("output_multiplier", 1.0)),
            "final_logit_softcapping": float(tc.get("final_logit_softcapping", 0.0) or 0.0),
            "layer_types": tc["layer_types"][:L],
            "layer_rope_theta": tc["layer_rope_theta"][:L],
            "rope_theta": float(tc.get("rope_parameters", {}).get("rope_theta", 500000.0)),
            "bos_token_id": int(tc.get("bos_token_id", 200000)),
            "eos_token_ids": gen_cfg.get("eos_token_id", [tc.get("eos_token_id", 200001)]),
            "pad_token_id": int(tc.get("pad_token_id", 200018)),
            "data_start": DATA_START,
            "data_bytes": offset,
            "tensors": entries,
        }
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        assert len(hb) + 16 <= DATA_START, f"Header too large: {len(hb)}"
        f.seek(0)
        f.write(b"G2EW0001")
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)

    if all_stats:
        rels = [s[1] for s in all_stats]
        print(f"FP8_143 per-row quant stats ({len(rels)} tensors): mean_rel_l2={np.mean(rels):.5f} min={np.min(rels):.5f} max={np.max(rels):.5f}")
        by_type = {}
        for name, rel, mx in all_stats:
            key = ".".join(name.split(".")[-3:-1])
            by_type.setdefault(key, []).append(rel)
        for k in sorted(by_type):
            vs = by_type[k]
            print(f"  {k:28s} mean_rel_l2={np.mean(vs):.5f} max={np.max(vs):.5f}")
        top = sorted(all_stats, key=lambda x: -x[1])[:5]
        print("  Worst 5:", [(n.replace("model.language_model.", ""), round(r, 5)) for n, r, _ in top])
    print(f"DONE {args.out}: {(DATA_START + offset) / (1024**3):.2f} GiB in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
