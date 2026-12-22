#!/usr/bin/env python3
"""Convert meta-models/Muse-Glimmer-1.5-30B-assistant (DFlash2DraftModel) to GaudiInfer .g2w pack.

Usage:
    python3 tools/convert_muse15_dflash2.py <dflash2_dir> <out.g2w>

FP8 (fp8_143_per_row) is enabled by default as required by the Muse15DFlash2 Gaudi2 runtime
(--fp8 is still accepted as a no-op for backwards compatibility).
"""
import argparse
import json
import os
import struct
import time
import numpy as np

from convert_muse15 import quant_rows_fp8_143

ALIGN = 4096
DATA_START = 1 << 16


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        base = 8 + n
        out = {}
        for k, info in hdr.items():
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            dt = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16}[info["dtype"]]
            out[k] = np.frombuffer(raw, dt).reshape(info["shape"]).copy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument(
        "--fp8",
        action="store_true",
        default=True,
        help="Quantize draft linear projections to Gaudi2 fp8_143 per-row (default, required by Muse15DFlash2 runtime)",
    )
    ap.add_argument(
        "--bf16",
        dest="fp8",
        action="store_false",
        help="Keep draft linear projections in BF16 (experimental; unsupported by Muse15DFlash2 runtime)",
    )
    args = ap.parse_args()
    if not args.fp8:
        print("WARNING: --bf16 drafter packs are not supported by the Muse15DFlash2 Gaudi2 runtime (use default FP8).")

    t0 = time.time()
    cfg = json.load(open(os.path.join(args.model_dir, "config.json")))
    dc = cfg["dflash_config"]
    L = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    F = int(cfg["intermediate_size"])
    NH = int(cfg["num_attention_heads"])
    KV = int(cfg["num_key_value_heads"])
    D = int(cfg["head_dim"])

    st = load_safetensors(os.path.join(args.model_dir, "model.safetensors"))
    tensors = []
    qstats = []

    def add_bf16(name, arr):
        tensors.append((name, "bf16", np.ascontiguousarray(arr, dtype=np.uint16)))

    def add_lin(name, parts):
        if not args.fp8:
            add_bf16(name, np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])
            return
        cs, ss = [], []
        for idx, p in enumerate(parts):
            c, s, rel, _ = quant_rows_fp8_143(p)
            cs.append(c)
            ss.append(s)
            qstats.append((f"{name}[{idx}]", rel))
        tensors.append((name + ".w", "f8", np.ascontiguousarray(np.concatenate(cs, axis=0))))
        tensors.append((name + ".s", "f32", np.ascontiguousarray(np.concatenate(ss, axis=0))))

    add_bf16("fc", st["fc.weight"])  # Keep BF16: takes BF16 target taps directly without quant pass!
    add_bf16("hidden_norm", st["hidden_norm.weight"])
    add_bf16("norm", st["norm.weight"])
    add_bf16("sel.hproj", st["candidate_selector.hidden_projection.weight"])
    add_bf16("sel.pred", st["candidate_selector.predecessor_codebook"])
    add_bf16("sel.succ", st["candidate_selector.successor_codebook"])

    ctx_kv_parts = []
    for i in range(L):
        p = f"layers.{i}."
        q = st[p + "self_attn.q_proj.weight"]
        k = st[p + "self_attn.k_proj.weight"]
        v = st[p + "self_attn.v_proj.weight"]
        ctx_kv_parts.append(k)
        ctx_kv_parts.append(v)
        add_bf16(f"L{i}.in_norm", st[p + "input_layernorm.weight"])
        add_bf16(f"L{i}.post_norm", st[p + "post_attention_layernorm.weight"])
        add_bf16(f"L{i}.aconv_bk", st[p + "attention_conv.base_kernel"])
        add_bf16(f"L{i}.aconv_kp", st[p + "attention_conv.kernel_projection.weight"])
        add_bf16(f"L{i}.mconv_bk", st[p + "mlp_conv.base_kernel"])
        add_bf16(f"L{i}.mconv_kp", st[p + "mlp_conv.kernel_projection.weight"])
        add_lin(f"L{i}.qkv", [q, k, v])
        add_bf16(f"L{i}.q_norm", st[p + "self_attn.q_norm.weight"])
        add_bf16(f"L{i}.k_norm", st[p + "self_attn.k_norm.weight"])
        add_lin(f"L{i}.o", [st[p + "self_attn.o_proj.weight"]])
        add_lin(f"L{i}.gu", [st[p + "mlp.gate_proj.weight"], st[p + "mlp.up_proj.weight"]])
        add_lin(f"L{i}.dn", [st[p + "mlp.down_proj.weight"]])

    add_lin("ctx_kv", ctx_kv_parts)

    entries = {}
    offset = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.seek(DATA_START)
        for name, dtype, arr in tensors:
            raw = arr.tobytes()
            pad = (-offset) % ALIGN
            if pad:
                f.write(b"\0" * pad)
                offset += pad
            entries[name] = {"dtype": dtype, "shape": list(arr.shape), "offset": offset, "bytes": len(raw)}
            f.write(raw)
            offset += len(raw)
        pad = (-offset) % ALIGN
        if pad:
            f.write(b"\0" * pad)
            offset += pad
        header = {
            "format": "g2e-weights-1",
            "model_type": "muse15_dflash2",
            "pack_version": 1,
            "model": os.path.basename(os.path.normpath(args.model_dir)),
            "quant": "fp8_143_per_row" if args.fp8 else "bf16",
            "layers": L,
            "hidden": H,
            "intermediate": F,
            "heads": NH,
            "kv_heads": KV,
            "head_dim": D,
            "vocab": int(cfg["vocab_size"]),
            "sliding_window": int(cfg.get("sliding_window", 2048)),
            "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
            "rope_theta": float(cfg.get("rope_parameters", {}).get("rope_theta", 500000.0)),
            "block_size": int(dc["block_size"]),
            "conv_group_size": int(dc["conv_group_size"]),
            "conv_kernel_size": int(dc["conv_kernel_size"]),
            "mask_token_id": int(dc["mask_token_id"]),
            "selector_rank": int(dc["selector_rank"]),
            "selector_top_k": int(dc["selector_top_k"]),
            "target_layer_ids": [int(x) for x in dc["target_layer_ids"]],
            "data_start": DATA_START,
            "data_bytes": offset,
            "tensors": entries,
        }
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        assert len(hb) + 16 <= DATA_START
        f.seek(0)
        f.write(b"G2EW0001")
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)

    if qstats:
        rels = [r for _, r in qstats]
        print(f"Draft FP8_143 stats ({len(rels)} matrices): mean_rel_l2={np.mean(rels):.5f} max={np.max(rels):.5f}")
    print(f"DONE {args.out}: {(DATA_START + offset) / (1024**3):.2f} GiB in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
