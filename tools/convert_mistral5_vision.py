"""Pack the Pixtral vision tower of a Mistral 5 Nano checkpoint into a g2e weight pack (.g2w).

    python3 tools/convert_mistral5_vision.py <model_dir> <out.g2w>

Reads `params.json` and `consolidated.safetensors.index.json` (or `consolidated.safetensors`) from <model_dir>
and packs all 276 BF16 vision tensors (`vision.patch_conv`, `vision.ln_pre`, `vision.layers.{0..29}.*`,
`pre_mm_projector_norm`, `patch_merger.merging_layer`, `vision_language_adapter.{w_in,w_out}`) into the
standard G2EW0001 format expected by `g2e::NemochonkVision` / `g2e_mistral5_server --vision-pack`.
"""
import argparse
import glob
import json
import os
import struct
import sys

ALIGN = 4096
DATA_START = 4 << 20


def load_weight_index(src):
    for idx_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        idx_path = os.path.join(src, idx_name)
        if os.path.isfile(idx_path):
            return json.load(open(idx_path, "r", encoding="utf-8"))["weight_map"]
    shards = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    if not shards:
        raise SystemExit(f"no safetensors files found in {src}")
    wm = {}
    for sh in shards:
        base = os.path.basename(sh)
        with open(sh, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k in hdr:
            if k != "__metadata__":
                wm[k] = base
    return wm


def build_vision_config(params):
    v = params.get("vision_encoder") or {}
    if not v:
        raise SystemExit("params.json has no vision_encoder section")
    hidden = int(v.get("hidden_size", 2048))
    heads = int(v.get("num_attention_heads", 16))
    return {
        "hidden_size": hidden,
        "num_hidden_layers": int(v.get("num_hidden_layers", 30)),
        "num_attention_heads": heads,
        "head_dim": int(v.get("head_dim", hidden // heads)),
        "intermediate_size": int(v.get("intermediate_size", 6144)),
        "num_channels": int(v.get("num_channels", 3)),
        "image_size": int(v.get("image_size", 1540)),
        "max_image_size": int(v.get("max_image_size", v.get("image_size", 1540))),
        "patch_size": int(v.get("patch_size", 14)),
        "spatial_merge_size": int(v.get("spatial_merge_size", 2)),
        "rope_theta": float(v.get("rope_theta", 10000.0)),
        "mm_projector_id": str(v.get("mm_projector_id", "patch_merge")),
        "adapter_dim": int(params.get("dim", 3072)),
        "add_pre_mm_projector_layer_norm": bool(v.get("add_pre_mm_projector_layer_norm", True)),
        "adapter_bias": bool(v.get("adapter_bias", False)),
        "projector_gelu_tanh_approximate": bool(v.get("projector_gelu_tanh_approximate", True)),
        "image_token_id": int(v.get("image_token_id", 10)),
        "image_break_token_id": int(v.get("image_break_token_id", 12)),
        "image_end_token_id": int(v.get("image_end_token_id", 13)),
    }


def tensor_spec(depth):
    pairs = [
        ("patch_merger.merging_layer.weight", "patch_merger.merging_layer"),
        ("pre_mm_projector_norm.weight", "pre_mm_projector_norm"),
        ("vision_encoder.ln_pre.weight", "vision.ln_pre"),
        ("vision_encoder.patch_conv.weight", "vision.patch_conv"),
    ]
    for L in range(depth):
        src_p = f"vision_encoder.transformer.layers.{L}."
        dst_p = f"vision.layers.{L}."
        pairs += [
            (src_p + "attention.wk.weight", dst_p + "wk"),
            (src_p + "attention.wo.weight", dst_p + "wo"),
            (src_p + "attention.wq.weight", dst_p + "wq"),
            (src_p + "attention.wv.weight", dst_p + "wv"),
            (src_p + "attention_norm.weight", dst_p + "attn_norm"),
            (src_p + "feed_forward.w1.weight", dst_p + "w1"),
            (src_p + "feed_forward.w2.weight", dst_p + "w2"),
            (src_p + "feed_forward.w3.weight", dst_p + "w3"),
            (src_p + "ffn_norm.weight", dst_p + "ffn_norm"),
        ]
    pairs += [
        ("vision_language_adapter.w_in.weight", "vision_language_adapter.w_in"),
        ("vision_language_adapter.w_out.weight", "vision_language_adapter.w_out"),
    ]
    return pairs


def main():
    ap = argparse.ArgumentParser(description="Convert Mistral 5 Pixtral vision weights to .g2w")
    ap.add_argument("model_dir", help="HuggingFace / Mistral checkpoint directory (containing params.json)")
    ap.add_argument("out", help="Output .g2w vision weight pack path")
    args = ap.parse_args()

    src, out = args.model_dir, args.out
    params_path = os.path.join(src, "params.json")
    if not os.path.isfile(params_path):
        raise SystemExit(f"missing {params_path}")
    params = json.load(open(params_path, "r", encoding="utf-8"))
    vcfg = build_vision_config(params)
    depth = vcfg["num_hidden_layers"]
    wm = load_weight_index(src)

    files = {}

    def read_bf16(src_name):
        if src_name not in wm:
            raise SystemExit(f"missing tensor in checkpoint: {src_name}")
        fn = os.path.join(src, wm[src_name])
        if fn not in files:
            f = open(fn, "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            files[fn] = (f, json.loads(f.read(n)), 8 + n)
        f, hdr, base = files[fn]
        info = hdr[src_name]
        if info["dtype"] != "BF16":
            raise SystemExit(f"{src_name}: expected BF16, got {info['dtype']}")
        a, b = info["data_offsets"]
        f.seek(base + a)
        raw = f.read(b - a)
        if len(raw) != b - a:
            raise SystemExit(f"{src_name}: short read ({len(raw)} != {b - a})")
        return info["shape"], raw

    out_dir = os.path.dirname(os.path.abspath(out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    entries, offset = {}, 0
    try:
        with open(out, "wb") as o:
            o.seek(DATA_START)
            for src_name, dst_name in tensor_spec(depth):
                shape, raw = read_bf16(src_name)
                pad = (-offset) % ALIGN
                if pad:
                    o.write(b"\0" * pad)
                    offset += pad
                entries[dst_name] = {
                    "dtype": "bf16",
                    "shape": list(shape),
                    "offset": offset,
                    "bytes": len(raw),
                }
                o.write(raw)
                offset += len(raw)
            tail = (-offset) % ALIGN
            if tail:
                o.write(b"\0" * tail)
                offset += tail

            header = {
                "format": "g2e-weights-1",
                "model": os.path.basename(os.path.normpath(src)) + "-vision",
                "model_type": "mistral5-vision",
                "layers": depth,
                "layer_kinds": ["vision"] * depth,
                "vision_config": vcfg,
                "config": {
                    "vision": vcfg,
                    "image_token_id": vcfg["image_token_id"],
                    "image_break_token_id": vcfg["image_break_token_id"],
                    "image_end_token_id": vcfg["image_end_token_id"],
                },
                "data_start": DATA_START,
                "data_bytes": offset,
                "tensors": entries,
            }
            hj = json.dumps(header).encode("utf-8")
            if 16 + len(hj) > DATA_START:
                raise SystemExit(f"header exceeds DATA_START ({len(hj)} bytes)")
            o.seek(0)
            o.write(b"G2EW0001" + struct.pack("<Q", len(hj)) + hj)
    finally:
        for f, _, _ in files.values():
            f.close()

    print(f"wrote {out}: {len(entries)} tensors, {offset / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
