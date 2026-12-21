#!/usr/bin/env python3
"""Convert Muse-Glimmer-1.5-30B Perception Vision Encoder (ViT-G/14 50L + adapter + projection) to .g2w.

Usage:
    python3 tools/convert_muse_vision.py <model_dir> <out.g2w>

Packs all 809 BF16 vision tensors in lossless BF16 (~3.5 GiB, G2EW0001, 4096-aligned):
  - patch_embed [1536, 1176], pos_embed [1024, 1536]
  - ln_pre.{w,b}, ln_post.{w,b}
  - L{0..49}.{norm1.{w,b}, norm2.{w,b}, qkv.{w[4608,1536],b[4608]}, proj.{w,b}, fc1.{w,b}, fc2.{w,b}}
  - adapter.fc1 [4096, 6144], adapter.fc2 [4096, 4096], vision_proj [6656, 4096]
"""
import argparse
import json
import os
import struct
import time

import numpy as np

ALIGN = 4096
DATA_START = 4 << 20


class Checkpoint:
    def __init__(self, root: str):
        self.root = root
        self.where = {}
        self.fds = {}
        for fn in sorted(os.listdir(root)):
            if not fn.endswith(".safetensors"):
                continue
            with open(os.path.join(root, fn), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            base = 8 + n
            for k, info in h.items():
                self.where[k] = (fn, base, info)

    def get_u16(self, name: str) -> np.ndarray:
        fn, base, info = self.where[name]
        assert info["dtype"] == "BF16", f"expected BF16 for {name}, got {info['dtype']}"
        fh = self.fds.get(fn)
        if fh is None:
            fh = open(os.path.join(self.root, fn), "rb")
            self.fds[fn] = fh
        a, b = info["data_offsets"]
        fh.seek(base + a)
        return np.frombuffer(fh.read(b - a), np.uint16).reshape(info["shape"]).copy()

    def close(self):
        for fh in self.fds.values():
            fh.close()
        self.fds.clear()


def main():
    ap = argparse.ArgumentParser(description="Convert Muse-Glimmer-1.5-30B vision encoder to .g2w")
    ap.add_argument("model_dir")
    ap.add_argument("out")
    args = ap.parse_args()

    t0 = time.time()
    cfg = json.load(open(os.path.join(args.model_dir, "config.json"), "r", encoding="utf-8"))
    vc = cfg["vision_config"]
    tc = cfg["text_config"]
    proc_path = os.path.join(args.model_dir, "processor_config.json")
    proc = json.load(open(proc_path, "r", encoding="utf-8")) if os.path.isfile(proc_path) else {}
    img_proc = proc.get("image_processor", {})
    vid_proc = proc.get("video_processor", {})

    L = int(vc["num_hidden_layers"])
    ckpt = Checkpoint(args.model_dir)

    entries = {}
    offset = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    with open(args.out, "wb") as f:
        f.seek(DATA_START)

        def write_bf16(name: str, arr: np.ndarray):
            nonlocal offset
            arr = np.ascontiguousarray(arr, dtype=np.uint16)
            raw = arr.tobytes()
            pad = (-offset) % ALIGN
            if pad:
                f.write(b"\0" * pad)
                offset += pad
            entries[name] = {
                "dtype": "bf16",
                "shape": [int(d) for d in arr.shape],
                "offset": int(offset),
                "bytes": int(len(raw)),
            }
            f.write(raw)
            offset += len(raw)

        vt = "model.vision_tower."
        write_bf16("patch_embed", ckpt.get_u16(vt + "patch_embedder.patch_embedding.weight"))
        write_bf16("pos_embed", ckpt.get_u16(vt + "patch_embedder.position_embedding_table.weight"))
        write_bf16("ln_pre.w", ckpt.get_u16(vt + "ln_pre.weight"))
        write_bf16("ln_pre.b", ckpt.get_u16(vt + "ln_pre.bias"))
        write_bf16("ln_post.w", ckpt.get_u16(vt + "ln_post.weight"))
        write_bf16("ln_post.b", ckpt.get_u16(vt + "ln_post.bias"))

        for i in range(L):
            p = f"{vt}layers.{i}."
            write_bf16(f"L{i}.norm1.w", ckpt.get_u16(p + "norm1.weight"))
            write_bf16(f"L{i}.norm1.b", ckpt.get_u16(p + "norm1.bias"))
            write_bf16(f"L{i}.norm2.w", ckpt.get_u16(p + "norm2.weight"))
            write_bf16(f"L{i}.norm2.b", ckpt.get_u16(p + "norm2.bias"))
            qkv_w = np.concatenate([
                ckpt.get_u16(p + "attn.q_proj.weight"),
                ckpt.get_u16(p + "attn.k_proj.weight"),
                ckpt.get_u16(p + "attn.v_proj.weight"),
            ], axis=0)
            qkv_b = np.concatenate([
                ckpt.get_u16(p + "attn.q_proj.bias"),
                ckpt.get_u16(p + "attn.k_proj.bias"),
                ckpt.get_u16(p + "attn.v_proj.bias"),
            ], axis=0)
            write_bf16(f"L{i}.qkv.w", qkv_w)
            write_bf16(f"L{i}.qkv.b", qkv_b)
            write_bf16(f"L{i}.proj.w", ckpt.get_u16(p + "attn.proj.weight"))
            write_bf16(f"L{i}.proj.b", ckpt.get_u16(p + "attn.proj.bias"))
            write_bf16(f"L{i}.fc1.w", ckpt.get_u16(p + "mlp.fc1.weight"))
            write_bf16(f"L{i}.fc1.b", ckpt.get_u16(p + "mlp.fc1.bias"))
            write_bf16(f"L{i}.fc2.w", ckpt.get_u16(p + "mlp.fc2.weight"))
            write_bf16(f"L{i}.fc2.b", ckpt.get_u16(p + "mlp.fc2.bias"))

        write_bf16("adapter.fc1", ckpt.get_u16("model.vision_adapter.fc1.weight"))
        write_bf16("adapter.fc2", ckpt.get_u16("model.vision_adapter.fc2.weight"))
        write_bf16("vision_proj", ckpt.get_u16("model.vision_projection.weight"))

        pad = (-offset) % ALIGN
        if pad:
            f.write(b"\0" * pad)
            offset += pad

        header = {
            "format": "g2e-weights-1",
            "model_type": "muse_vision",
            "pack_version": 1,
            "model": os.path.basename(os.path.normpath(args.model_dir)),
            "layers": L,
            "hidden_size": int(vc["hidden_size"]),
            "intermediate_size": int(vc["intermediate_size"]),
            "num_attention_heads": int(vc["num_attention_heads"]),
            "head_dim": int(vc["hidden_size"]) // int(vc["num_attention_heads"]),
            "hidden_act": str(vc.get("hidden_act", "gelu")),
            "layer_norm_eps": float(vc.get("layer_norm_eps", 1e-5)),
            "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-5)),
            "patch_size": int(vc.get("patch_size", 14)),
            "patch_temporal": int(vc.get("patch_temporal", 2)),
            "merge_size": int(vc.get("merge_size", 2)),
            "pos_emb_height": int(vc.get("pos_emb_height", 32)),
            "pos_emb_width": int(vc.get("pos_emb_width", 32)),
            "use_ij_pos_encoding": bool(vc.get("use_ij_pos_encoding", True)),
            "video_compression_ratio": int(vc.get("video_compression_ratio", 4)),
            "rope_theta": float(vc.get("rope_parameters", {}).get("rope_theta", 10000.0)),
            "layer_types": list(vc["layer_types"]),
            "out_hidden_size": int(cfg.get("out_hidden_size", 6144)),
            "projector_hidden_size": int(cfg.get("projector_hidden_size", 4096)),
            "projector_hidden_act": str(cfg.get("projector_hidden_act", "gelu")),
            "text_hidden_size": int(tc["hidden_size"]),
            "max_image_tokens": int(img_proc.get("max_image_tokens", 4096)),
            "max_video_frame_tokens": int(vid_proc.get("max_video_frame_tokens", 256)),
            "video_fps": float(vid_proc.get("fps", 2.0)),
            "video_num_frames": int(vid_proc.get("num_frames", 600)),
            "image_mean": list(img_proc.get("image_mean", [0.5, 0.5, 0.5])),
            "image_std": list(img_proc.get("image_std", [0.5, 0.5, 0.5])),
            "image_token_id": int(cfg.get("image_token_id", 200092)),
            "image_start_token_id": 200080,
            "image_end_token_id": 200081,
            "video_token_id": int(cfg.get("video_token_id", 200091)),
            "vid_start_token_id": 200082,
            "vid_end_token_id": 200083,
            "vid_frame_separator_token_id": 200087,
            "data_start": DATA_START,
            "data_bytes": int(offset),
            "tensors": entries,
        }
        hj = json.dumps(header).encode("utf-8")
        head = b"G2EW0001" + struct.pack("<Q", len(hj)) + hj
        if len(head) > DATA_START:
            raise SystemExit(f"header {len(head)} > DATA_START {DATA_START}")
        f.seek(0)
        f.write(head)

    ckpt.close()
    print(f"wrote {args.out}: {len(entries)} tensors, {offset / 2**30:.2f} GiB in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
