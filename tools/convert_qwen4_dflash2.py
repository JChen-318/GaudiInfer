#!/usr/bin/env python3
"""Convert Qwen3.8-Flash-Next-DFlash2 (DFlash2DraftModel) to GaudiInfer .g2w weight pack.

Usage:
    python3 tools/convert_qwen4_dflash2.py <dflash2_model_dir> <out.g2w>
"""
import argparse, json, os, struct, time
import numpy as np

ALIGN = 256
DATA_START = 1 << 16  # 64 KiB header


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
    args = ap.parse_args()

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
    def add(name, arr):
        a = np.ascontiguousarray(arr, dtype=np.uint16)
        tensors.append((name, "bf16", a))

    add("fc", st["fc.weight"])
    add("hidden_norm", st["hidden_norm.weight"])
    add("norm", st["norm.weight"])
    add("sel.hproj", st["candidate_selector.hidden_projection.weight"])
    add("sel.pred", st["candidate_selector.predecessor_codebook"])
    add("sel.succ", st["candidate_selector.successor_codebook"])

    # Fused context KV projection across all L layers: [L * 2 * KV * D, H] = [10240, 2560]
    ctx_kv_parts = []
    for i in range(L):
        p = f"layers.{i}."
        q = st[p + "self_attn.q_proj.weight"]
        k = st[p + "self_attn.k_proj.weight"]
        v = st[p + "self_attn.v_proj.weight"]
        ctx_kv_parts.append(k)
        ctx_kv_parts.append(v)
        add(f"L{i}.in_norm", st[p + "input_layernorm.weight"])
        add(f"L{i}.post_norm", st[p + "post_attention_layernorm.weight"])
        add(f"L{i}.aconv_bk", st[p + "attention_conv.base_kernel"])
        add(f"L{i}.aconv_kp", st[p + "attention_conv.kernel_projection.weight"])
        add(f"L{i}.mconv_bk", st[p + "mlp_conv.base_kernel"])
        add(f"L{i}.mconv_kp", st[p + "mlp_conv.kernel_projection.weight"])
        add(f"L{i}.qkv", np.concatenate([q, k, v], axis=0))
        add(f"L{i}.q_norm", st[p + "self_attn.q_norm.weight"])
        add(f"L{i}.k_norm", st[p + "self_attn.k_norm.weight"])
        add(f"L{i}.o", st[p + "self_attn.o_proj.weight"])
        add(f"L{i}.gu", np.concatenate([st[p + "mlp.gate_proj.weight"], st[p + "mlp.up_proj.weight"]], axis=0))
        add(f"L{i}.dn", st[p + "mlp.down_proj.weight"])

    add("ctx_kv", np.concatenate(ctx_kv_parts, axis=0))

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
            "model_type": "qwen4_exp_dflash2",
            "pack_version": 1,
            "model": os.path.basename(os.path.normpath(args.model_dir)),
            "layers": L,
            "hidden": H,
            "intermediate": F,
            "heads": NH,
            "kv_heads": KV,
            "head_dim": D,
            "vocab": int(cfg["vocab_size"]),
            "sliding_window": int(cfg.get("sliding_window", 2048)),
            "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
            "rope_theta": float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10000.0))),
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
        hj = json.dumps(header).encode()
        head = b"G2EW0001" + struct.pack("<Q", len(hj)) + hj
        if len(head) > DATA_START:
            raise SystemExit(f"header {len(head)} > DATA_START {DATA_START}")
        f.seek(0)
        f.write(head)

    print(f"wrote {args.out}: {len(entries)} tensors, {offset / 2**30:.2f} GiB in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
