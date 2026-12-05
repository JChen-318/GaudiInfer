"""Convert a Qwen3.8-27B DSpeed (MS32v1 + FGCB-Tree32) checkpoint into a g2e weight pack (.g2w).

    python3 convert_dspeed.py <dspeed_dir> <out.g2w>

Layout (g2e-weights-1, 4096-byte aligned tensors):
  fc.k                        fc.weight[:, k*H:(k+1)*H] (BF16 [H, H])
  bridge.packed               [gate; predecessor_gate; prev] (BF16 [3R, C])
  bridge.read.i               early_read_weights[i] (i < 4), read_weight (i = 4) (BF16 [C, H])
  bridge.write.i              feature_write_weights[i] (BF16 [H, R])
  dspeed.pos_emb_w            dspeed_ms32.pos_emb_w (BF16 [T, H])
  dspeed.layers.i.ms_qkv_w    BF16 [3*R_ms, C]
  dspeed.layers.i.ms_write_w  BF16 [H, R_ms]
  dspeed.layers.i.ms_rel_bias F32  [ms_heads, T]
  dspeed.layers.i.ms_bias_baked F32 [ms_heads, T, T] (strict causal + (0,0) valid, -1e9 masked)
  dspeed.w4_diag              F32  [R] = sum(bridge.write.last.float()^2, axis=0)
  dspeed.short_ids            I32  [V_short] (from union_vocab_98304.npy if present)
"""
import json
import os
import struct
import sys
import numpy as np

ALIGN = 4096
DATA_START = 4 << 20


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <dspeed_dir> <out.g2w>")
    src, out = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(src, "config.json"), "r", encoding="utf-8"))
    dsc = cfg.get("dspeed_config", {})

    f = open(os.path.join(src, "model.safetensors"), "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    base = 8 + n

    def get(name):
        info = hdr[name]
        a, b = info["data_offsets"]
        f.seek(base + a)
        dt = {"BF16": np.uint16, "I64": np.int64, "F32": np.float32, "I32": np.int32}[info["dtype"]]
        return np.frombuffer(f.read(b - a), dt).reshape(info["shape"]).copy()

    def find_key(short_name):
        if short_name in hdr:
            return short_name
        if "model." + short_name in hdr:
            return "model." + short_name
        raise KeyError(short_name)

    H = int(cfg["hidden_size"])
    nL = int(cfg["num_hidden_layers"])
    T = int(dsc.get("block_size", cfg.get("block_size", 32)))

    tensors = []  # list of (name, dtype_str, ndarray)
    w_last = None
    for name in sorted(hdr):
        short = name.removeprefix("model.")
        dtype = hdr[name]["dtype"]
        if dtype == "I64":
            v = int(get(name).reshape(-1)[0])
            if v != 1:
                raise SystemExit(f"unsupported {short} = {v}")
            continue
        if short == "fc.weight":
            w = get(name)
            for k in range(w.shape[1] // H):
                tensors.append((f"fc.{k}", "bf16", np.ascontiguousarray(w[:, k * H:(k + 1) * H])))
        elif short == "selected_prefix_bridge.early_read_weights":
            w = get(name)
            for i in range(w.shape[0]):
                tensors.append((f"bridge.read.{i}", "bf16", np.ascontiguousarray(w[i])))
        elif short == "selected_prefix_bridge.read_weight":
            tensors.append((f"bridge.read.{nL - 1}", "bf16", get(name)))
        elif short == "selected_prefix_bridge.feature_write_weights":
            w = get(name)
            for i in range(w.shape[0]):
                tensors.append((f"bridge.write.{i}", "bf16", np.ascontiguousarray(w[i])))
            w_last = w[nL - 1]
        elif short in (
            "selected_prefix_bridge.gate.weight",
            "selected_prefix_bridge.predecessor_gate.weight",
            "selected_prefix_bridge.prev.weight",
            "selected_prefix_bridge.out.weight",
        ):
            continue
        elif short.startswith("dspeed_ms32."):
            dst = "dspeed." + short.removeprefix("dspeed_ms32.")
            arr = get(name)
            dt_str = {"BF16": "bf16", "F32": "f32", "I32": "i32"}[dtype]
            tensors.append((dst, dt_str, arr))
            if short.endswith(".ms_rel_bias"):
                # Pre-bake [ms_heads, T, T] F32 bias matching drafter.py:459-466
                bias = arr.astype(np.float32)  # [ms_heads, T]
                j = np.arange(T)[:, None]
                k = np.arange(T)[None, :]
                sm = k < j
                sm[0, 0] = True
                di = np.maximum(j - k, 0)
                baked = bias[:, di].astype(np.float32)
                baked[:, ~sm] = -1e9
                baked_name = dst.replace(".ms_rel_bias", ".ms_bias_baked")
                tensors.append((baked_name, "f32", np.ascontiguousarray(baked)))
        else:
            dt_str = {"BF16": "bf16", "F32": "f32", "I32": "i32"}[dtype]
            tensors.append((short.replace("selected_prefix_bridge.", "bridge."), dt_str, get(name)))

    packed = np.concatenate([
        get(find_key("selected_prefix_bridge.gate.weight")),
        get(find_key("selected_prefix_bridge.predecessor_gate.weight")),
        get(find_key("selected_prefix_bridge.prev.weight")),
    ], axis=0)
    tensors.append(("bridge.packed", "bf16", np.ascontiguousarray(packed)))

    out_w = get(find_key("selected_prefix_bridge.out.weight"))
    if np.any(out_w & 0x7FFF):
        raise SystemExit("terminal-disabled checkpoint has a nonzero bridge.out projection")

    if w_last is None:
        raise SystemExit("missing selected_prefix_bridge.feature_write_weights")
    w4_diag = np.sum(bf16_to_f32(w_last).astype(np.float64) ** 2, axis=0).astype(np.float32)
    tensors.append(("dspeed.w4_diag", "f32", np.ascontiguousarray(w4_diag)))

    uv_file = dsc.get("union_vocab_file", "union_vocab_98304.npy")
    uv_path = os.path.join(src, uv_file)
    if os.path.exists(uv_path):
        uv = np.load(uv_path)
        if uv.ndim != 1:
            raise SystemExit(f"bad union vocab shape: {uv.shape}")
        tensors.append(("dspeed.short_ids", "i32", np.ascontiguousarray(uv.astype(np.int32))))

    entries, offset = {}, 0
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as o:
        o.seek(DATA_START)
        for name, dt_str, arr in tensors:
            raw = np.ascontiguousarray(arr).tobytes()
            pad = (-offset) % ALIGN
            if pad:
                o.write(b"\0" * pad)
                offset += pad
            entries[name] = {
                "dtype": dt_str,
                "shape": list(arr.shape),
                "offset": offset,
                "bytes": len(raw),
            }
            o.write(raw)
            offset += len(raw)
        end_pad = (-offset) % ALIGN
        if end_pad:
            o.write(b"\0" * end_pad)
        header = {
            "format": "g2e-weights-1",
            "model": os.path.basename(os.path.normpath(src)),
            "layers": nL,
            "layer_kinds": ["draft"] * nL,
            "config": cfg,
            "data_start": DATA_START,
            "data_bytes": offset,
            "tensors": entries,
        }
        hj = json.dumps(header).encode("utf-8")
        if len(hj) + 16 > DATA_START:
            raise SystemExit("header exceeds DATA_START")
        o.seek(0)
        o.write(b"G2EW0001" + struct.pack("<Q", len(hj)) + hj)
    print(f"wrote {out}: {len(entries)} tensors, {offset / 2**30:.2f} GiB")
    for name in sorted(entries):
        if not name.startswith("layers."):
            e = entries[name]
            print(f"  {name:34s} {e['dtype']:5s} {e['shape']}")


if __name__ == "__main__":
    main()
