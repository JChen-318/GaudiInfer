"""Convert Qwen3.8-Flash-Next NVFP4 (Qwen4ExpForConditionalGeneration) into a g2e weight pack (.g2w).

    python3 tools/convert_qwen4_exp.py <model_dir> <out.g2w> [--workers 6] [--limit-layers L] [--vision-out V.g2w]

Weight formats:
  - Dense projections (embed, lm_head, GDN, QSA attention + indexer, Hyper-Connections, PLE key/value,
    MoE router + shared expert): exact BF16 (zero requantization loss).
  - 1D RMSNorm weights (both (1+w)-centered and 1-centered GDN output norm): stored as raw BF16
    (TPC kernels add 1.0f in F32 where needed, matching Qwen4ExpTextRMSNorm bit-for-bit).
  - 512 NVFP4 routed experts per layer: packed in native Gaudi2 ekn_gu2 layout (matching ink_nvf4 kernels):
      w13.wq u8  [E, H/2, 2F]  interleaved rows (gate_0, up_0, gate_1, up_1, ...), low nibble = even k
      w13.bs f8  [E, H/16, 2F] Gaudi2 fp8_143(scale / 8)
      w13.g  f32 [E, 2]        [gate_weight_scale_2 * 512, up_weight_scale_2 * 512]
      w2.wq  u8  [E, F/2, H]   natural k, 256-col interleaved (stored[2i]=n_i, stored[2i+1]=n_{128+i})
      w2.bs  f8  [E, F/16, H]  256-col interleaved, Gaudi2 fp8_143(scale / 8)
      w2.g   f32 [E]           down_weight_scale_2 * 512
  - PLE FP8 n-gram embedding table (128 shards x 2,500,012 x 160 = 47.68 GiB): NOT duplicated into .g2w.
    Its metadata (weight_scale, multipliers, head offsets/vocab sizes, shard_rows) is stored in the .g2w
    JSON header; the C++ engine mmaps model-plefp8-*.safetensors directly from model_dir into Host RAM.

File layout: "G2EW0001", u64 header bytes, JSON header, zero padding up to DATA_START (4 MiB), 4096-aligned tensors.
"""
import argparse
import json
import os
import struct
import sys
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


def bf16_bits(x):
    return (bf16_round(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(b):
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _e4m3fn_lut():
    lut = np.zeros(256, np.float32)
    for v in range(256):
        s, e, m = v >> 7, (v >> 3) & 15, v & 7
        if e == 15 and m == 7:
            x = np.nan
        elif e == 0:
            x = (m / 8.0) * 2.0 ** -6
        else:
            x = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        lut[v] = -x if s else x
    return lut


E4M3FN = _e4m3fn_lut()


def _build_div8_fp8_143_lut():
    """Exact mapping from checkpoint E4M3FN uint8 code -> Gaudi2 fp8_143 uint8 code of (scale / 8).

    - Normal positive codes 0x28..0x7e ([0.25, 448.0]): exact subtraction code - 0x18 -> [0x10..0x66].
    - Zero codes 0x00, 0x80: 0x00.
    - Tiny positive codes 0x01..0x27 (< 0.25): rounded to nearest-even Gaudi2 fp8_143 subnormal [0x00..0x0f].
    """
    lut = np.zeros(256, np.uint8)
    for c in range(256):
        if c == 0 or c == 0x80:
            lut[c] = 0
        elif 0x28 <= c <= 0x7E:
            lut[c] = c - 0x18
        elif 0x01 <= c < 0x28:
            val = float(E4M3FN[c]) / 8.0
            # Gaudi2 fp8_143 subnormal quantum = 2^-9 (= 1/512), bias 7; smallest normal = 2^-6 = 8/512 (code 0x08)
            sub = int(np.rint(val * 512.0))
            lut[c] = min(max(sub, 0), 0x0F)
        else:
            lut[c] = 0xFF  # sentinel for negative/NaN (caught and rejected)
    return lut


BS_DIV8_LUT = _build_div8_fp8_143_lut()


def _interleave256_cols(a):
    """[E, K_dim, N] -> per 256-column chunk: stored[2i] = n_i, stored[2i + 1] = n_{128 + i}."""
    E_, K_, N_ = a.shape
    return a.reshape(E_, K_, N_ // 256, 2, 128).transpose(0, 1, 2, 4, 3).reshape(E_, K_, N_)


class Checkpoint:
    def __init__(self, root, skip_ple_shards=True):
        self.root = root
        self.where = {}
        self.ple_scale_file = None
        for f in sorted(os.listdir(root)):
            if not f.endswith(".safetensors"):
                continue
            is_ple = f.startswith("model-plefp8-")
            with open(os.path.join(root, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            base = 8 + n
            for name, info in h.items():
                if is_ple and skip_ple_shards and ".shard_" in name:
                    continue
                self.where[name] = (f, base, info)

    def has(self, name):
        return name in self.where

    def info(self, name):
        return self.where[name][2]

    def get(self, name):
        f, base, info = self.where[name]
        a, b = info["data_offsets"]
        dt_map = {"F8_E4M3": np.uint8, "U8": np.uint8, "BF16": np.uint16, "F32": np.float32, "I64": np.int64}
        dt = dt_map[info["dtype"]]
        with open(os.path.join(self.root, f), "rb") as fh:
            fh.seek(base + a)
            buf = fh.read(b - a)
        return np.frombuffer(buf, dt).reshape(info["shape"]).copy(), info["dtype"]

    def f32(self, name):
        a, dt = self.get(name)
        if dt == "BF16":
            return from_bf16_bits(a)
        if dt == "F32":
            return a.astype(np.float32)
        raise ValueError(f"{name}: unexpected dtype {dt}")

    def bf16(self, name):
        a, dt = self.get(name)
        if dt == "BF16":
            return a
        if dt == "F32":
            return bf16_bits(a)
        raise ValueError(f"{name}: unexpected dtype {dt}")


CKPT = None
PRE = "model.language_model."


def _init(root):
    global CKPT
    CKPT = Checkpoint(root, skip_ple_shards=True)


def job_bf16(out, names, shape=None):
    arrs = [CKPT.bf16(n) for n in names]
    a = np.concatenate(arrs, axis=0) if len(arrs) > 1 else arrs[0]
    if shape is not None:
        a = a.reshape(shape)
    return [(out, "bf16", np.ascontiguousarray(a))]


def job_norm1p(out, name):
    """Store raw BF16 norm weight (TPC kernels add 1.0f in F32 matching Qwen4ExpTextRMSNorm bit-for-bit)."""
    return [(out, "bf16", np.ascontiguousarray(CKPT.bf16(name)))]


def job_conv_t(out, name):
    """conv1d.weight [C, 1, K] -> BF16 [K, C] in time order (row 0 = oldest, row K-1 = current)."""
    w = CKPT.bf16(name)
    w = w.reshape(w.shape[0], -1)
    return [(out, "bf16", np.ascontiguousarray(w.T, dtype=np.uint16))]


def job_gdn_scalars(layer):
    p = f"{PRE}layers.{layer}.linear_attn."
    a_log = CKPT.f32(p + "A_log")
    dt_bias = CKPT.f32(p + "dt_bias")
    neg_a = (-np.exp(a_log)).astype(np.float32)
    return [
        (f"L{layer}.gdn.neg_a", "f32", np.ascontiguousarray(neg_a)),
        (f"L{layer}.gdn.dt_bias", "f32", np.ascontiguousarray(dt_bias)),
    ]


def _convert_bs_div8(s, tag):
    bad_neg_nan = (s >= 0x7F) & (s != 0x80)
    if np.any(bad_neg_nan):
        idx = tuple(int(x[0]) for x in np.nonzero(bad_neg_nan))
        raise ValueError(f"{tag}: negative/NaN block scale 0x{int(s[idx]):02x} at {idx}")
    return BS_DIV8_LUT[s]


def job_experts_nvfp4(layer, num_experts, hidden_size, inter_size):
    """Pack all E=512 NVFP4 experts of one layer into w13.{wq,bs,g} and w2.{wq,bs,g}.

    Reads directly per safetensors shard file (each shard holds 128 consecutive experts) for sequential I/O.
    """
    E, H, F = num_experts, hidden_size, inter_size
    w13_wq = np.empty((E, H // 2, 2 * F), dtype=np.uint8)
    w13_bs = np.empty((E, H // 16, 2 * F), dtype=np.uint8)
    w13_g = np.empty((E, 2), dtype=np.float32)
    w2_wq = np.empty((E, F // 2, H), dtype=np.uint8)
    w2_bs = np.empty((E, F // 16, H), dtype=np.uint8)
    w2_g = np.empty((E,), dtype=np.float32)

    sub_count = 0
    zero_count = 0
    file_handles = {}

    def read_raw(name):
        fname, base, info = CKPT.where[name]
        fh = file_handles.get(fname)
        if fh is None:
            fh = open(os.path.join(CKPT.root, fname), "rb")
            file_handles[fname] = fh
        a, b = info["data_offsets"]
        fh.seek(base + a)
        buf = fh.read(b - a)
        dt = {"F8_E4M3": np.uint8, "U8": np.uint8, "F32": np.float32}[info["dtype"]]
        return np.frombuffer(buf, dt).reshape(info["shape"])

    try:
        for e in range(E):
            ep = f"{PRE}layers.{layer}.mlp.experts.{e}."
            # gate_proj & up_proj: [F, H/2] U8, [F, H/16] F8_E4M3, scalar F32 weight_scale_2
            gw = read_raw(ep + "gate_proj.weight")
            gs = read_raw(ep + "gate_proj.weight_scale")
            gs2 = float(read_raw(ep + "gate_proj.weight_scale_2").reshape(-1)[0])
            uw = read_raw(ep + "up_proj.weight")
            us = read_raw(ep + "up_proj.weight_scale")
            us2 = float(read_raw(ep + "up_proj.weight_scale_2").reshape(-1)[0])
            if not (np.isfinite(gs2) and np.isfinite(us2)):
                raise ValueError(f"L{layer}.E{e}: non-finite w13 weight_scale_2 ({gs2}, {us2})")

            # Interleave gate & up along output dim: col 2*i = gate_i, col 2*i+1 = up_i -> [H/2, 2F]
            w13_wq[e, :, 0::2] = gw.T
            w13_wq[e, :, 1::2] = uw.T

            gs_d = _convert_bs_div8(gs, f"L{layer}.E{e}.gate")
            us_d = _convert_bs_div8(us, f"L{layer}.E{e}.up")
            zero_count += int(((gs == 0) | (gs == 0x80)).sum() + ((us == 0) | (us == 0x80)).sum())
            sub_count += int(((gs > 0) & (gs < 0x28)).sum() + ((us > 0) & (us < 0x28)).sum())
            w13_bs[e, :, 0::2] = gs_d.T
            w13_bs[e, :, 1::2] = us_d.T
            w13_g[e, 0] = np.float32(gs2 * 512.0)
            w13_g[e, 1] = np.float32(us2 * 512.0)

            # down_proj: [H, F/2] U8, [H, F/16] F8_E4M3, scalar F32 weight_scale_2
            dw = read_raw(ep + "down_proj.weight")
            ds = read_raw(ep + "down_proj.weight_scale")
            ds2 = float(read_raw(ep + "down_proj.weight_scale_2").reshape(-1)[0])
            if not np.isfinite(ds2):
                raise ValueError(f"L{layer}.E{e}: non-finite w2 weight_scale_2 ({ds2})")
            ds_d = _convert_bs_div8(ds, f"L{layer}.E{e}.down")
            zero_count += int(((ds == 0) | (ds == 0x80)).sum())
            sub_count += int(((ds > 0) & (ds < 0x28)).sum())

            # [F/2, H] -> 256-col interleaved per chunk: stored[2i]=n_i, stored[2i+1]=n_{128+i}
            w2_wq[e] = dw.T.reshape(F // 2, H // 256, 2, 128).transpose(0, 1, 3, 2).reshape(F // 2, H)
            w2_bs[e] = ds_d.T.reshape(F // 16, H // 256, 2, 128).transpose(0, 1, 3, 2).reshape(F // 16, H)
            w2_g[e] = np.float32(ds2 * 512.0)
    finally:
        for fh in file_handles.values():
            fh.close()

    if sub_count or zero_count:
        print(f"  [L{layer} experts] zero_bs={zero_count} subnormal_bs(<0x28)={sub_count}", flush=True)

    o = f"L{layer}."
    return [
        (o + "w13.wq", "u8", w13_wq),
        (o + "w13.bs", "f8", w13_bs),
        (o + "w13.g", "f32", w13_g),
        (o + "w2.wq", "u8", w2_wq),
        (o + "w2.bs", "f8", w2_bs),
        (o + "w2.g", "f32", w2_g),
    ]


def run_job(job):
    kind, args = job
    return {
        "bf16": job_bf16,
        "norm1p": job_norm1p,
        "conv_t": job_conv_t,
        "gdn_scalars": job_gdn_scalars,
        "experts": job_experts_nvfp4,
    }[kind](*args)


def extract_ple_meta(ckpt, tcfg):
    ple_ids = tcfg.get("ple_layer_ids", [])
    if not ple_ids:
        return None
    if len(ple_ids) != 1:
        raise ValueError(f"Expected 1 PLE layer, got {ple_ids}")
    layer_idx = int(ple_ids[0]) - 1  # 1-indexed in config -> 0-indexed layer
    p = f"{PRE}layers.{layer_idx}.ple.ple_embedding."
    if not ckpt.has(p + "ngram_embedding.weight_scale"):
        print("  [PLE] WARNING: model-plefp8-* shards not present yet; omitting PLE metadata for partial conversion", flush=True)
        return None
    mults, _ = ckpt.get(p + "layer_multipliers")
    offs, _ = ckpt.get(p + "ngram_heads_offsets")
    vsizes, _ = ckpt.get(p + "ngram_heads_vocab_sizes")
    wscale = float(ckpt.f32(p + "ngram_embedding.weight_scale").reshape(-1)[0])
    eos = tcfg.get("eos_token_id", 248044)
    if isinstance(eos, list):
        eos = int(eos[0])
    # Inspect one shard to confirm shard_rows & head_dim
    shard_rows, head_dim, num_shards = 0, 0, 0
    for f in sorted(os.listdir(ckpt.root)):
        if not (f.startswith("model-plefp8-") and f.endswith(".safetensors")):
            continue
        with open(os.path.join(ckpt.root, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if ".shard_" in k and k.endswith(".weight"):
                num_shards += 1
                shard_rows, head_dim = int(v["shape"][0]), int(v["shape"][1])
    return {
        "layer_idx": layer_idx,
        "shard_rows": shard_rows,
        "num_shards": num_shards,
        "head_dim": head_dim,
        "weight_scale": wscale,
        "eos_token_id": int(eos),
        "ngram_size": int(tcfg["ngram_size"]),
        "heads_per_ngram": int(tcfg["heads_per_ngram"]),
        "ple_embed_dim": int(tcfg["ple_embed_dim"]),
        "ple_conv_kernel_size": int(tcfg["ple_conv_kernel_size"]),
        "layer_multipliers": [int(x) for x in mults.tolist()],
        "ngram_heads_offsets": [int(x) for x in offs.tolist()],
        "ngram_heads_vocab_sizes": [int(x) for x in vsizes.tolist()],
    }


def plan(ckpt, cfg, limit_layers):
    t = cfg.get("text_config", cfg)
    L = int(t["num_hidden_layers"]) if limit_layers is None else int(limit_layers)
    E = int(t["num_experts"])
    H = int(t["hidden_size"])
    F = int(t["moe_intermediate_size"])
    ple_layers = {int(x) - 1 for x in t.get("ple_layer_ids", [])}

    jobs = [
        ("bf16", ("embed", [PRE + "embed_tokens.weight"])),
        ("bf16", ("lm_head", ["lm_head.weight"])),
        ("norm1p", ("final_hc.norm", PRE + "hyper_connection_mixer.hc_norm.weight")),
        ("bf16", ("final_hc.down", [PRE + "hyper_connection_mixer.input_mix_weight_down.weight"])),
        ("bf16", ("final_hc.up", [PRE + "hyper_connection_mixer.input_mix_weight_up.weight"])),
    ]

    kinds = []
    for i in range(L):
        p = f"{PRE}layers.{i}."
        o = f"L{i}."
        ltype = t["layer_types"][i]
        kinds.append(ltype)

        if i in ple_layers:
            pp = p + "ple."
            jobs.append(("bf16", (o + "ple.key_proj", [pp + "key_proj.weight"])))
            jobs.append(("bf16", (o + "ple.value_proj", [pp + "value_proj.weight"])))
            jobs.append(("norm1p", (o + "ple.norm_key", pp + "norm_key.weight")))
            jobs.append(("norm1p", (o + "ple.norm_query", pp + "norm_query.weight")))
            jobs.append(("norm1p", (o + "ple.norm_conv", pp + "norm_conv.weight")))
            jobs.append(("conv_t", (o + "ple.conv_w", pp + "conv1d.weight")))

        for hc_out, hc_in in (("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection")):
            hp = p + hc_in + "."
            jobs.append(("norm1p", (f"{o}{hc_out}.norm", hp + "hc_norm.weight")))
            jobs.append(("bf16", (f"{o}{hc_out}.down", [hp + "input_mix_weight_down.weight"])))
            jobs.append(("bf16", (f"{o}{hc_out}.up", [hp + "input_mix_weight_up.weight"])))
            jobs.append(("bf16", (f"{o}{hc_out}.inj", [hp + "block_inject_weight.weight"])))

        if ltype == "linear_attention":
            g = p + "linear_attn."
            jobs.append(("bf16", (o + "gdn.qkvz", [g + "in_proj_qkv.weight", g + "in_proj_z.weight"])))
            jobs.append(("bf16", (o + "gdn.ba", [g + "in_proj_b.weight", g + "in_proj_a.weight"])))
            jobs.append(("bf16", (o + "gdn.out", [g + "out_proj.weight"])))
            jobs.append(("conv_t", (o + "gdn.conv", g + "conv1d.weight")))
            jobs.append(("gdn_scalars", (i,)))
            jobs.append(("bf16", (o + "gdn.norm", [g + "norm.weight"])))
        elif ltype in ("full_attention", "indexed_attention"):
            a = p + "self_attn."
            jobs.append(("bf16", (o + "attn.qkv_idx", [
                a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight",
                a + "indexer.index_qk_proj.weight",
            ])))
            jobs.append(("bf16", (o + "attn.o", [a + "o_proj.weight"])))
            jobs.append(("norm1p", (o + "attn.q_norm", a + "q_norm.weight")))
            jobs.append(("norm1p", (o + "attn.k_norm", a + "k_norm.weight")))
            jobs.append(("norm1p", (o + "attn.idx_qn", a + "indexer.q_layernorm.weight")))
            jobs.append(("norm1p", (o + "attn.idx_kn", a + "indexer.k_layernorm.weight")))
        else:
            raise ValueError(f"L{i}: unsupported layer_type {ltype!r}")

        m = p + "mlp."
        jobs.append(("bf16", (o + "mlp.gate_sh", [
            m + "gate.weight",
            m + "shared_expert.gate_proj.weight",
            m + "shared_expert.up_proj.weight",
        ])))
        jobs.append(("bf16", (o + "mlp.sh_gate", [m + "shared_expert_gate.weight"])))
        jobs.append(("bf16", (o + "mlp.sh_dn", [m + "shared_expert.down_proj.weight"])))
        jobs.append(("experts", (i, E, H, F)))

    return jobs, kinds, L


def convert_vision(src, out):
    """Pack model.visual.* identically to convert_vision.py (reuses g2e::Vision directly)."""
    cfg = json.load(open(os.path.join(src, "config.json")))
    vcfg = dict(cfg["vision_config"])
    for k in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        if k in cfg:
            vcfg[k] = cfg[k]
    proc_path = os.path.join(src, "preprocessor_config.json")
    if not os.path.isfile(proc_path):
        proc_path = os.path.join(src, "processor_config.json")
    proc = json.load(open(proc_path))
    vcfg["image_processor"] = proc.get("image_processor", proc)
    ckpt = Checkpoint(src, skip_ple_shards=True)
    names = sorted(k for k in ckpt.where if k.startswith("model.visual."))
    entries, offset = {}, 0
    with open(out, "wb") as o:
        o.seek(DATA_START)
        for name in names:
            short = name.removeprefix("model.visual.")
            arr = ckpt.bf16(name)
            if short == "patch_embed.proj.weight":
                arr = arr.reshape(arr.shape[0], -1)
            raw = np.ascontiguousarray(arr).tobytes()
            pad = (-offset) % ALIGN
            if pad:
                o.write(b"\0" * pad)
                offset += pad
            entries[short] = {"dtype": "bf16", "shape": list(arr.shape), "offset": offset, "bytes": len(raw)}
            o.write(raw)
            offset += len(raw)
        pad = (-offset) % ALIGN
        if pad:
            o.write(b"\0" * pad)
            offset += pad
        header = {
            "format": "g2e-weights-1",
            "model": os.path.basename(os.path.normpath(src)) + "-vision",
            "layers": vcfg["depth"],
            "layer_kinds": ["vision"] * vcfg["depth"],
            "config": vcfg,
            "data_start": DATA_START,
            "data_bytes": offset,
            "tensors": entries,
        }
        hj = json.dumps(header).encode()
        o.seek(0)
        o.write(b"G2EW0001" + struct.pack("<Q", len(hj)) + hj)
    print(f"wrote vision pack {out}: {len(entries)} tensors, {offset / 2**30:.2f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-layers", type=int, default=None)
    ap.add_argument("--vision-out", type=str, default=None)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    tcfg = cfg.get("text_config", cfg)
    ckpt = Checkpoint(args.model, skip_ple_shards=True)
    ple_meta = extract_ple_meta(ckpt, tcfg)
    jobs, kinds, L = plan(ckpt, cfg, args.limit_layers)
    print(f"Converting {args.model} -> {args.out}: L={L} layers, {len(jobs)} jobs, workers={args.workers}", flush=True)
    if ple_meta:
        print(f"  PLE: layer={ple_meta['layer_idx']}, shards={ple_meta['num_shards']}x[{ple_meta['shard_rows']},{ple_meta['head_dim']}], "
              f"scale={ple_meta['weight_scale']:.8g}, eos={ple_meta['eos_token_id']}", flush=True)

    t0 = time.time()
    entries = {}
    offset = 0
    with open(args.out, "wb") as f, ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.model,)) as ex:
        f.seek(DATA_START)
        for done, outs in enumerate(ex.map(run_job, jobs), 1):
            for name, dtype, arr in outs:
                raw = np.ascontiguousarray(arr).tobytes()
                pad = (-offset) % ALIGN
                if pad:
                    f.write(b"\0" * pad)
                    offset += pad
                entries[name] = {"dtype": dtype, "shape": list(arr.shape), "offset": offset, "bytes": len(raw)}
                f.write(raw)
                offset += len(raw)
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} jobs, {offset / 2**30:.2f} GiB, {time.time() - t0:.1f} s", flush=True)
        pad = (-offset) % ALIGN
        if pad:
            f.write(b"\0" * pad)
            offset += pad
        header = {
            "format": "g2e-weights-1",
            "model_type": "qwen4_exp",
            "pack_version": 1,
            "expert_layout": "ekn_gu2",
            "nvfp4_bs": "fp8_143_div8",
            "model": os.path.basename(os.path.normpath(args.model)),
            "layers": L,
            "layer_kinds": kinds,
            "config": tcfg,
            "eos_token_id": cfg.get("eos_token_id", tcfg.get("eos_token_id", 248044)),
            "image_token_id": cfg.get("image_token_id", 248056),
            "vision_start_token_id": cfg.get("vision_start_token_id", 248053),
            "vision_end_token_id": cfg.get("vision_end_token_id", 248054),
            "ple": ple_meta,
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

    print(f"wrote {args.out}: {len(entries)} tensors, {offset / 2**30:.2f} GiB, {time.time() - t0:.1f} s", flush=True)
    if args.vision_out:
        convert_vision(args.model, args.vision_out)


if __name__ == "__main__":
    main()
