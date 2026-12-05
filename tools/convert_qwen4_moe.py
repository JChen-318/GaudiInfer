"""Convert Qwen4-35B-A3B-FP8 (Qwen4MoeForConditionalGeneration) into a g2e weight pack (.g2w).

    python3 tools/convert_qwen4_moe.py <model_dir> <out.g2w> [--workers 6] [--limit-layers L] [--vision-out V.g2w]

Weight formats:
  - Dense projections (embed, lm_head, GDN, QSA attention + indexer, Hyper-Connections, PLE key/value,
    MoE router + shared expert, MTP pre-fc & dense): exact BF16 (quantized to native FP8 on-device at startup).
  - 1D RMSNorm weights (all (1+w)-centered norms): raw BF16 (TPC kernels add 1.0f in F32).
  - 256 FP8 [128, 128] block-quantized routed experts per layer (+ 1 native MTP QSA+MoE layer):
    Converted losslessly from IEEE E4M3FN (max 448) to Gaudi2 native fp8_143 (max 240) per [128, 128] block
    (blocks with max <= 240 stay bit-identical; blocks with any |w| > 240 rescale scale*=2 & exact w/=2):
      w13.q  f8  [E, H, 2F]        interleaved cols: col 2*i = gate_i, col 2*i+1 = up_i (1 vec = 128g + 128u)
      w13.s  f32 [E, H/128, 2F/128] interleaved: [:, kb, 2*g] = gate_scale, [:, kb, 2*g+1] = up_scale
      w2.q   f8  [E, F, H]         256-col interleaved: stored[2*i] = n_i, stored[2*i+1] = n_{128+i}
      w2.s   f32 [E, F/128, H/128] natural [E, F/128, H/128] (pairs 2*g & 2*g+1 match interleaved w2.q)
  - PLE FP8 n-gram embedding table (128 shards in model-00001..00010-of-00033.safetensors, ~19.2 GB):
    NOT duplicated into .g2w. Metadata + exact shard file mapping stored in .g2w JSON header; C++ mmaps directly.

File layout: "G2EW0001", u64 header bytes, JSON header, zero padding up to DATA_START (4 MiB), 4096-aligned tensors.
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


def bf16_round(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


def bf16_bits(x):
    return (bf16_round(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(b):
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _build_e4m3fn_lut():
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


E4M3FN = _build_e4m3fn_lut()


def _build_e4m3fn_div2_to_g2_lut():
    """Exact mapping from IEEE E4M3FN byte c -> Gaudi2 fp8_143 byte of (E4M3FN[c] / 2.0).

    - Normal codes e in [2..15] (except NaN 0x7f/0xff): exact exponent decrement (c - 0x08), 0-bit mantissa loss!
    - e == 1 ([2^-6, 2^-5)): divides into Gaudi2 subnormal [2^-7, 2^-6) = [4/512 .. 7.5/512], nearest-even.
    - e == 0 (subnormal): divides into nearest-even subnormal [0 .. 3.5/512].
    - Max E4M3FN 448.0 (0x7e) -> 224.0 (0x76 <= 0x77 = 240.0), guaranteed finite in Gaudi2 fp8_143!
    """
    lut = np.zeros(256, np.uint8)
    for c in range(256):
        s = c & 0x80
        mag = c & 0x7F
        e = (mag >> 3) & 0x0F
        m = mag & 0x07
        if mag == 0:
            lut[c] = 0
        elif e == 15 and m == 7:
            lut[c] = 0  # NaN sentinel (never expected in valid weights)
        elif e >= 2:
            lut[c] = s | (mag - 0x08)
        else:
            val = abs(float(E4M3FN[c])) * 0.5
            # Gaudi2 fp8_143 subnormal quantum = 2^-9 = 1/512; code 8 = 2^-6 = 8/512 (smallest normal)
            q = int(np.rint(val * 512.0))
            q = min(max(q, 0), 8)
            lut[c] = (s | q) if q > 0 else 0
    return lut


DIV2_LUT = _build_e4m3fn_div2_to_g2_lut()


def convert_fp8_block128(w_u8, scale_inv, tag):
    """Convert [N, K] IEEE E4M3FN + [N/128, K/128] F32 scale_inv -> Gaudi2 fp8_143 (max 240) + F32 scale_out.

    Returns (w_g2 [N, K] u8, scale_out [N/128, K/128] f32, n_rescaled_blocks, n_total_blocks).
    """
    N, K = w_u8.shape
    assert N % 128 == 0 and K % 128 == 0, f"{tag}: shape {(N, K)} not divisible by 128"
    bn, bk = N // 128, K // 128
    assert scale_inv.shape == (bn, bk), f"{tag}: scale shape {scale_inv.shape} != {(bn, bk)}"
    if np.any((w_u8 & 0x7F) == 0x7F):
        raise ValueError(f"{tag}: NaN byte 0x7f/0xff found in FP8 weights")
    wb = w_u8.reshape(bn, 128, bk, 128)
    need_div2 = ((wb & 0x7F) > 0x77).any(axis=(1, 3))  # [bn, bk]
    n_rescaled = int(need_div2.sum())
    if n_rescaled == 0:
        return w_u8.copy(), scale_inv.astype(np.float32, copy=True), 0, bn * bk
    w_out = wb.copy()
    sc_out = scale_inv.astype(np.float32, copy=True)
    # Vectorized per-block rescaling only on blocks that actually exceed 240
    bi, bj = np.nonzero(need_div2)
    for i, j in zip(bi.tolist(), bj.tolist()):
        w_out[i, :, j, :] = DIV2_LUT[wb[i, :, j, :]]
        sc_out[i, j] *= 2.0
    w_flat = w_out.reshape(N, K)
    if np.any((w_flat & 0x7F) > 0x77):
        raise ValueError(f"{tag}: post-conversion weight exceeds Gaudi2 fp8_143 max 240!")
    return w_flat, sc_out, n_rescaled, bn * bk


class Checkpoint:
    def __init__(self, root, skip_ple_shards=True):
        self.root = root
        self.where = {}
        self.ple_shards = {}  # shard_idx -> (fname, base, info)
        for f in sorted(os.listdir(root)):
            if not f.endswith(".safetensors"):
                continue
            with open(os.path.join(root, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            base = 8 + n
            for name, info in h.items():
                if ".ple.ple_embedding.ngram_embedding.shard_" in name and name.endswith(".weight"):
                    sidx = int(name.split(".shard_")[1].split(".")[0])
                    self.ple_shards[sidx] = (f, base, info)
                    if skip_ple_shards:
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
    return [(out, "bf16", np.ascontiguousarray(CKPT.bf16(name)))]


def job_conv_t(out, name):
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


def job_experts_fp8_b128(out_prefix, ckpt_prefix, num_experts, hidden_size, inter_size):
    """Pack all E=256 FP8 [128,128] block-quantized experts of one layer into Gaudi2 native fp8_143 layout."""
    E, H, F = num_experts, hidden_size, inter_size
    w13_q = np.empty((E, H, 2 * F), dtype=np.uint8)
    w13_s = np.empty((E, H // 128, 2 * F // 128), dtype=np.float32)
    w2_q = np.empty((E, F, H), dtype=np.uint8)
    w2_s = np.empty((E, F // 128, H // 128), dtype=np.float32)

    file_handles = {}
    tot_resc = 0
    tot_blks = 0

    def read_raw(name):
        fname, base, info = CKPT.where[name]
        fh = file_handles.get(fname)
        if fh is None:
            fh = open(os.path.join(CKPT.root, fname), "rb")
            file_handles[fname] = fh
        a, b = info["data_offsets"]
        fh.seek(base + a)
        buf = fh.read(b - a)
        dt = {"F8_E4M3": np.uint8, "U8": np.uint8, "F32": np.float32, "BF16": np.uint16}[info["dtype"]]
        arr = np.frombuffer(buf, dt).reshape(info["shape"])
        if info["dtype"] == "BF16":
            return from_bf16_bits(arr)
        return arr

    try:
        for e in range(E):
            ep = f"{ckpt_prefix}mlp.experts.{e}."
            gw = read_raw(ep + "gate_proj.weight")
            gs = read_raw(ep + "gate_proj.weight_scale_inv")
            uw = read_raw(ep + "up_proj.weight")
            us = read_raw(ep + "up_proj.weight_scale_inv")
            dw = read_raw(ep + "down_proj.weight")
            ds = read_raw(ep + "down_proj.weight_scale_inv")

            gw_g2, gs_g2, r1, b1 = convert_fp8_block128(gw, gs, f"{out_prefix}E{e}.gate")
            uw_g2, us_g2, r2, b2 = convert_fp8_block128(uw, us, f"{out_prefix}E{e}.up")
            dw_g2, ds_g2, r3, b3 = convert_fp8_block128(dw, ds, f"{out_prefix}E{e}.down")
            tot_resc += r1 + r2 + r3
            tot_blks += b1 + b2 + b3

            # w13: interleave gate & up along output dim -> [H, 2F] and [H/128, 2F/128]
            w13_q[e, :, 0::2] = gw_g2.T
            w13_q[e, :, 1::2] = uw_g2.T
            w13_s[e, :, 0::2] = gs_g2.T
            w13_s[e, :, 1::2] = us_g2.T

            # w2: [F, H] 256-col interleaved per chunk: stored[2i]=n_i, stored[2i+1]=n_{128+i}
            w2_q[e] = dw_g2.T.reshape(F, H // 256, 2, 128).transpose(0, 1, 3, 2).reshape(F, H)
            w2_s[e] = ds_g2.T
    finally:
        for fh in file_handles.values():
            fh.close()

    if tot_resc:
        print(f"  [{out_prefix}experts] rescaled {tot_resc}/{tot_blks} blocks (>240 -> exact div2)", flush=True)

    return [
        (out_prefix + "w13.q", "f8", w13_q),
        (out_prefix + "w13.s", "f32", w13_s),
        (out_prefix + "w2.q", "f8", w2_q),
        (out_prefix + "w2.s", "f32", w2_s),
    ]


def run_job(job):
    kind, args = job
    return {
        "bf16": job_bf16,
        "norm1p": job_norm1p,
        "conv_t": job_conv_t,
        "gdn_scalars": job_gdn_scalars,
        "experts_f8b128": job_experts_fp8_b128,
    }[kind](*args)


def extract_ple_meta(ckpt, tcfg):
    ple_ids = tcfg.get("ple_layer_ids", [])
    if not ple_ids:
        return None
    if len(ple_ids) != 1:
        raise ValueError(f"Expected 1 PLE layer, got {ple_ids}")
    layer_idx = int(ple_ids[0]) - 1
    p = f"{PRE}layers.{layer_idx}.ple.ple_embedding."
    if not ckpt.has(p + "ngram_embedding.weight_scale"):
        print("  [PLE] WARNING: PLE metadata not found in checkpoint; skipping", flush=True)
        return None
    mults, _ = ckpt.get(p + "layer_multipliers")
    offs, _ = ckpt.get(p + "ngram_heads_offsets")
    vsizes, _ = ckpt.get(p + "ngram_heads_vocab_sizes")
    wscale = float(ckpt.f32(p + "ngram_embedding.weight_scale").reshape(-1)[0])
    eos = tcfg.get("eos_token_id", 248044)
    if isinstance(eos, list):
        eos = int(eos[0])
    num_shards = len(ckpt.ple_shards)
    if num_shards == 0:
        raise ValueError("PLE weight_scale present but 0 shard_* tensors found")
    _, _, info0 = ckpt.ple_shards[0]
    shard_rows, head_dim = int(info0["shape"][0]), int(info0["shape"][1])
    shard_dtype = info0["dtype"]
    # Record unique safetensors filenames containing PLE shards so C++ PleTable loads ONLY those files!
    shard_files = sorted({ckpt.ple_shards[i][0] for i in range(num_shards)})
    return {
        "layer_idx": layer_idx,
        "shard_rows": shard_rows,
        "num_shards": num_shards,
        "head_dim": head_dim,
        "shard_dtype": shard_dtype,
        "shard_files": shard_files,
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


def plan(ckpt, cfg, limit_layers, include_mtp=True):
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
        jobs.append(("experts_f8b128", (o, p, E, H, F)))

    has_mtp = include_mtp and ckpt.has("mtp.layers.0.self_attn.q_proj.weight")
    if has_mtp:
        jobs.append(("norm1p", ("mtp.pre_fc_norm_emb", "mtp.pre_fc_norm_embedding.weight")))
        jobs.append(("norm1p", ("mtp.pre_fc_norm_hid", "mtp.pre_fc_norm_hidden.weight")))
        jobs.append(("bf16", ("mtp.fc_emb", ["mtp.fc_embedding.weight"])))
        jobs.append(("bf16", ("mtp.fc_hid", ["mtp.fc_hidden.weight"])))
        jobs.append(("norm1p", ("mtp.final_hc.norm", "mtp.hyper_connection_mixer.hc_norm.weight")))
        jobs.append(("bf16", ("mtp.final_hc.down", ["mtp.hyper_connection_mixer.input_mix_weight_down.weight"])))
        jobs.append(("bf16", ("mtp.final_hc.up", ["mtp.hyper_connection_mixer.input_mix_weight_up.weight"])))

        p = "mtp.layers.0."
        o = "mtp.L0."
        for hc_out, hc_in in (("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection")):
            hp = p + hc_in + "."
            jobs.append(("norm1p", (f"{o}{hc_out}.norm", hp + "hc_norm.weight")))
            jobs.append(("bf16", (f"{o}{hc_out}.down", [hp + "input_mix_weight_down.weight"])))
            jobs.append(("bf16", (f"{o}{hc_out}.up", [hp + "input_mix_weight_up.weight"])))
            jobs.append(("bf16", (f"{o}{hc_out}.inj", [hp + "block_inject_weight.weight"])))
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
        m = p + "mlp."
        jobs.append(("bf16", (o + "mlp.gate_sh", [
            m + "gate.weight",
            m + "shared_expert.gate_proj.weight",
            m + "shared_expert.up_proj.weight",
        ])))
        jobs.append(("bf16", (o + "mlp.sh_gate", [m + "shared_expert_gate.weight"])))
        jobs.append(("bf16", (o + "mlp.sh_dn", [m + "shared_expert.down_proj.weight"])))
        jobs.append(("experts_f8b128", (o, p, E, H, F)))

    return jobs, kinds, L, has_mtp


def convert_vision(src, out):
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
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--vision-out", type=str, default=None)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    tcfg = cfg.get("text_config", cfg)
    ckpt = Checkpoint(args.model, skip_ple_shards=True)
    ple_meta = extract_ple_meta(ckpt, tcfg)
    jobs, kinds, L, has_mtp = plan(ckpt, cfg, args.limit_layers, include_mtp=not args.no_mtp)
    print(f"Converting {args.model} -> {args.out}: L={L} layers, mtp={has_mtp}, {len(jobs)} jobs, workers={args.workers}", flush=True)
    if ple_meta:
        print(f"  PLE: layer={ple_meta['layer_idx']}, shards={ple_meta['num_shards']}x[{ple_meta['shard_rows']},{ple_meta['head_dim']}] "
              f"({ple_meta['shard_dtype']}), files={len(ple_meta['shard_files'])}, scale={ple_meta['weight_scale']:.8g}", flush=True)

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
            "model_type": "qwen4_moe",
            "pack_version": 1,
            "expert_layout": "fp8_b128_ekn_gu2",
            "has_mtp": has_mtp,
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
