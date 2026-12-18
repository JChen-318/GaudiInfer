"""Convert Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, MXFP4 experts) into a g2e weight pack (.g2w).

    python3 tools/convert_mistral5.py <model_dir> <out.g2w> [--workers 8] [--no-mtp] [--limit-blocks B]

Weight layout:
  - All non-expert dense weights (embed, lm_head, 32 GDP linear-attention layers, 8 Sparse MQA + DSA
    indexer layers, 4 dense FFNs, 28 shared experts, 28 latent MoE down/up/gate projections, wide-residual
    logits, norms, MTP dense projections): exact BF16 (or F32 for router bias, conv1d, A_log, dt_bias,
    wide-residual logits) with zero requantization loss.
  - 512 MXFP4 routed experts per MoE layer (28 trunk + 1 MTP): native Gaudi2 256-col interleaved layout:
      w1.wq  u8 [E=512, K/2=384,  N=4096]  low nibble = even k, high nibble = odd k, 256-col interleaved along N
      w1.bs  u8 [E=512, K/32=24,  N=4096]  UE8M0+6 exponent (0 if 0 else e+6), 256-col interleaved along N
      w2.wq  u8 [E=512, K/2=2048, N=768]   low nibble = even k, high nibble = odd k, 256-col interleaved along N
      w2.bs  u8 [E=512, K/32=128, N=768]   UE8M0+6 exponent (0 if 0 else e+6), 256-col interleaved along N
    Exact value = E2M1(nibble) * 2^(e - 127) = (E2M1 * 2^-6 as fp8_143) * bf16_bits(s_adj << 7).
    Zero LUTs, zero global scale, 100% bit-exact MXFP4 dequantization on Gaudi2 TPC!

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


def bf16_round(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


def bf16_bits(x):
    return (bf16_round(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(b):
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def interleave256_cols(a):
    """[E, K_dim, N] -> per 256-column chunk: stored[2i] = n_i, stored[2i + 1] = n_{128 + i}.
    Matches Gaudi2 v_convert_f8_to_bf16_all_b (.v1 = even bytes -> n_0..127, .v2 = odd bytes -> n_128..255)
    with zero shuffle on TPC."""
    E_, K_, N_ = a.shape
    assert N_ % 256 == 0, f"N={N_} not divisible by 256"
    return np.ascontiguousarray(
        a.reshape(E_, K_, N_ // 256, 2, 128).transpose(0, 1, 2, 4, 3).reshape(E_, K_, N_)
    )


def parse_hybrid_pattern(pattern):
    """Split Mistral 5 hybrid_layer_pattern into blocks of (mixer_sublayer, mixer_kind, ffn_sublayer, ffn_kind)."""
    blocks = []
    for sub_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({
                "mixer_sub": sub_idx,
                "mixer_kind": "gdp" if ch == "M" else "sparse_mqa",
                "ffn_sub": None,
                "ffn_kind": "none",
            })
        elif ch in ("-", "E"):
            assert blocks and blocks[-1]["ffn_kind"] == "none", (
                f"Invalid hybrid_layer_pattern {pattern!r} at index {sub_idx}"
            )
            # In Megatron shortcut-MoE checkpoints, 'E' shares the preceding mixer's layer index (layers.{mixer_sub}.*),
            # whereas dense FFN '-' sits at its own layer index (layers.{sub_idx}.*).
            blocks[-1]["ffn_sub"] = sub_idx if ch == "-" else blocks[-1]["mixer_sub"]
            blocks[-1]["ffn_kind"] = "dense" if ch == "-" else "moe"
        else:
            raise ValueError(f"Unknown pattern char {ch!r} at {sub_idx}")
    return blocks


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self.where = {}
        self.fds = {}
        for f in sorted(os.listdir(root)):
            if not f.endswith(".safetensors"):
                continue
            path = os.path.join(root, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            base = 8 + n
            for name, info in h.items():
                self.where[name] = (f, base, info)

    def _fh(self, f):
        fh = self.fds.get(f)
        if fh is None:
            fh = open(os.path.join(self.root, f), "rb")
            self.fds[f] = fh
        return fh

    def close(self):
        for fh in self.fds.values():
            fh.close()
        self.fds.clear()

    def has(self, name):
        return name in self.where

    def get(self, name):
        f, base, info = self.where[name]
        a, b = info["data_offsets"]
        dt_map = {"F8_E4M3": np.uint8, "U8": np.uint8, "BF16": np.uint16, "F32": np.float32, "I64": np.int64}
        dt = dt_map[info["dtype"]]
        fh = self._fh(f)
        fh.seek(base + a)
        buf = fh.read(b - a)
        return np.frombuffer(buf, dt).reshape(info["shape"]).copy(), info["dtype"]

    def bf16(self, name):
        a, dt = self.get(name)
        if dt == "BF16":
            return a
        if dt == "F32":
            return bf16_bits(a)
        raise ValueError(f"{name}: expected BF16/F32, got {dt}")

    def f32(self, name):
        a, dt = self.get(name)
        if dt == "F32":
            return a.astype(np.float32, copy=False)
        if dt == "BF16":
            return from_bf16_bits(a)
        raise ValueError(f"{name}: expected F32/BF16, got {dt}")


CKPT = None


def _init_worker(root):
    global CKPT
    CKPT = Checkpoint(root)


def _pack_mxfp4_experts(prefix, num_experts, which, expected_n, expected_k):
    """Pack [E, N, K/2] u8 weights and [E, N, K/32] u8 UE8M0 scales into Gaudi2 [E, K/2, N] & [E, K/32, N]
    with 256-col interleaving along N and UE8M0+6 scale adjustment."""
    wq = np.empty((num_experts, expected_k // 2, expected_n), dtype=np.uint8)
    bs = np.empty((num_experts, expected_k // 32, expected_n), dtype=np.uint8)
    e_min, e_max = 255, 0
    for e in range(num_experts):
        w_raw, w_dt = CKPT.get(f"{prefix}.experts.{e}.{which}.weight")
        s_raw, s_dt = CKPT.get(f"{prefix}.experts.{e}.{which}.weight_scale")
        assert w_dt == "U8" and s_dt == "U8", f"{prefix}.experts.{e}.{which}: unexpected dtypes {w_dt}, {s_dt}"
        assert w_raw.shape == (expected_n, expected_k // 2), f"bad w shape {w_raw.shape}"
        assert s_raw.shape == (expected_n, expected_k // 32), f"bad s shape {s_raw.shape}"
        wq[e] = w_raw.T
        nz = s_raw != 0
        if np.any(nz):
            mn = int(s_raw[nz].min())
            mx = int(s_raw[nz].max())
            if mn < e_min:
                e_min = mn
            if mx > e_max:
                e_max = mx
            assert mx <= 248, f"{prefix}.experts.{e}.{which}: UE8M0 scale {mx} > 248 would overflow BF16 +6 shift"
        s_adj = np.where(nz, s_raw + np.uint8(6), np.uint8(0))
        bs[e] = s_adj.T
    wq = interleave256_cols(wq)
    bs = interleave256_cols(bs)
    return wq, bs, e_min, e_max


def run_job(job):
    kind = job[0]
    if kind == "global":
        out = [
            ("embed.weight", "bf16", CKPT.bf16("tok_embeddings.weight")),
            ("wide_readout.read_logit", "f32", CKPT.f32("wide_residual_readout.read_logit")),
            ("norm.weight", "bf16", CKPT.bf16("norm.weight")),
            ("lm_head.weight", "bf16", CKPT.bf16("output.weight")),
        ]
        return out, ""

    if kind == "block_dense":
        b, spec = job[1], job[2]
        ms = spec["mixer_sub"]
        fs = spec["ffn_sub"]
        mk = spec["mixer_kind"]
        fk = spec["ffn_kind"]
        p = f"B{b}"
        out = [
            (f"{p}.attn.read_logit", "f32", CKPT.f32(f"layers.{ms}.attention_connection.reader.read_logit")),
            (f"{p}.attn.write_logit", "f32", CKPT.f32(f"layers.{ms}.attention_connection.writer.write_logit")),
            (f"{p}.attn.ret_logit", "f32", CKPT.f32(f"layers.{ms}.attention_connection.writer.discount.retention_logit")),
            (f"{p}.attn_norm.weight", "bf16", CKPT.bf16(f"layers.{ms}.attention_norm.weight")),
        ]
        if mk == "gdp":
            wq = CKPT.bf16(f"layers.{ms}.attention.wq.weight")
            wk = CKPT.bf16(f"layers.{ms}.attention.wk.weight")
            wv = CKPT.bf16(f"layers.{ms}.attention.wv.weight")
            wg = CKPT.bf16(f"layers.{ms}.attention.wo_gate.weight")
            wqkvg = np.ascontiguousarray(np.concatenate([wq, wk, wv, wg], axis=0))
            wd = CKPT.bf16(f"layers.{ms}.attention.w_decay.weight")
            wb = CKPT.bf16(f"layers.{ms}.attention.w_beta.weight")
            wdb = np.ascontiguousarray(np.concatenate([wd, wb], axis=0))
            cq = CKPT.bf16(f"layers.{ms}.attention.q_conv1d.weight")
            ck = CKPT.bf16(f"layers.{ms}.attention.k_conv1d.weight")
            cv = CKPT.bf16(f"layers.{ms}.attention.v_conv1d.weight")
            conv = np.ascontiguousarray(np.concatenate([cq, ck, cv], axis=0).T)  # [4, 16896] bf16
            out += [
                (f"{p}.gdp.wqkvg", "bf16", wqkvg),
                (f"{p}.gdp.wdb", "bf16", wdb),
                (f"{p}.gdp.conv", "bf16", conv),
                (f"{p}.gdp.a_log", "f32", CKPT.f32(f"layers.{ms}.attention.decay.A_log")),
                (f"{p}.gdp.dt_bias", "f32", CKPT.f32(f"layers.{ms}.attention.decay.dt_bias")),
                (f"{p}.gdp.o_norm", "bf16", CKPT.bf16(f"layers.{ms}.attention.o_norm.weight")),
                (f"{p}.gdp.wo", "bf16", CKPT.bf16(f"layers.{ms}.attention.wo.weight")),
            ]
        else:
            wq = CKPT.bf16(f"layers.{ms}.attention.wq.weight")
            wk = CKPT.bf16(f"layers.{ms}.attention.wk.weight")
            wv = CKPT.bf16(f"layers.{ms}.attention.wv.weight")
            wqkv = np.ascontiguousarray(np.concatenate([wq, wk, wv], axis=0))
            iwk = CKPT.bf16(f"layers.{ms}.attention.indexer.wk.weight")
            iwp = CKPT.bf16(f"layers.{ms}.attention.indexer.weights_proj.weight")
            iwkw = np.ascontiguousarray(np.concatenate([iwk, iwp], axis=0))
            out += [
                (f"{p}.mqa.wqkv", "bf16", wqkv),
                (f"{p}.mqa.wo", "bf16", CKPT.bf16(f"layers.{ms}.attention.wo.weight")),
                (f"{p}.idx.q_norm_w", "bf16", CKPT.bf16(f"layers.{ms}.attention.indexer.q_input_norm.weight")),
                (f"{p}.idx.q_norm_b", "bf16", CKPT.bf16(f"layers.{ms}.attention.indexer.q_input_norm.bias")),
                (f"{p}.idx.wq", "bf16", CKPT.bf16(f"layers.{ms}.attention.indexer.wq_b.weight")),
                (f"{p}.idx.wkw", "bf16", iwkw),
                (f"{p}.idx.k_norm_w", "bf16", CKPT.bf16(f"layers.{ms}.attention.indexer.k_norm.weight")),
                (f"{p}.idx.k_norm_b", "bf16", CKPT.bf16(f"layers.{ms}.attention.indexer.k_norm.bias")),
            ]
        if fk != "none":
            out += [
                (f"{p}.ffn.read_logit", "f32", CKPT.f32(f"layers.{fs}.ffn_connection.reader.read_logit")),
                (f"{p}.ffn.write_logit", "f32", CKPT.f32(f"layers.{fs}.ffn_connection.writer.write_logit")),
                (f"{p}.ffn.ret_logit", "f32", CKPT.f32(f"layers.{fs}.ffn_connection.writer.discount.retention_logit")),
                (f"{p}.ffn_norm.weight", "bf16", CKPT.bf16(f"layers.{fs}.ffn_norm.weight")),
            ]
            if fk == "dense":
                out += [
                    (f"{p}.ffn.w1", "bf16", CKPT.bf16(f"layers.{fs}.ffn.ffn.w1.weight")),
                    (f"{p}.ffn.w2", "bf16", CKPT.bf16(f"layers.{fs}.ffn.ffn.w2.weight")),
                ]
            else:
                out += [
                    (f"{p}.sc.read_logit", "f32", CKPT.f32(f"layers.{fs}.shortcut_moe_reader.read_logit")),
                    (f"{p}.sc_norm.weight", "bf16", CKPT.bf16(f"layers.{fs}.shortcut_moe_pre_norm.weight")),
                    (f"{p}.moe.gate", "f32", CKPT.f32(f"layers.{fs}.gate.weight")),
                    (f"{p}.moe.bias", "f32", CKPT.f32(f"layers.{fs}.router_biases")),
                    (f"{p}.moe.down", "bf16", CKPT.bf16(f"layers.{fs}.routed_expert_down_proj.weight")),
                    (f"{p}.moe.norm", "bf16", CKPT.bf16(f"layers.{fs}.routed_expert_norm.weight")),
                    (f"{p}.moe.up", "bf16", CKPT.bf16(f"layers.{fs}.routed_expert_up_proj.weight")),
                    (f"{p}.sh.w1", "bf16", CKPT.bf16(f"layers.{fs}.shared_experts.w1.weight")),
                    (f"{p}.sh.w2", "bf16", CKPT.bf16(f"layers.{fs}.shared_experts.w2.weight")),
                ]
        return out, ""

    if kind == "block_experts":
        b, fs, num_experts, latent_dim, inter_dim, which = job[1:]
        prefix = f"layers.{fs}" if fs >= 0 else "mtp_layers.0"
        out_prefix = f"B{b}.moe" if fs >= 0 else "MTP.L0.moe"
        if which == "w1":
            wq, bs, emin, emax = _pack_mxfp4_experts(prefix, num_experts, "w1", inter_dim, latent_dim)
        else:
            wq, bs, emin, emax = _pack_mxfp4_experts(prefix, num_experts, "w2", latent_dim, inter_dim)
        return [
            (f"{out_prefix}.{which}.wq", "u8", wq),
            (f"{out_prefix}.{which}.bs", "u8", bs),
        ], f"{out_prefix}.{which} UE8M0=[{emin}..{emax}]"

    if kind == "mtp_dense":
        wq = CKPT.bf16("mtp_layers.0.attention.wq.weight")
        wk = CKPT.bf16("mtp_layers.0.attention.wk.weight")
        wv = CKPT.bf16("mtp_layers.0.attention.wv.weight")
        wqkv = np.ascontiguousarray(np.concatenate([wq, wk, wv], axis=0))
        iwk = CKPT.bf16("mtp_layers.0.attention.indexer.wk.weight")
        iwp = CKPT.bf16("mtp_layers.0.attention.indexer.weights_proj.weight")
        iwkw = np.ascontiguousarray(np.concatenate([iwk, iwp], axis=0))
        out = [
            ("MTP.norm_e", "bf16", CKPT.bf16("mtp_norm_e.weight")),
            ("MTP.norm_h", "bf16", CKPT.bf16("mtp_norm_h.weight")),
            ("MTP.linear", "bf16", CKPT.bf16("mtp_linear.weight")),
            ("MTP.norm", "bf16", CKPT.bf16("mtp_norm.weight")),
            ("MTP.L0.attn_norm.weight", "bf16", CKPT.bf16("mtp_layers.0.attention_norm.weight")),
            ("MTP.L0.mqa.wqkv", "bf16", wqkv),
            ("MTP.L0.mqa.wo", "bf16", CKPT.bf16("mtp_layers.0.attention.wo.weight")),
            ("MTP.L0.idx.q_norm_w", "bf16", CKPT.bf16("mtp_layers.0.attention.indexer.q_input_norm.weight")),
            ("MTP.L0.idx.q_norm_b", "bf16", CKPT.bf16("mtp_layers.0.attention.indexer.q_input_norm.bias")),
            ("MTP.L0.idx.wq", "bf16", CKPT.bf16("mtp_layers.0.attention.indexer.wq_b.weight")),
            ("MTP.L0.idx.wkw", "bf16", iwkw),
            ("MTP.L0.idx.k_norm_w", "bf16", CKPT.bf16("mtp_layers.0.attention.indexer.k_norm.weight")),
            ("MTP.L0.idx.k_norm_b", "bf16", CKPT.bf16("mtp_layers.0.attention.indexer.k_norm.bias")),
            ("MTP.L0.ffn_norm.weight", "bf16", CKPT.bf16("mtp_layers.0.ffn_norm.weight")),
            ("MTP.L0.sc_norm.weight", "bf16", CKPT.bf16("mtp_layers.0.shortcut_moe_pre_norm.weight")),
            ("MTP.L0.moe.gate", "f32", CKPT.f32("mtp_layers.0.gate.weight")),
            ("MTP.L0.moe.bias", "f32", CKPT.f32("mtp_layers.0.router_biases")),
            ("MTP.L0.moe.down", "bf16", CKPT.bf16("mtp_layers.0.routed_expert_down_proj.weight")),
            ("MTP.L0.moe.norm", "bf16", CKPT.bf16("mtp_layers.0.routed_expert_norm.weight")),
            ("MTP.L0.moe.up", "bf16", CKPT.bf16("mtp_layers.0.routed_expert_up_proj.weight")),
            ("MTP.L0.sh.w1", "bf16", CKPT.bf16("mtp_layers.0.shared_experts.w1.weight")),
            ("MTP.L0.sh.w2", "bf16", CKPT.bf16("mtp_layers.0.shared_experts.w2.weight")),
        ]
        return out, ""

    raise ValueError(f"Unknown job kind {kind}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_g2w")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--limit-blocks", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    params = json.load(open(os.path.join(args.model_dir, "params.json")))
    pattern = params["hybrid_layer_pattern"]
    blocks = parse_hybrid_pattern(pattern)
    if args.limit_blocks > 0:
        blocks = blocks[: args.limit_blocks]

    moe = params["moe"]
    gdp = params["gdp"]
    dsa = params["dsa"]
    wr = params["residual"]["wide_residual"]
    mtp = params.get("mtp")
    include_mtp = (not args.no_mtp) and bool(mtp) and args.limit_blocks == 0

    num_experts = int(moe["num_experts"])
    latent_dim = int(moe["expert_latent_dim"])
    inter_dim = int(moe["expert_hidden_dim"])

    cfg = {
        "hidden_size": int(params["dim"]),
        "vocab_size": int(params["vocab_size"]),
        "rms_norm_eps": float(params["norm_eps"]),
        "max_position_embeddings": int(params.get("max_position_embeddings", 1048576)),
        "num_residual_streams": int(wr["num_residuals"]),
        "wide_residual_max_forget": float(wr["retention"]["max_forget"]),
        "hybrid_layer_pattern": pattern,
        "blocks": len(blocks),
        "layer_types": [b["mixer_kind"] for b in blocks],
        "ffn_types": [b["ffn_kind"] for b in blocks],
        "has_indexer": [b["mixer_kind"] == "sparse_mqa" for b in blocks],
        "num_attention_heads": int(params["n_heads"]),
        "num_key_value_heads": int(params["n_kv_heads"]),
        "head_dim": int(params["head_dim"]),
        "index_topk": int(dsa["topk"]),
        "index_n_heads": int(dsa["n_heads"]),
        "index_head_dim": int(dsa["head_dim"]),
        "indexer_norm_eps": float(dsa.get("norm_eps", 1e-6)),
        "gdp_heads": int(gdp["n_qk_heads"]),
        "gdp_k_dim": int(gdp["qk_head_dim"]),
        "gdp_v_dim": int(gdp["v_head_dim"]),
        "gdp_conv_kernel": int(gdp["conv_kernel_size"]),
        "gdp_num_householder": int(gdp["num_householder"]),
        "intermediate_size": int(params["hidden_dim"]),
        "clamped_relu2_scale": float(params["squared_relu_tanh_clamp_scale"]),
        "num_experts": num_experts,
        "num_experts_per_tok": int(moe["num_experts_per_tok"]),
        "moe_intermediate_size": inter_dim,
        "moe_latent_size": latent_dim,
        "num_shared_experts": int(moe.get("num_shared_experts", 1)),
        "routed_scale": float(moe.get("routed_scale", 1.0)),
        "router_bias_space": str(moe.get("router_bias_space", "score")),
        "bos_token_id": 1,
        "eos_token_id": 2,
        "image_token_id": int(params.get("vision_encoder", {}).get("image_token_id", 10)),
        "think_start_id": 34,
        "think_end_id": 35,
        "has_mtp": include_mtp,
        "mtp_depth": int(mtp["depth"]) if include_mtp else 0,
        "mtp_is_moe": bool(mtp.get("is_moe", False)) if include_mtp else False,
        "mtp_shortcut_moe": bool(mtp.get("shortcut_moe", False)) if include_mtp else False,
    }

    jobs = [("global",)]
    for b, spec in enumerate(blocks):
        jobs.append(("block_dense", b, spec))
        if spec["ffn_kind"] == "moe":
            jobs.append(("block_experts", b, spec["ffn_sub"], num_experts, latent_dim, inter_dim, "w1"))
            jobs.append(("block_experts", b, spec["ffn_sub"], num_experts, latent_dim, inter_dim, "w2"))
    if include_mtp:
        jobs.append(("mtp_dense",))
        jobs.append(("block_experts", -1, -1, num_experts, latent_dim, inter_dim, "w1"))
        jobs.append(("block_experts", -1, -1, num_experts, latent_dim, inter_dim, "w2"))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_g2w)), exist_ok=True)
    tmp_path = args.out_g2w + ".tmp"
    entries = {}
    offset = 0
    written = 0

    with open(tmp_path, "wb") as out_f:
        out_f.seek(DATA_START)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.model_dir,)) as ex:
            for done_i, (tensors, note) in enumerate(ex.map(run_job, jobs), 1):
                for name, dt, arr in tensors:
                    raw = np.ascontiguousarray(arr).tobytes()
                    pad = (ALIGN - (offset % ALIGN)) % ALIGN
                    if pad:
                        out_f.write(b"\x00" * pad)
                        offset += pad
                    out_f.write(raw)
                    entries[name] = {
                        "dtype": dt,
                        "shape": list(arr.shape),
                        "offset": offset,
                        "bytes": len(raw),
                    }
                    offset += len(raw)
                    written += 1
                if done_i % 5 == 0 or done_i == len(jobs):
                    print(
                        f"  [{done_i}/{len(jobs)}] {written} tensors, {offset/(1<<30):.2f} GiB, "
                        f"{time.time()-t0:.1f}s {note}",
                        flush=True,
                    )

        header = json.dumps({
            "format": "g2e-weights-1",
            "version": 1,
            "model_type": "mistral5",
            "blocks": len(blocks),
            "config": cfg,
            "data_start": DATA_START,
            "data_bytes": offset,
            "tensors": entries,
        }, separators=(",", ":")).encode("utf-8")
        assert 16 + len(header) <= DATA_START, f"Header {len(header)} exceeds DATA_START={DATA_START}"
        out_f.seek(0)
        out_f.write(b"G2EW0001")
        out_f.write(struct.pack("<Q", len(header)))
        out_f.write(header)
        out_f.write(b"\x00" * (DATA_START - 16 - len(header)))

    os.replace(tmp_path, args.out_g2w)
    print(f"wrote {args.out_g2w}: {written} tensors, {offset/(1<<30):.2f} GiB data, {time.time()-t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
