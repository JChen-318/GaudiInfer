#!/usr/bin/env python3
"""Exact CPU PyTorch reference for Muse-Glimmer-1.5-30B + DFlash2DraftModel (assistant).

Matches HuggingFace modeling_muse_glimmer.py and vLLM PR #75696 line-for-line, and
empirically checks BOTH 1-based ([0,12,24,36,48]) and 0-based ([1,13,25,37,49])
target_layer_ids tap conventions against the real DFlash2 assistant checkpoint!

Usage:
    python3 tools/ref_muse15.py <target_dir> --assistant <assistant_dir> \
        --tokens 200000,123,456,789 --out /tmp/muse15_ref.json
"""
import argparse
import json
import math
import os
import struct
import torch
import torch.nn.functional as F


class LazySafetensors:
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

    def tensor(self, name):
        f, base, info = self.where[name]
        a, b = info["data_offsets"]
        with open(os.path.join(self.root, f), "rb") as fh:
            fh.seek(base + a)
            buf = fh.read(b - a)
        dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[info["dtype"]]
        return torch.frombuffer(bytearray(buf), dtype=dt).reshape(info["shape"])


def rms_norm(x, w, eps, centered=False):
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(v + eps)
    if w is not None:
        wf = (1.0 + w.float()) if centered else w.float()
        y = y * wf
    return y.to(x.dtype)


def rope_cs(pos, dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    ang = pos.float()[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    # x: [T, H, D], NeoX half-split rotate_half
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2].float(), x[..., d2:].float()
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


def grouped_conv(x, delta, base, block_size, num_groups, group_size, taps):
    blocks = x.unflatten(-1, (num_groups, group_size)).float()
    coeff = base.float().view(1, taps, num_groups, group_size) + delta.float().unsqueeze(-1)
    out = coeff[:, 0] * blocks
    pos = torch.arange(x.shape[0]) % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        out = out + coeff[:, tap] * shifted * (pos >= tap).view(-1, 1, 1)
    return out.flatten(-2).to(x.dtype)


def run_dflash2(df_st, df_cfg, embed_w, lm_head_w, ctx_taps, anchor_id, pos,
                output_mult, softcap, use_embed_norm=False, rms_eps=1e-5):
    dc = df_cfg["dflash_config"]
    L = int(df_cfg["num_hidden_layers"])
    NH = int(df_cfg["num_attention_heads"])
    KV = int(df_cfg["num_key_value_heads"])
    D = int(df_cfg["head_dim"])
    B = int(dc["block_size"])
    taps = int(dc["conv_kernel_size"])
    gsize = int(dc["conv_group_size"])
    ngroups = int(df_cfg["hidden_size"]) // gsize
    mask_id = int(dc["mask_token_id"])
    top_k = int(dc["selector_top_k"])
    window = int(df_cfg.get("sliding_window", 2048))
    eps = float(df_cfg.get("rms_norm_eps", 1e-5))
    theta = float(df_cfg.get("rope_parameters", {}).get("rope_theta", 500000.0))

    ctx_len = ctx_taps.shape[0]
    w_start = max(0, ctx_len - window)
    ctx_slice = ctx_taps[w_start:]
    cos_ctx, sin_ctx = rope_cs(torch.arange(w_start, ctx_len), D, theta)
    ctx_h = rms_norm(F.linear(ctx_slice, df_st.tensor("fc.weight")), df_st.tensor("hidden_norm.weight"), eps)

    blk_ids = torch.tensor([anchor_id] + [mask_id] * (B - 1), dtype=torch.long)
    cos_blk, sin_blk = rope_cs(torch.arange(pos, pos + B), D, theta)
    h = embed_w[blk_ids].clone()
    if use_embed_norm:
        h = rms_norm(h, None, rms_eps)

    for i in range(L):
        p = f"layers.{i}."
        kc = rms_norm(F.linear(ctx_h, df_st.tensor(p + "self_attn.k_proj.weight")).view(-1, KV, D),
                      df_st.tensor(p + "self_attn.k_norm.weight"), eps)
        vc = F.linear(ctx_h, df_st.tensor(p + "self_attn.v_proj.weight")).view(-1, KV, D)
        kc = apply_rope(kc, cos_ctx, sin_ctx)

        res = h
        x = rms_norm(h, df_st.tensor(p + "input_layernorm.weight"), eps)
        ac = F.linear(x, df_st.tensor(p + "attention_conv.kernel_projection.weight")).view(B, 2, taps, ngroups)
        abk = df_st.tensor(p + "attention_conv.base_kernel")
        x = grouped_conv(x, ac[:, 0], abk[0], B, ngroups, gsize, taps)
        q = apply_rope(rms_norm(F.linear(x, df_st.tensor(p + "self_attn.q_proj.weight")).view(B, NH, D),
                                df_st.tensor(p + "self_attn.q_norm.weight"), eps), cos_blk, sin_blk)
        kb = apply_rope(rms_norm(F.linear(x, df_st.tensor(p + "self_attn.k_proj.weight")).view(B, KV, D),
                                 df_st.tensor(p + "self_attn.k_norm.weight"), eps), cos_blk, sin_blk)
        vb = F.linear(x, df_st.tensor(p + "self_attn.v_proj.weight")).view(B, KV, D)
        k_all = torch.cat([kc, kb], dim=0).repeat_interleave(NH // KV, dim=1)
        v_all = torch.cat([vc, vb], dim=0).repeat_interleave(NH // KV, dim=1)
        sc = torch.einsum("qhd,khd->hqk", q.float(), k_all.float()) / math.sqrt(D)
        pr = torch.softmax(sc, dim=-1).to(torch.bfloat16)
        ao = torch.einsum("hqk,khd->qhd", pr.float(), v_all.float()).to(torch.bfloat16).reshape(B, NH * D)
        y = F.linear(ao, df_st.tensor(p + "self_attn.o_proj.weight"))
        y = grouped_conv(y, ac[:, 1], abk[1], B, ngroups, gsize, taps)
        h = res + y

        res = h
        x = rms_norm(h, df_st.tensor(p + "post_attention_layernorm.weight"), eps)
        mc = F.linear(x, df_st.tensor(p + "mlp_conv.kernel_projection.weight")).view(B, 2, taps, ngroups)
        mbk = df_st.tensor(p + "mlp_conv.base_kernel")
        x = grouped_conv(x, mc[:, 0], mbk[0], B, ngroups, gsize, taps)
        g = F.linear(x, df_st.tensor(p + "mlp.gate_proj.weight"))
        u = F.linear(x, df_st.tensor(p + "mlp.up_proj.weight"))
        m = F.linear((F.silu(g.float()) * u.float()).to(torch.bfloat16), df_st.tensor(p + "mlp.down_proj.weight"))
        m = grouped_conv(m, mc[:, 1], mbk[1], B, ngroups, gsize, taps)
        h = res + m

    h_out = rms_norm(h, df_st.tensor("norm.weight"), eps)
    h_draft = h_out[1:]  # [15, H]
    logits = F.linear(h_draft.float(), lm_head_w.float())
    if softcap > 0:
        logits = softcap * torch.tanh(logits * (output_mult / softcap))
    unary_vals, cand_ids = logits.topk(top_k, dim=-1)
    h_proj = F.linear(h_draft, df_st.tensor("candidate_selector.hidden_projection.weight"))
    pred_cb = df_st.tensor("candidate_selector.predecessor_codebook")
    succ_cb = df_st.tensor("candidate_selector.successor_codebook")
    draft_tokens = []
    prev_tok = anchor_id
    for s in range(B - 1):
        p_vec = (pred_cb[prev_tok] * h_proj[s]).float()
        s_mat = succ_cb[cand_ids[s]].float()
        edge = (s_mat @ p_vec).to(torch.bfloat16).float()
        tot = unary_vals[s] + edge
        best = int(tot.argmax().item())
        prev_tok = int(cand_ids[s, best].item())
        draft_tokens.append(prev_tok)
    return {
        "draft_tokens": draft_tokens,
        "unary_top1": [int(cand_ids[s, 0].item()) for s in range(B - 1)],
        "unary_top1_val": [round(float(unary_vals[s, 0].item()), 4) for s in range(B - 1)],
        "h_out_norm": float(h_out.float().norm()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target_dir")
    ap.add_argument("--assistant", default="")
    ap.add_argument("--tokens", default="200000,123,456,789")
    ap.add_argument("--limit-layers", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.target_dir, "config.json")))
    tc = cfg["text_config"]
    L = int(tc["num_hidden_layers"])
    if args.limit_layers > 0:
        L = min(L, args.limit_layers)
    NH, KV, D = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
    eps, peps = float(tc["rms_norm_eps"]), float(tc["post_norm_eps"])
    qk_scale = float(tc["qk_scale_factor"])
    out_mult = float(tc["output_multiplier"])
    softcap = float(tc["final_logit_softcapping"])
    win = int(tc["sliding_window"])
    toks = [int(x) for x in args.tokens.split(",") if x.strip()]
    T = len(toks)
    ids = torch.tensor(toks, dtype=torch.long)

    st = LazySafetensors(args.target_dir)
    embed_w = st.tensor("model.language_model.embed_tokens.weight")
    h = rms_norm(embed_w[ids], None, eps)
    pos = torch.arange(T, dtype=torch.long)
    cos_r, sin_r = rope_cs(pos, D, float(tc["rope_parameters"]["rope_theta"]))

    saved_layers = {}
    for i in range(L):
        p = f"model.language_model.layers.{i}."
        res = h
        x = rms_norm(h, st.tensor(p + "input_layernorm.weight"), eps, centered=True)
        q = F.linear(x, st.tensor(p + "self_attn.q_proj.weight")).view(T, NH, D)
        k = F.linear(x, st.tensor(p + "self_attn.k_proj.weight")).view(T, KV, D)
        v = F.linear(x, st.tensor(p + "self_attn.v_proj.weight")).view(T, KV, D)
        g = F.linear(x, st.tensor(p + "self_attn.gate_proj.weight"))
        q = rms_norm(q, None, eps) * qk_scale
        k = rms_norm(k, None, eps)
        if tc["layer_rope_theta"][i]:
            q = apply_rope(q, cos_r, sin_r)
            k = apply_rope(k, cos_r, sin_r)
        k_rep = k.repeat_interleave(NH // KV, dim=1)
        v_rep = v.repeat_interleave(NH // KV, dim=1)
        sc = torch.einsum("qhd,khd->hqk", q.float(), k_rep.float()) / math.sqrt(D)
        is_sliding = tc["layer_types"][i] == "sliding_attention"
        idx_q = torch.arange(T)[:, None]
        idx_k = torch.arange(T)[None, :]
        mask = idx_k <= idx_q
        if is_sliding:
            mask = mask & ((idx_q - idx_k) < win)
        sc = sc.masked_fill(~mask[None, :, :], -1e9)
        pr = torch.softmax(sc, dim=-1).to(torch.bfloat16)
        ao = torch.einsum("hqk,khd->qhd", pr.float(), v_rep.float()).to(torch.bfloat16).reshape(T, NH * D)
        ao = (ao.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
        y = F.linear(ao, st.tensor(p + "self_attn.o_proj.weight"))
        h = res + rms_norm(y, st.tensor(p + "post_attention_layernorm.weight"), peps, centered=True)

        res = h
        x = rms_norm(h, st.tensor(p + "pre_feedforward_layernorm.weight"), eps, centered=True)
        mg = F.linear(x, st.tensor(p + "mlp.gate_proj.weight"))
        mu = F.linear(x, st.tensor(p + "mlp.up_proj.weight"))
        my = F.linear((F.silu(mg.float()) * mu.float()).to(torch.bfloat16), st.tensor(p + "mlp.down_proj.weight"))
        h = res + rms_norm(my, st.tensor(p + "post_feedforward_layernorm.weight"), peps, centered=True)
        saved_layers[i] = h.clone()
        if i % 13 == 12:
            print(f"  target L{i:02d} done (norm={float(h.float().norm()):.3f})", flush=True)

    h_final = rms_norm(h, st.tensor("model.language_model.norm.weight"), eps, centered=False)
    lm_w = st.tensor("lm_head.weight")
    logits = F.linear(h_final[-1:].float(), lm_w.float())[0]
    logits = softcap * torch.tanh(logits * (out_mult / softcap))
    topv, topi = logits.topk(16)
    out = {
        "tokens": toks,
        "layers": L,
        "top1_id": int(topi[0].item()),
        "top16_ids": topi.tolist(),
        "top16_vals": [round(float(x), 5) for x in topv.tolist()],
        "last_logits_norm": float(logits.norm()),
    }
    print(f"TARGET DONE: top1={out['top1_id']} top5={out['top16_ids'][:5]} vals={out['top16_vals'][:5]}", flush=True)

    if args.assistant and L == int(tc["num_hidden_layers"]):
        df_cfg = json.load(open(os.path.join(args.assistant, "config.json")))
        df_st = LazySafetensors(args.assistant)
        tids = df_cfg["dflash_config"]["target_layer_ids"]
        for mode, shift in [("1based_after_prev", -1), ("0based_after_idx", 0)]:
            for en in (False, True):
                ctx_taps = torch.cat([saved_layers[t + shift] for t in tids], dim=-1)
                r = run_dflash2(df_st, df_cfg, embed_w, lm_w, ctx_taps, out["top1_id"], T,
                                out_mult, softcap, use_embed_norm=en, rms_eps=eps)
                tag = f"{mode}_embnorm{int(en)}"
                out[tag] = r
                print(f"  DF2[{tag}]: draft={r['draft_tokens'][:8]} top1_val={r['unary_top1_val'][:6]}", flush=True)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
