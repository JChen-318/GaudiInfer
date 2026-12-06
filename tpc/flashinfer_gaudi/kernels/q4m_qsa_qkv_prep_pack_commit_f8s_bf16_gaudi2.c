// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Fused FP8-Rescale + QSA QKV-Prep (RMSNorm+RoPE) + Q-Pack + KV-Cache Commit + IDX-Tail Rescale!
// Replaces 4 sequential TPC launches + 2 SOB barriers (q4e_fp8_rescale + attn_qkv_prep + q4e_kv_commit + q4e_qsa_qpack_v8)
// with ONE 24-TPC balanced kernel across T=1,4,6,8,16!
// Tensors (dim 0 fastest):
//   0: qkv_raw   bf16 [Nq, T]        (reads raw FP8 MME output; rescales [idx_base..Nq) in-place!)
//   1: x_sc      f32  [64, T]
//   2: w_sint    f32  [Nq]           (pre-interleaved FP8 weight scales, pinned in SRAM!)
//   3: q_norm    bf16 [256]
//   4: k_norm    bf16 [256]
//   5: cos_t     f32  [32, T]
//   6: sin_t     f32  [32, T]
//   7: rows      i32  [T]            (KV cache row index; <0 skipped)
//   8: q_kv      bf16 [256, G*T, KV] (packed Q directly for MME qk; at T=1 identical layout to [256, NH, 1]!)
//   9: gate_out  bf16 [NH*256, T]
//  10: kc        bf16 [256, cap, KV]
//  11: vc        bf16 [256, cap, KV]
//  12: k_new     bf16 [256, T, KV]   (only written when write_kv_new != 0, i.e., sparse verify mode)
//  13: v_new     bf16 [256, T, KV]   (only written when write_kv_new != 0, i.e., sparse verify mode)
// Index space: [((NH/2) + 1) * T] (= 9*T for NH=16: 9 for T=1, 36 for T=4, 54 for T=6, 72=3x24 for T=8, 144=6x24 for T=16!).
// Params: float eps, int write_kv_new.

static inline float64 q4qp_rsqrt_2n(float64 x) {
    float64 y = as_float64((int64)0x5f3759df - (as_int64(x) >> 1));
    const float64 h = 0.5f * x;
    y = y * (1.5f - h * y * y);
    y = y * (1.5f - h * y * y);
    return y;
}

static inline float64 q4qp_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x);
    x += v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                           SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline float64_pair_t q4qp_split_rope_32(float64 raw, float64 bg, uint64 l8, uchar256 shuf_eo, uchar256 shuf_x4) {
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const float64 t = v_f32_shuffle_b(raw, shuf_eo, 0, raw);
    const float64 t_sw = v_f32_mov_group_b(t, 0xffffffff, swap_g, t);
    const float64 t_sw4 = v_f32_shuffle_b(t_sw, shuf_x4, 0, t_sw);
    const float64 ev = v_f32_sel_less_u32_b(l8, 4, t, t_sw4);
    const float64 od = v_f32_sel_less_u32_b(l8, 4, t_sw4, t);
    const float64 ev_g1 = v_f32_mov_group_b(ev, 0xffffffff, swap_g, ev);
    float64 re = v_f32_mov_dual_group_all_b(ev, 0xffffffff, 0, 0, 0, 0,
                                            SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1, bg);
    re = v_f32_mov_dual_group_all_b(ev_g1, 0xffffffff, 1, 1, 0, 0,
                                    SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1, re);
    const float64 od_g0 = v_f32_mov_group_b(od, 0xffffffff, swap_g, od);
    float64 ro = v_f32_mov_dual_group_all_b(od_g0, 0xffffffff, 0, 0, 0, 0,
                                            SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1, bg);
    ro = v_f32_mov_dual_group_all_b(od, 0xffffffff, 1, 1, 0, 0,
                                    SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1, ro);
    float64_pair_t res;
    res.v1 = re;
    res.v2 = ro;
    return res;
}

#define Q4QP_LOAD_RESCALE(COL, ROW, OUT) do {                                            \
        int5 _ic = {(COL), (ROW), 0, 0, 0};                                              \
        int5 _s0 = {(COL), 0, 0, 0, 0}, _s1 = {(COL) + 64, 0, 0, 0, 0};                  \
        (OUT) = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_ic, qkv_raw, SW_L0CS));    \
        (OUT).v1 = (OUT).v1 * (v_f32_ld_tnsr_b(_s0, w_sint, SW_L0CS) * xs);              \
        (OUT).v2 = (OUT).v2 * (v_f32_ld_tnsr_b(_s1, w_sint, SW_L0CS) * xs);              \
    } while (0)

void main(tensor qkv_raw, tensor x_sc, tensor w_sint, tensor q_norm, tensor k_norm,
          tensor cos_t, tensor sin_t, tensor rows,
          tensor q_kv, tensor gate_out, tensor kc, tensor vc, tensor k_new, tensor v_new,
          float eps, int write_kv_new)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int Nq     = get_dim_size(qkv_raw, 0);
    const int NH     = get_dim_size(gate_out, 0) >> 8; // 16
    const int KV     = get_dim_size(kc, 2);            // 2
    const int G      = NH / KV;                        // 8
    const int NQ_P   = NH >> 1;                        // 8 pairs of Q heads
    const int U_TOK  = NQ_P + 1;                       // 9 work items per token
    const int k_base = NH * 512;
    const int v_base = k_base + KV * 256;
    const int idx_base = v_base + KV * 256;
    const int idx_n128 = (Nq - idx_base) >> 7;
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;

    int5 wc0 = {0, 0, 0, 0, 0}, wc1 = {128, 0, 0, 0, 0};
    float128 qw0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, q_norm));
    float128 qw1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, q_norm));
    qw0.v1 += 1.0f; qw0.v2 += 1.0f;
    qw1.v1 += 1.0f; qw1.v2 += 1.0f;
    float128 kw0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, k_norm));
    float128 kw1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, k_norm));
    kw0.v1 += 1.0f; kw0.v2 += 1.0f;
    kw1.v1 += 1.0f; kw1.v2 += 1.0f;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7u;
    const uint64 g1_bit = (lanes & 8u) << 2;
    const uint64 eo_idx = v_u32_sel_less_u32_b(l8, 4, l8 << 1, ((l8 - 4) << 1) | 1);
    const uint64 shuf_eo_u = (eo_idx | g1_bit | 0x80u) * 0x01010101u;
    const uint64 shuf_x4_u = ((l8 ^ 4u) | g1_bit | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((uchar256*)&shuf_eo_u);
    const uchar256 shuf_x4 = *((uchar256*)&shuf_x4_u);
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const float64 v_one = 1.0f, v_zero = 0.0f;

    int last_r = -1;
    int row_r = -1;
    float64 xs = 1.0f;
    float64 cos_e = 1.0f, cos_o = 1.0f, sin_e = 0.0f, sin_o = 0.0f;

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int r = wi / U_TOK;
        const int u = wi - r * U_TOK;
        if (r != last_r) {
            last_r = r;
            int5 xsc = {0, r, 0, 0, 0};
            xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xsc, x_sc));
            int5 rowc = {r, 0, 0, 0, 0};
            row_r = s_i32_ld_g((__global__ int*)gen_addr(rowc, rows));
            int5 rc = {0, r, 0, 0, 0};
            const float64 cos_raw = v_f32_ld_tnsr_b(rc, cos_t);
            const float64 sin_raw = v_f32_ld_tnsr_b(rc, sin_t);
            const float64_pair_t cos_p = q4qp_split_rope_32(cos_raw, v_one, l8, shuf_eo, shuf_x4);
            const float64_pair_t sin_p = q4qp_split_rope_32(sin_raw, v_zero, l8, shuf_eo, shuf_x4);
            cos_e = cos_p.v1; cos_o = cos_p.v2;
            sin_e = v_f32_sel_less_u32_b(lanes, 16, -sin_p.v1, sin_p.v1);
            sin_o = v_f32_sel_less_u32_b(lanes, 16, -sin_p.v2, sin_p.v2);
        }

        if (u < NQ_P) {
            // 2-head interleaved Q RMSNorm + partial RoPE -> packed q_kv [256, G*T, KV] + rescaled gate_out
            const int h = u << 1;
            float128 fa0, fa1, fb0, fb1;
            Q4QP_LOAD_RESCALE(h * 512,           r, fa0);
            Q4QP_LOAD_RESCALE(h * 512 + 128,     r, fa1);
            Q4QP_LOAD_RESCALE((h + 1) * 512,     r, fb0);
            Q4QP_LOAD_RESCALE((h + 1) * 512 + 128, r, fb1);

            float64 sqa = v_f32_mac_b(fa0.v1, fa0.v1, fa0.v2 * fa0.v2);
            float64 sqb = v_f32_mac_b(fb0.v1, fb0.v1, fb0.v2 * fb0.v2);
            sqa = v_f32_mac_b(fa1.v1, fa1.v1, sqa);
            sqb = v_f32_mac_b(fb1.v1, fb1.v1, sqb);
            sqa = v_f32_mac_b(fa1.v2, fa1.v2, sqa);
            sqb = v_f32_mac_b(fb1.v2, fb1.v2, sqb);
            const float64 inva = q4qp_rsqrt_2n(q4qp_sum64(sqa, c4, c2, c1) * (1.0f / 256.0f) + eps);
            const float64 invb = q4qp_rsqrt_2n(q4qp_sum64(sqb, c4, c2, c1) * (1.0f / 256.0f) + eps);

            fa0.v1 = fa0.v1 * inva * qw0.v1; fa0.v2 = fa0.v2 * inva * qw0.v2;
            fa1.v1 = fa1.v1 * inva * qw1.v1; fa1.v2 = fa1.v2 * inva * qw1.v2;
            fb0.v1 = fb0.v1 * invb * qw0.v1; fb0.v2 = fb0.v2 * invb * qw0.v2;
            fb1.v1 = fb1.v1 * invb * qw1.v1; fb1.v2 = fb1.v2 * invb * qw1.v2;

            const float64 pa1 = v_f32_mov_dual_group_all_b(fa0.v1, 0xffffffff, 1, 0, 2, 3, all_dg, fa0.v1);
            const float64 pa2 = v_f32_mov_dual_group_all_b(fa0.v2, 0xffffffff, 1, 0, 2, 3, all_dg, fa0.v2);
            const float64 pb1 = v_f32_mov_dual_group_all_b(fb0.v1, 0xffffffff, 1, 0, 2, 3, all_dg, fb0.v1);
            const float64 pb2 = v_f32_mov_dual_group_all_b(fb0.v2, 0xffffffff, 1, 0, 2, 3, all_dg, fb0.v2);

            float128 ra0, rb0;
            ra0.v1 = v_f32_mac_b(pa1, sin_e, fa0.v1 * cos_e);
            ra0.v2 = v_f32_mac_b(pa2, sin_o, fa0.v2 * cos_o);
            rb0.v1 = v_f32_mac_b(pb1, sin_e, fb0.v1 * cos_e);
            rb0.v2 = v_f32_mac_b(pb2, sin_o, fb0.v2 * cos_o);

            const int kv = h / G;
            const int g  = h - kv * G;
            const int rg = r * G + g;
            int5 qa0 = {0, rg, kv, 0, 0},     qa1 = {128, rg, kv, 0, 0};
            int5 qb0 = {0, rg + 1, kv, 0, 0}, qb1 = {128, rg + 1, kv, 0, 0};
            v_bf16_st_tnsr(qa0, q_kv, v_convert_f32_to_bf16_all_b(ra0));
            v_bf16_st_tnsr(qa1, q_kv, v_convert_f32_to_bf16_all_b(fa1));
            v_bf16_st_tnsr(qb0, q_kv, v_convert_f32_to_bf16_all_b(rb0));
            v_bf16_st_tnsr(qb1, q_kv, v_convert_f32_to_bf16_all_b(fb1));

            float128 ga0, ga1, gb0, gb1;
            Q4QP_LOAD_RESCALE(h * 512 + 256,       r, ga0);
            Q4QP_LOAD_RESCALE(h * 512 + 384,       r, ga1);
            Q4QP_LOAD_RESCALE((h + 1) * 512 + 256, r, gb0);
            Q4QP_LOAD_RESCALE((h + 1) * 512 + 384, r, gb1);
            int5 goa0 = {h * 256,       r, 0, 0, 0}, goa1 = {h * 256 + 128,       r, 0, 0, 0};
            int5 gob0 = {(h + 1) * 256, r, 0, 0, 0}, gob1 = {(h + 1) * 256 + 128, r, 0, 0, 0};
            v_bf16_st_tnsr(goa0, gate_out, v_convert_f32_to_bf16_all_b(ga0));
            v_bf16_st_tnsr(goa1, gate_out, v_convert_f32_to_bf16_all_b(ga1));
            v_bf16_st_tnsr(gob0, gate_out, v_convert_f32_to_bf16_all_b(gb0));
            v_bf16_st_tnsr(gob1, gate_out, v_convert_f32_to_bf16_all_b(gb1));
        } else {
            // K heads: rescale + RMSNorm + partial RoPE -> direct KV cache commit (+ optional k_new for sparse)
            for (int h = 0; h < KV; ++h) {
                float128 f0, f1;
                Q4QP_LOAD_RESCALE(k_base + h * 256,       r, f0);
                Q4QP_LOAD_RESCALE(k_base + h * 256 + 128, r, f1);
                float64 sq = v_f32_mac_b(f0.v1, f0.v1, f0.v2 * f0.v2);
                sq = v_f32_mac_b(f1.v1, f1.v1, sq);
                sq = v_f32_mac_b(f1.v2, f1.v2, sq);
                const float64 inv = q4qp_rsqrt_2n(q4qp_sum64(sq, c4, c2, c1) * (1.0f / 256.0f) + eps);
                f0.v1 = f0.v1 * inv * kw0.v1; f0.v2 = f0.v2 * inv * kw0.v2;
                f1.v1 = f1.v1 * inv * kw1.v1; f1.v2 = f1.v2 * inv * kw1.v2;
                const float64 p1 = v_f32_mov_dual_group_all_b(f0.v1, 0xffffffff, 1, 0, 2, 3, all_dg, f0.v1);
                const float64 p2 = v_f32_mov_dual_group_all_b(f0.v2, 0xffffffff, 1, 0, 2, 3, all_dg, f0.v2);
                float128 r0;
                r0.v1 = v_f32_mac_b(p1, sin_e, f0.v1 * cos_e);
                r0.v2 = v_f32_mac_b(p2, sin_o, f0.v2 * cos_o);
                const bfloat128 kb0 = v_convert_f32_to_bf16_all_b(r0);
                const bfloat128 kb1 = v_convert_f32_to_bf16_all_b(f1);
                if (row_r >= 0) {
                    int5 dc0 = {0, row_r, h, 0, 0}, dc1 = {128, row_r, h, 0, 0};
                    v_bf16_st_tnsr(dc0, kc, kb0);
                    v_bf16_st_tnsr(dc1, kc, kb1);
                }
                if (write_kv_new) {
                    int5 nc0 = {0, r, h, 0, 0}, nc1 = {128, r, h, 0, 0};
                    v_bf16_st_tnsr(nc0, k_new, kb0);
                    v_bf16_st_tnsr(nc1, k_new, kb1);
                }
            }

            // V heads: rescale -> direct KV cache commit (+ optional v_new for sparse)
            for (int h = 0; h < KV; ++h) {
                float128 v0, v1;
                Q4QP_LOAD_RESCALE(v_base + h * 256,       r, v0);
                Q4QP_LOAD_RESCALE(v_base + h * 256 + 128, r, v1);
                const bfloat128 vb0 = v_convert_f32_to_bf16_all_b(v0);
                const bfloat128 vb1 = v_convert_f32_to_bf16_all_b(v1);
                if (row_r >= 0) {
                    int5 dc0 = {0, row_r, h, 0, 0}, dc1 = {128, row_r, h, 0, 0};
                    v_bf16_st_tnsr(dc0, vc, vb0);
                    v_bf16_st_tnsr(dc1, vc, vb1);
                }
                if (write_kv_new) {
                    int5 nc0 = {0, r, h, 0, 0}, nc1 = {128, r, h, 0, 0};
                    v_bf16_st_tnsr(nc0, v_new, vb0);
                    v_bf16_st_tnsr(nc1, v_new, vb1);
                }
            }

            // IDX tail [idx_base..Nq): rescale in-place for q4e_qsa_idx_prep / q4e_qsa_idx_qonly / q4e_qsa_idx_commit!
            for (int c = 0; c < idx_n128; ++c) {
                const int col = idx_base + (c << 7);
                float128 iv;
                Q4QP_LOAD_RESCALE(col, r, iv);
                int5 oc = {col, r, 0, 0, 0};
                v_bf16_st_tnsr(oc, qkv_raw, v_convert_f32_to_bf16_all_b(iv));
            }
        }
    }
}
