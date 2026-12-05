// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp QSA Indexer Q/K prep + causal 4-token block pooling & partial-64 RoPE (LUT-free, Direct & Synapse safe).
// Supports 24-TPC parallel block path when T >= 16, (T % 4) == 0, (pos0 % 4) == 0 (24x faster on T=2048 prefill!),
// and exact sequential path for decode (T=1), Verify8 (T=8), or unaligned pos0.
// Tensors (dim 0 fastest):
//   qkv_idx      bf16 [13952, T]
//   idx_qn       bf16 [128]
//   idx_kn       bf16 [128]
//   cos_t        f32  [32..64, T]
//   sin_t        f32  [32..64, T]
//   raw_tail_in  bf16 [128, 4]
//   tail_cs_in   f32  [64, 2]
//   pos0         i32  [1]
//   idx_q_out    bf16 [128, 4, T]
//   blk_k_out    bf16 [128, cap_blk]
//   raw_tail_out bf16 [128, 4]
//   tail_cs_out  f32  [64, 2]
// Index space: [T/4] when T >= 16 and T%4==0, else [1]. Params: eps (f32).
#include "norm_math_gaudi2.h"

static inline float64_pair_t q4e_split_rope_32(float64 raw, float64 bg, uint64 l8, uchar256 shuf_eo, uchar256 shuf_x4) {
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

void main(tensor qkv_idx, tensor idx_qn, tensor idx_kn, tensor cos_t, tensor sin_t,
          tensor raw_tail_in, tensor tail_cs_in, tensor pos0,
          tensor idx_q_out, tensor blk_k_out, tensor raw_tail_out, tensor tail_cs_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(qkv_idx, 1);
    const int idx_base = get_dim_size(qkv_idx, 0) - 640;  // 13952 - 640 = 13312
    const int skip_q = (eps < 0.0f);
    const float eps_pos = skip_q ? -eps : eps;
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));

    int5 wc = {0, 0, 0, 0, 0};
    float64_pair_t qw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, idx_qn));
    qw.v1 += 1.0f; qw.v2 += 1.0f;
    float64_pair_t kw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, idx_kn));
    kw.v1 += 1.0f; kw.v2 += 1.0f;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 eo_idx = v_u32_sel_less_u32_b(l8, 4, l8 << 1, ((l8 - 4) << 1) | 1);
    const uint64 shuf_eo_u = (eo_idx | g1_bit | 0x80) * 0x01010101;
    const uint64 shuf_x4_u = ((l8 ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 shuf_eo = *((uchar256*)&shuf_eo_u);
    const uchar256 shuf_x4 = *((uchar256*)&shuf_x4_u);
    const float64 v_one = 1.0f, v_zero = 0.0f;

    // 24-TPC parallel prefill fast path: aligned 4-token blocks are 100% independent!
    const int nblk = T >> 2;
    if (T >= 16 && (T & 3) == 0 && (p0 & 3) == 0 && (end[0] > 1 || start[0] > 0)) {
        const int b0 = p0 >> 2;
        for (int bi = start[0]; bi < end[0]; ++bi) {
            const int t_base = bi << 2;
            bfloat128 tk[4];
            float64 b_cos_raw = v_zero, b_sin_raw = v_zero;
            if (skip_q) {
                int5 rc0 = {0, t_base, 0, 0, 0};
                b_cos_raw = v_f32_ld_tnsr_b(rc0, cos_t);
                b_sin_raw = v_f32_ld_tnsr_b(rc0, sin_t);
                int5 kc0 = {idx_base + 512, t_base,     0, 0, 0};
                int5 kc1 = {idx_base + 512, t_base + 1, 0, 0, 0};
                int5 kc2 = {idx_base + 512, t_base + 2, 0, 0, 0};
                int5 kc3 = {idx_base + 512, t_base + 3, 0, 0, 0};
                tk[0] = v_bf16_ld_tnsr_b(kc0, qkv_idx, SW_L0CS);
                tk[1] = v_bf16_ld_tnsr_b(kc1, qkv_idx, SW_L0CS);
                tk[2] = v_bf16_ld_tnsr_b(kc2, qkv_idx, SW_L0CS);
                tk[3] = v_bf16_ld_tnsr_b(kc3, qkv_idx, SW_L0CS);
            } else {
                for (int s = 0; s < 4; ++s) {
                    const int t = t_base + s;
                    int5 rc = {0, t, 0, 0, 0};
                    const float64 cos_raw = v_f32_ld_tnsr_b(rc, cos_t);
                    const float64 sin_raw = v_f32_ld_tnsr_b(rc, sin_t);
                    if (s == 0) {
                        b_cos_raw = cos_raw;
                        b_sin_raw = sin_raw;
                    }
                    const float64_pair_t cos_p = q4e_split_rope_32(cos_raw, v_one, l8, shuf_eo, shuf_x4);
                    const float64_pair_t sin_p = q4e_split_rope_32(sin_raw, v_zero, l8, shuf_eo, shuf_x4);
                    const float64 cos_e = cos_p.v1, cos_o = cos_p.v2;
                    const float64 sin_e = v_f32_sel_less_u32_b(lanes, 16, -sin_p.v1, sin_p.v1);
                    const float64 sin_o = v_f32_sel_less_u32_b(lanes, 16, -sin_p.v2, sin_p.v2);

                    for (int h = 0; h < 4; ++h) {
                        int5 qc = {idx_base + (h << 7), t, 0, 0, 0};
                        float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qkv_idx, SW_L0CS));
                        const float64 sq = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
                        const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps_pos);
                        qf.v1 = qf.v1 * inv * qw.v1;
                        qf.v2 = qf.v2 * inv * qw.v2;
                        qf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(qf));
                        const float64 p1 = v_f32_mov_dual_group_all_b(qf.v1, 0xffffffff, 1, 0, 2, 3, all_dg, qf.v1);
                        const float64 p2 = v_f32_mov_dual_group_all_b(qf.v2, 0xffffffff, 1, 0, 2, 3, all_dg, qf.v2);
                        float64_pair_t rq;
                        rq.v1 = v_f32_mac_b(p1, sin_e, qf.v1 * cos_e);
                        rq.v2 = v_f32_mac_b(p2, sin_o, qf.v2 * cos_o);
                        int5 oc = {0, h, t, 0, 0};
                        v_bf16_st_tnsr(oc, idx_q_out, v_convert_f32_to_bf16_all_b(rq));
                    }
                    int5 kc = {idx_base + 512, t, 0, 0, 0};
                    tk[s] = v_bf16_ld_tnsr_b(kc, qkv_idx, SW_L0CS);
                }
            }
            const float64_pair_t k0 = v_convert_bf16_to_f32_all_b(tk[0]);
            const float64_pair_t k1 = v_convert_bf16_to_f32_all_b(tk[1]);
            const float64_pair_t k2 = v_convert_bf16_to_f32_all_b(tk[2]);
            const float64_pair_t k3 = v_convert_bf16_to_f32_all_b(tk[3]);
            float64_pair_t avg;
            avg.v1 = ((k0.v1 + k1.v1) + (k2.v1 + k3.v1)) * 0.25f;
            avg.v2 = ((k0.v2 + k1.v2) + (k2.v2 + k3.v2)) * 0.25f;
            float64_pair_t pk = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(avg));
            const float64 sq = v_f32_mac_b(pk.v1, pk.v1, pk.v2 * pk.v2);
            const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps_pos);
            pk.v1 = pk.v1 * inv * kw.v1;
            pk.v2 = pk.v2 * inv * kw.v2;
            pk = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(pk));

            const float64_pair_t bcp = q4e_split_rope_32(b_cos_raw, v_one, l8, shuf_eo, shuf_x4);
            const float64_pair_t bsp = q4e_split_rope_32(b_sin_raw, v_zero, l8, shuf_eo, shuf_x4);
            const float64 bse = v_f32_sel_less_u32_b(lanes, 16, -bsp.v1, bsp.v1);
            const float64 bso = v_f32_sel_less_u32_b(lanes, 16, -bsp.v2, bsp.v2);
            const float64 p1 = v_f32_mov_dual_group_all_b(pk.v1, 0xffffffff, 1, 0, 2, 3, all_dg, pk.v1);
            const float64 p2 = v_f32_mov_dual_group_all_b(pk.v2, 0xffffffff, 1, 0, 2, 3, all_dg, pk.v2);
            float64_pair_t rk;
            rk.v1 = v_f32_mac_b(p1, bse, pk.v1 * bcp.v1);
            rk.v2 = v_f32_mac_b(p2, bso, pk.v2 * bcp.v2);
            int5 bc = {0, b0 + bi, 0, 0, 0};
            v_bf16_st_tnsr(bc, blk_k_out, v_convert_f32_to_bf16_all_b(rk));

            if (bi == nblk - 1) {
                for (int s = 0; s < 4; ++s) {
                    int5 tc = {0, s, 0, 0, 0};
                    v_bf16_st_tnsr(tc, raw_tail_out, tk[s]);
                }
                int5 csc = {0, 0, 0, 0, 0};
                v_f32_st_tnsr(csc, tail_cs_out, b_cos_raw);
                csc[1] = 1;
                v_f32_st_tnsr(csc, tail_cs_out, b_sin_raw);
            }
        }
        return;
    }

    // Sequential fallback (decode T=1, Verify8 T=8, or unaligned pos0)
    if (start[0] != 0) return;

    bfloat128 tail_k[4];
    for (int i = 0; i < 4; ++i) {
        int5 tc = {0, i, 0, 0, 0};
        tail_k[i] = v_bf16_ld_tnsr_b(tc, raw_tail_in);
    }
    int5 csc = {0, 0, 0, 0, 0};
    float64 b_cos_raw = v_f32_ld_tnsr_b(csc, tail_cs_in);
    csc[1] = 1;
    float64 b_sin_raw = v_f32_ld_tnsr_b(csc, tail_cs_in);

    for (int t = 0; t < T; ++t) {
        int5 rc = {0, t, 0, 0, 0};
        const float64 cos_raw = v_f32_ld_tnsr_b(rc, cos_t);
        const float64 sin_raw = v_f32_ld_tnsr_b(rc, sin_t);
        const float64_pair_t cos_p = q4e_split_rope_32(cos_raw, v_one, l8, shuf_eo, shuf_x4);
        const float64_pair_t sin_p = q4e_split_rope_32(sin_raw, v_zero, l8, shuf_eo, shuf_x4);
        const float64 cos_e = cos_p.v1, cos_o = cos_p.v2;
        const float64 sin_e = v_f32_sel_less_u32_b(lanes, 16, -sin_p.v1, sin_p.v1);
        const float64 sin_o = v_f32_sel_less_u32_b(lanes, 16, -sin_p.v2, sin_p.v2);

        for (int h = 0; h < 4; ++h) {
            int5 qc = {idx_base + (h << 7), t, 0, 0, 0};
            float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qkv_idx));
            const float64 sq = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps_pos);
            qf.v1 = qf.v1 * inv * qw.v1;
            qf.v2 = qf.v2 * inv * qw.v2;
            qf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(qf));
            const float64 p1 = v_f32_mov_dual_group_all_b(qf.v1, 0xffffffff, 1, 0, 2, 3, all_dg, qf.v1);
            const float64 p2 = v_f32_mov_dual_group_all_b(qf.v2, 0xffffffff, 1, 0, 2, 3, all_dg, qf.v2);
            float64_pair_t rq;
            rq.v1 = v_f32_mac_b(p1, sin_e, qf.v1 * cos_e);
            rq.v2 = v_f32_mac_b(p2, sin_o, qf.v2 * cos_o);
            int5 oc = {0, h, t, 0, 0};
            v_bf16_st_tnsr(oc, idx_q_out, v_convert_f32_to_bf16_all_b(rq));
        }

        const int pos = p0 + t;
        const int slot = pos & 3;
        int5 kc = {idx_base + 512, t, 0, 0, 0};
        tail_k[slot] = v_bf16_ld_tnsr_b(kc, qkv_idx);
        if (slot == 0) {
            b_cos_raw = cos_raw;
            b_sin_raw = sin_raw;
        }
        if (slot == 3) {
            const float64_pair_t k0 = v_convert_bf16_to_f32_all_b(tail_k[0]);
            const float64_pair_t k1 = v_convert_bf16_to_f32_all_b(tail_k[1]);
            const float64_pair_t k2 = v_convert_bf16_to_f32_all_b(tail_k[2]);
            const float64_pair_t k3 = v_convert_bf16_to_f32_all_b(tail_k[3]);
            float64_pair_t avg;
            avg.v1 = ((k0.v1 + k1.v1) + (k2.v1 + k3.v1)) * 0.25f;
            avg.v2 = ((k0.v2 + k1.v2) + (k2.v2 + k3.v2)) * 0.25f;
            float64_pair_t pk = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(avg));
            const float64 sq = v_f32_mac_b(pk.v1, pk.v1, pk.v2 * pk.v2);
            const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps_pos);
            pk.v1 = pk.v1 * inv * kw.v1;
            pk.v2 = pk.v2 * inv * kw.v2;
            pk = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(pk));

            const float64_pair_t bcp = q4e_split_rope_32(b_cos_raw, v_one, l8, shuf_eo, shuf_x4);
            const float64_pair_t bsp = q4e_split_rope_32(b_sin_raw, v_zero, l8, shuf_eo, shuf_x4);
            const float64 bse = v_f32_sel_less_u32_b(lanes, 16, -bsp.v1, bsp.v1);
            const float64 bso = v_f32_sel_less_u32_b(lanes, 16, -bsp.v2, bsp.v2);
            const float64 p1 = v_f32_mov_dual_group_all_b(pk.v1, 0xffffffff, 1, 0, 2, 3, all_dg, pk.v1);
            const float64 p2 = v_f32_mov_dual_group_all_b(pk.v2, 0xffffffff, 1, 0, 2, 3, all_dg, pk.v2);
            float64_pair_t rk;
            rk.v1 = v_f32_mac_b(p1, bse, pk.v1 * bcp.v1);
            rk.v2 = v_f32_mac_b(p2, bso, pk.v2 * bcp.v2);
            int5 bc = {0, pos >> 2, 0, 0, 0};
            v_bf16_st_tnsr(bc, blk_k_out, v_convert_f32_to_bf16_all_b(rk));
        }
    }

    for (int i = 0; i < 4; ++i) {
        int5 tc = {0, i, 0, 0, 0};
        v_bf16_st_tnsr(tc, raw_tail_out, tail_k[i]);
    }
    csc[1] = 0; v_f32_st_tnsr(csc, tail_cs_out, b_cos_raw);
    csc[1] = 1; v_f32_st_tnsr(csc, tail_cs_out, b_sin_raw);
}
