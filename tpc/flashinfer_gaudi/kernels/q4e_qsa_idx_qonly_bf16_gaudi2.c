// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Parallel Read-Only QSA Indexer Q Norm + RoPE for 16-Node Speculative Trees!
// Never mutates idx_blk_k_ during verify -> enables full 16-node 0Tr-FGCB-Tree at ANY long context (4K-64K+)!
// Tensors (dim 0 fastest):
//   qkv_idx   bf16 [13952, T]
//   idx_qn    bf16 [128]
//   cos_t     f32  [32, T]
//   sin_t     f32  [32, T]
//   idx_q_out bf16 [128, 4, T]
// Index space: [T] (16 TPCs in parallel!). Params: eps (f32).
#include "norm_math_gaudi2.h"

static inline float64_pair_t qiq_split_rope_32(float64 raw, float64 bg, uint64 l8, uchar256 shuf_eo, uchar256 shuf_x4) {
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const float64 t = v_f32_shuffle_b(raw, shuf_eo, 0, raw);
    const float64 t_sw = v_f32_mov_group_b(t, 0xffffffff, swap_g, t);
    const float64 t_sw4 = v_f32_shuffle_b(t_sw, shuf_x4, 0, t_sw);
    const float64 ev = v_f32_sel_less_u32_b(l8, 4, t, t_sw4);
    const float64 od = v_f32_sel_less_u32_b(l8, 4, t_sw4, t);
    const float64 ev_g1 = v_f32_mov_group_b(ev, 0xffffffff, swap_g, ev);
    float64 re = v_f32_mov_dual_group_all_b(ev, 0xffffffff, 0, 0, 0, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1, bg);
    re = v_f32_mov_dual_group_all_b(ev_g1, 0xffffffff, 1, 1, 0, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1, re);
    const float64 od_g0 = v_f32_mov_group_b(od, 0xffffffff, swap_g, od);
    float64 ro = v_f32_mov_dual_group_all_b(od_g0, 0xffffffff, 0, 0, 0, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1, bg);
    ro = v_f32_mov_dual_group_all_b(od, 0xffffffff, 1, 1, 0, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1, ro);
    float64_pair_t res = {re, ro};
    return res;
}

void main(tensor qkv_idx, tensor idx_qn, tensor cos_t, tensor sin_t, tensor idx_q_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int idx_base = get_dim_size(qkv_idx, 0) - 640;
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;

    int5 wc = {0, 0, 0, 0, 0};
    float64_pair_t qw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, idx_qn));
    qw.v1 += 1.0f; qw.v2 += 1.0f;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 eo_idx = v_u32_sel_less_u32_b(l8, 4, l8 << 1, ((l8 - 4) << 1) | 1);
    const uint64 shuf_eo_u = (eo_idx | g1_bit | 0x80) * 0x01010101;
    const uint64 shuf_x4_u = ((l8 ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 shuf_eo = *((uchar256*)&shuf_eo_u);
    const uchar256 shuf_x4 = *((uchar256*)&shuf_x4_u);
    const float64 v_one = 1.0f, v_zero = 0.0f;

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        int5 rc = {0, t, 0, 0, 0};
        const float64 cos_raw = v_f32_ld_tnsr_b(rc, cos_t);
        const float64 sin_raw = v_f32_ld_tnsr_b(rc, sin_t);
        const float64_pair_t cos_p = qiq_split_rope_32(cos_raw, v_one, l8, shuf_eo, shuf_x4);
        const float64_pair_t sin_p = qiq_split_rope_32(sin_raw, v_zero, l8, shuf_eo, shuf_x4);
        const float64 cos_e = cos_p.v1, cos_o = cos_p.v2;
        const float64 sin_e = v_f32_sel_less_u32_b(lanes, 16, -sin_p.v1, sin_p.v1);
        const float64 sin_o = v_f32_sel_less_u32_b(lanes, 16, -sin_p.v2, sin_p.v2);

        #pragma loop_unroll(1)
        for (int h = 0; h < 4; ++h) {
            int5 qc = {idx_base + (h << 7), t, 0, 0, 0};
            float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qkv_idx, SW_L0CS));
            const float64 sq = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps);
            qf.v1 = qf.v1 * inv * qw.v1;
            qf.v2 = qf.v2 * inv * qw.v2;
            qf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(qf));
            const float64 p1 = v_f32_mov_dual_group_all_b(qf.v1, 0xffffffff, 1, 0, 2, 3, all_dg, qf.v1);
            const float64 p2 = v_f32_mov_dual_group_all_b(qf.v2, 0xffffffff, 1, 0, 2, 3, all_dg, qf.v2);
            float64_pair_t rq = {v_f32_mac_b(p1, sin_e, qf.v1 * cos_e),
                                 v_f32_mac_b(p2, sin_o, qf.v2 * cos_o)};
            int5 oc = {0, h, t, 0, 0};
            v_bf16_st_tnsr(oc, idx_q_out, v_convert_f32_to_bf16_all_b(rq));
        }
    }
}
