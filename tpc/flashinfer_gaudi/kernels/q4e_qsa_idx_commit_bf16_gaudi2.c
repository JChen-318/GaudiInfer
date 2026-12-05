// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fast Commit-Only QSA Indexer K Block Commit (skips dead 4-head idx_q, reads dynamic acc from c_acc!).
// Runs after kv_compact (so qkv_idx & cos/sin rows 0..acc-1 are already compacted!) -> 5x faster than idx_prep
// and removes `acc` from commit plan cache keys!
// Tensors (dim 0 fastest):
//   qkv_idx      bf16 [13952, 16]
//   idx_kn       bf16 [128]
//   cos_t        f32  [32, 16]
//   sin_t        f32  [32, 16]
//   raw_tail_in  bf16 [128, 4]
//   tail_cs_in   f32  [64, 2]
//   pos0         i32  [1]
//   acc_buf      i32  [1]
//   blk_k_out    bf16 [128, cap_blk]
//   raw_tail_out bf16 [128, 4]
//   tail_cs_out  f32  [64, 2]
// Index space: [1]. Params: eps (f32).
#include "norm_math_gaudi2.h"

static inline float64_pair_t qic_split_rope_32(float64 raw, float64 bg, uint64 l8, uchar256 shuf_eo, uchar256 shuf_x4) {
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

void main(tensor qkv_idx, tensor idx_kn, tensor cos_t, tensor sin_t,
          tensor raw_tail_in, tensor tail_cs_in, tensor pos0, tensor acc_buf,
          tensor blk_k_out, tensor raw_tail_out, tensor tail_cs_out, float eps)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int idx_k_off = get_dim_size(qkv_idx, 0) - 128;  // 13952 - 128 = 13824
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;

    int5 pc = {0, 0, 0, 0, 0};
    const int p0  = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const int acc = s_i32_ld_g((__global__ int*)gen_addr(pc, acc_buf));

    int5 wc = {0, 0, 0, 0, 0};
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

    bfloat128 tail_k[4];
    for (int i = 0; i < 4; ++i) {
        int5 tc = {0, i, 0, 0, 0};
        tail_k[i] = v_bf16_ld_tnsr_b(tc, raw_tail_in);
    }
    int5 csc = {0, 0, 0, 0, 0};
    float64 b_cos_raw = v_f32_ld_tnsr_b(csc, tail_cs_in);
    csc[1] = 1;
    float64 b_sin_raw = v_f32_ld_tnsr_b(csc, tail_cs_in);

    #pragma loop_unroll(1)
    for (int k = 0; k < acc; ++k) {
        const int pos  = p0 + k;
        const int slot = pos & 3;
        int5 kc = {idx_k_off, k, 0, 0, 0};
        tail_k[slot] = v_bf16_ld_tnsr_b(kc, qkv_idx);
        if (slot == 0) {
            int5 rc = {0, k, 0, 0, 0};
            b_cos_raw = v_f32_ld_tnsr_b(rc, cos_t);
            b_sin_raw = v_f32_ld_tnsr_b(rc, sin_t);
        }
        if (slot == 3) {
            const float64_pair_t k0 = v_convert_bf16_to_f32_all_b(tail_k[0]);
            const float64_pair_t k1 = v_convert_bf16_to_f32_all_b(tail_k[1]);
            const float64_pair_t k2 = v_convert_bf16_to_f32_all_b(tail_k[2]);
            const float64_pair_t k3 = v_convert_bf16_to_f32_all_b(tail_k[3]);
            float64_pair_t avg = {((k0.v1 + k1.v1) + (k2.v1 + k3.v1)) * 0.25f,
                                  ((k0.v2 + k1.v2) + (k2.v2 + k3.v2)) * 0.25f};
            float64_pair_t pk = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(avg));
            const float64 sq = v_f32_mac_b(pk.v1, pk.v1, pk.v2 * pk.v2);
            const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps);
            pk.v1 = pk.v1 * inv * kw.v1;
            pk.v2 = pk.v2 * inv * kw.v2;
            pk = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(pk));

            const float64_pair_t bcp = qic_split_rope_32(b_cos_raw, v_one, l8, shuf_eo, shuf_x4);
            const float64_pair_t bsp = qic_split_rope_32(b_sin_raw, v_zero, l8, shuf_eo, shuf_x4);
            const float64 bse = v_f32_sel_less_u32_b(lanes, 16, -bsp.v1, bsp.v1);
            const float64 bso = v_f32_sel_less_u32_b(lanes, 16, -bsp.v2, bsp.v2);
            const float64 p1 = v_f32_mov_dual_group_all_b(pk.v1, 0xffffffff, 1, 0, 2, 3, all_dg, pk.v1);
            const float64 p2 = v_f32_mov_dual_group_all_b(pk.v2, 0xffffffff, 1, 0, 2, 3, all_dg, pk.v2);
            float64_pair_t rk = {v_f32_mac_b(p1, bse, pk.v1 * bcp.v1),
                                 v_f32_mac_b(p2, bso, pk.v2 * bcp.v2)};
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
