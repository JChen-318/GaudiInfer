// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 VeriCompact Pass 2: vectorized 64-lane softmax over candidate blocks [start_blk, end_blk).
// Tensors (dim 0 fastest):
//   sc_in  f32 [max_blks, 16, 2, 3]
//   pr_out f32 [max_blks, 16, 2, 3]
// Index space: [96] (flat si*32 + kv*16 + g). Params: start_blk, end_blk.
#include "m15_math_gaudi2.h"

__local__ float64 m15_vsm_e[128];  // 128 * 256 B = 32 KiB VLM (up to 8192 blocks = 262K ctx; zero self-RAW!)

void main(tensor sc_in, tensor pr_out, int start_blk, int end_blk)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int64 lanes = (int64)read_lane_id_4b_b();
    if (end_blk > 8192) end_blk = 8192;
    const int v_beg = start_blk >> 6;
    int v_end = (end_blk + 63) >> 6;
    if (v_beg < 0 || v_beg >= 128 || v_beg >= v_end) return;
    if (v_end > 128) v_end = 128;
    const float64 neg_inf = (float64)(-1.0e30f);
    const float64 log2e = (float64)1.4426950408889634f;

    for (int row = start[0]; row < end[0]; ++row) {
        const int si = row >> 5;
        const int rem = row & 31;
        const int kv = rem >> 4;
        const int g  = rem & 15;

        float64 vmax = neg_inf;
        for (int vi = v_beg; vi < v_end; ++vi) {
            const int b0 = vi << 6;
            const int64 bidx = lanes + b0;
            int5 ic = {b0, g, kv, si, 0};
            const float64 x = v_f32_ld_tnsr_b(ic, sc_in, SW_L0CS);
            const bool64 ok = v_i32_cmp_leq_b((int64)start_blk, bidx) & v_i32_cmp_less_b(bidx, end_blk);
            vmax = v_f32_max_b(vmax, v_f32_mov_vb(x, 0, neg_inf, ok, 0));
        }
        vmax = m5_r_max64(vmax);
        const float64 neg_m = -(vmax * log2e);

        float64 esum = (float64)0.0f;
        for (int vi = v_beg; vi < v_end; ++vi) {
            const int b0 = vi << 6;
            const int64 bidx = lanes + b0;
            int5 ic = {b0, g, kv, si, 0};
            const float64 x = v_f32_ld_tnsr_b(ic, sc_in, SW_L0CS);
            const bool64 ok = v_i32_cmp_leq_b((int64)start_blk, bidx) & v_i32_cmp_less_b(bidx, end_blk);
            const float64 e = v_f32_mov_vb(m15_exp2_le0_64(v_f32_mac_b(x, log2e, neg_m)), 0, (float64)0.0f, ok, 0);
            m15_vsm_e[vi] = e;
            esum += e;
        }
        const float64 inv = m15_recip_fast64(v_f32_max_b(m5_r_sum64(esum), (float64)1.0e-30f));
        for (int vi = v_beg; vi < v_end; ++vi) {
            int5 ic = {vi << 6, g, kv, si, 0};
            v_f32_st_tnsr(ic, pr_out, m15_vsm_e[vi] * inv);
        }
    }
}
