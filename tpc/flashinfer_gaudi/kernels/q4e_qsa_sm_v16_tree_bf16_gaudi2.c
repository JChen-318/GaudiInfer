// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Speculative Tree (and Linear) QSA Dense Softmax (LUT-free, exact F32 over BF16 QK [S, 12*16, 2]):
// Every prefix key s < pos0 is visible to all 16 nodes; speculative key pos0 + j (j in 0..15) is visible to node t
// iff bit j of anc_mask[t] is 1! For linear chain, anc_mask[t] = (1 << (t + 1)) - 1 (exact causal mask!).
// Tensors (dim 0 fastest):
//   sc       bf16 [S, 12*16, 2]
//   pos0     i32  [1]
//   anc_mask i32  [16]
//   probs    bf16 [S, 12*16, 2]
// Index space: [24 * 16] (384 items across 24 TPCs). Params: none.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64 v16_sm_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

__local__ float64 v16_sm_ev[16];
__local__ float64 v16_sm_od[16];

void main(tensor sc, tensor pos0, tensor anc_mask, tensor probs)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(sc, 0);
    const int nvec = S >> 7;
    const int R = get_dim_size(sc, 1);  // G * T (96/192 for G=12; 32/64/128 for G=8)
    const int G = (R == 96 || R == 192) ? 12 : 8;
    const int T = R / G;
    const int64 ev_base = ((int64)read_lane_id_4b_b()) << 1;
    const int64 od_base = ev_base + 1;
    const float scale = 0.0625f;

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    int masks[16];
    for (int t = 0; t < T; ++t) {
        int5 mc = {t, 0, 0, 0, 0};
        masks[t] = s_i32_ld_g((__global__ int*)gen_addr(mc, anc_mask));
    }

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int kv = idx / R;
        const int r  = idx - kv * R;
        const int t  = r / G;
        const int mask_t = masks[t];

        float64 vmax = -1.0e30f;
        for (int i = 0; i < nvec; ++i) {
            const int s0 = i << 7;
            int5 c = {s0, r, kv, 0, 0};
            if (s0 >= p0 + 16) {
                v16_sm_ev[i] = -1.0e30f;
                v16_sm_od[i] = -1.0e30f;
                continue;
            }
            const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, sc));
            float64 ve = f.v1 * scale;
            float64 vo = f.v2 * scale;
            if (s0 + 128 > p0) {
                const int64 le = ev_base + s0;
                const int64 lo = od_base + s0;
                const float64 fe = ve, fo = vo;
                ve = v_f32_sel_less_i32_b(le, p0, fe, -1.0e30f);
                vo = v_f32_sel_less_i32_b(lo, p0, fo, -1.0e30f);
                #pragma loop_unroll(1)
                for (int j = 0; j < 16; ++j) {
                    if ((mask_t >> j) & 1) {
                        const int pj = p0 + j;
                        if (pj < S && pj >= s0 && pj < s0 + 128) {
                            if ((pj & 1) == 0) ve = v_f32_sel_eq_i32_b(le, pj, fe, ve);
                            else               vo = v_f32_sel_eq_i32_b(lo, pj, fo, vo);
                        }
                    }
                }
            }
            v16_sm_ev[i] = ve;
            v16_sm_od[i] = vo;
            vmax = v_f32_max_b(vmax, v_f32_max_b(ve, vo));
        }
        vmax = v16_sm_max64(vmax);

        float64 esum = 0.0f;
        for (int i = 0; i < nvec; ++i) {
            const float64 ee = ink_exp(v16_sm_ev[i] - vmax);
            const float64 eo = ink_exp(v16_sm_od[i] - vmax);
            v16_sm_ev[i] = ee;
            v16_sm_od[i] = eo;
            esum = esum + ee + eo;
        }
        const float64 inv_sum = ink_recip(row_sum(esum));

        for (int i = 0; i < nvec; ++i) {
            float64_pair_t p = {v16_sm_ev[i] * inv_sum, v16_sm_od[i] * inv_sum};
            int5 oc = {i << 7, r, kv, 0, 0};
            v_bf16_st_tnsr(oc, probs, v_convert_f32_to_bf16_all_b(p));
        }
    }
}
