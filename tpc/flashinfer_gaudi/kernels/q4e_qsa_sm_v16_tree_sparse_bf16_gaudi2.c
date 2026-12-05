// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=16 Sparse Tree Softmax over compact S=2048 QK [2048, 12*16, 2]!
// Visibility rule matching q4e_qsa_gather_kv_v16_tree_bf16_gaudi2:
//   s in    0..2027: valid iff s < min(pos0 >> 2, 507) * 4
//   s in 2028..2031: valid iff s < 2028 + (pos0 & 3)
//   s in 2032..2047: valid for tree node t iff bit (s - 2032) of anc_mask[t] is 1!
// Tensors (dim 0 fastest):
//   sc       bf16 [2048, 12*16, 2]
//   pos0     i32  [1]
//   anc_mask i32  [16]
//   probs    bf16 [2048, 12*16, 2]
// Index space: [24 * 16] (384 items across 24 TPCs). Params: none.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64 v16_sms_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

__local__ float64 v16_sms_ev[16];
__local__ float64 v16_sms_od[16];

void main(tensor sc, tensor pos0, tensor anc_mask, tensor probs)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int R      = get_dim_size(sc, 1);  // G * T (96/192 for G=12; 32/64/128 for G=8)
    const int G      = (R == 96 || R == 192) ? 12 : 8;
    const int T      = R / G;
    const int64 ev_base = ((int64)read_lane_id_4b_b()) << 1;
    const int64 od_base = ev_base + 1;
    const float scale = 0.0625f;

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    int nb_pref = p0 >> 2;
    if (nb_pref > 507) nb_pref = 507;
    const int hist_lim = nb_pref << 2;        // <= 2028
    const int tail_lim = 2028 + (p0 & 3);     // 2028..2031

    int masks[16];
    for (int t = 0; t < T; ++t) {
        int5 mc = {t, 0, 0, 0, 0};
        masks[t] = s_i32_ld_g((__global__ int*)gen_addr(mc, anc_mask));
    }

    #pragma loop_unroll(1)
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int kv = idx / R;
        const int r  = idx - kv * R;
        const int t  = r / G;
        const int mask_t = masks[t];

        float64 vmax = -1.0e30f;
        // Vectors 0..14 cover s = 0..1919 (pure history)
        #pragma loop_unroll(1)
        for (int i = 0; i < 15; ++i) {
            const int s0 = i << 7;
            int5 c = {s0, r, kv, 0, 0};
            if (s0 >= hist_lim) {
                v16_sms_ev[i] = -1.0e30f;
                v16_sms_od[i] = -1.0e30f;
                continue;
            }
            const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, sc, SW_L0CS));
            float64 ve = f.v1 * scale;
            float64 vo = f.v2 * scale;
            if (s0 + 128 > hist_lim) {
                ve = v_f32_sel_less_i32_b(ev_base + s0, hist_lim, ve, -1.0e30f);
                vo = v_f32_sel_less_i32_b(od_base + s0, hist_lim, vo, -1.0e30f);
            }
            v16_sms_ev[i] = ve;
            v16_sms_od[i] = vo;
            vmax = v_f32_max_b(vmax, v_f32_max_b(ve, vo));
        }

        // Vector 15 covers s = 1920..2047: [1920..hist_lim-1] history + [2028..tail_lim-1] tail + [2032..2047] tree!
        {
            const int s0 = 1920;
            int5 c = {s0, r, kv, 0, 0};
            const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, sc, SW_L0CS));
            const float64 fe = f.v1 * scale;
            const float64 fo = f.v2 * scale;
            const int64 le = ev_base + s0;
            const int64 lo = od_base + s0;
            float64 ve = v_f32_sel_less_i32_b(le, hist_lim, fe, -1.0e30f);
            float64 vo = v_f32_sel_less_i32_b(lo, hist_lim, fo, -1.0e30f);
            // Prefix tail [2028..tail_lim-1]
            const float64 te = v_f32_sel_less_i32_b(le, tail_lim, fe, ve);
            const float64 to = v_f32_sel_less_i32_b(lo, tail_lim, fo, vo);
            ve = v_f32_sel_geq_i32_b(le, 2028, te, ve);
            vo = v_f32_sel_geq_i32_b(lo, 2028, to, vo);
            // Tree nodes [2032..2047] (exact 16-bit ancestor bitmask, also supports T=4 multi-step MTP trees!)
            #pragma loop_unroll(1)
            for (int j = 0; j < 16; ++j) {
                if ((mask_t >> j) & 1) {
                    const int pj = 2032 + j;
                    if ((j & 1) == 0) ve = v_f32_sel_eq_i32_b(le, pj, fe, ve);
                    else              vo = v_f32_sel_eq_i32_b(lo, pj, fo, vo);
                }
            }
            v16_sms_ev[15] = ve;
            v16_sms_od[15] = vo;
            vmax = v_f32_max_b(vmax, v_f32_max_b(ve, vo));
        }

        vmax = v16_sms_max64(vmax);

        float64 esum = 0.0f;
        #pragma loop_unroll(1)
        for (int i = 0; i < 16; ++i) {
            const float64 ee = ink_exp(v16_sms_ev[i] - vmax);
            const float64 eo = ink_exp(v16_sms_od[i] - vmax);
            v16_sms_ev[i] = ee;
            v16_sms_od[i] = eo;
            esum = esum + ee + eo;
        }
        const float64 inv_sum = ink_recip(row_sum(esum));

        #pragma loop_unroll(1)
        for (int i = 0; i < 16; ++i) {
            float64_pair_t p = {v16_sms_ev[i] * inv_sum, v16_sms_od[i] * inv_sum};
            int5 oc = {i << 7, r, kv, 0, 0};
            v_bf16_st_tnsr(oc, probs, v_convert_f32_to_bf16_all_b(p));
        }
    }
}
