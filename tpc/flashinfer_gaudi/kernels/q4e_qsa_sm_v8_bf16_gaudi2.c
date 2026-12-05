// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T<=8 QSA causal softmax (LUT-free, exact F32 over BF16 QK scores [S, 12*T, 2]):
// Row r = t*12 + g has:
//   use_mask == 0 (dense S <= 2048): valid keys [0 .. pos0[0] + t]
//   use_mask != 0 (sparse S = 2176): valid keys [0 .. 2048 + ((pos0[0] + t + 1) & 3) - 1]
// Tensors (dim 0 fastest): sc bf16 [S, 12*T, 2], pos0 i32 [1], probs bf16 [S, 12*T, 2].
// Index space: [24 * T] (192 items across 24 TPCs for T=8). Params: use_mask (i32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64 v8_sm_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

__local__ float64 v8_sm_ev[18];
__local__ float64 v8_sm_od[18];

void main(tensor sc, tensor pos0, tensor probs, int use_mask)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(sc, 0);
    const int nvec = S >> 7;
    const int R = get_dim_size(sc, 1);  // G * T
    const int G = (use_mask >> 8) ? (use_mask >> 8) : 12;
    const int mask = use_mask & 1;
    const int64 ev_base = ((int64)read_lane_id_4b_b()) << 1;
    const int64 od_base = ev_base + 1;
    const float scale = 0.0625f;

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int kv = idx / R;
        const int r  = idx - kv * R;
        const int t  = r / G;
        const int L  = p0 + t + 1;
        const int valid_len = mask ? (2048 + (L & 3)) : L;

        float64 vmax = -1.0e30f;
        for (int i = 0; i < nvec; ++i) {
            const int s0 = i << 7;
            int5 c = {s0, r, kv, 0, 0};
            const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, sc));
            const float64 ve = v_f32_sel_less_i32_b(ev_base + s0, valid_len, f.v1 * scale, -1.0e30f);
            const float64 vo = v_f32_sel_less_i32_b(od_base + s0, valid_len, f.v2 * scale, -1.0e30f);
            v8_sm_ev[i] = ve;
            v8_sm_od[i] = vo;
            vmax = v_f32_max_b(vmax, v_f32_max_b(ve, vo));
        }
        vmax = v8_sm_max64(vmax);

        float64 esum = 0.0f;
        for (int i = 0; i < nvec; ++i) {
            const float64 ee = ink_exp(v8_sm_ev[i] - vmax);
            const float64 eo = ink_exp(v8_sm_od[i] - vmax);
            v8_sm_ev[i] = ee;
            v8_sm_od[i] = eo;
            esum = esum + ee + eo;
        }
        const float64 inv_sum = ink_recip(row_sum(esum));

        for (int i = 0; i < nvec; ++i) {
            float64_pair_t p;
            p.v1 = v8_sm_ev[i] * inv_sum;
            p.v2 = v8_sm_od[i] * inv_sum;
            int5 oc = {i << 7, r, kv, 0, 0};
            v_bf16_st_tnsr(oc, probs, v_convert_f32_to_bf16_all_b(p));
        }
    }
}
