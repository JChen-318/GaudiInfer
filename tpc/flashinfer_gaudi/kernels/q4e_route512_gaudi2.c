// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp MoE router: 512 experts, top-10 BEFORE exp (100% mathematically equivalent for norm_topk_prob=true!),
// deterministic lower-index tie-break, F32 softmax over the 10 winners, BF16-rounded weights.
// Eliminates 94% of exp() + global sum over 512 experts! LUT-free (Direct & Synapse safe).
// Tensors (dim 0 fastest): logits bf16 [512, T] (or slice of [1792, T]), idx i32 [10, T], rw f32 [10, T].
// Index space: [T]. Params: none.
#include "ink_math_gaudi2.h"

static inline float64 r_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}
static inline float64 r_min64(float64 x) {
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_min_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_min_b(v_f32_min_b(a, b), v_f32_min_b(c, d));
}
static inline float64 r_sum64(float64 x) {
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, 0);
    const float64 a = v_f32_shuffle_b(x, (uchar256)0x80, 0, x) + v_f32_shuffle_b(x, (uchar256)0x81, 0, x);
    const float64 b = v_f32_shuffle_b(x, (uchar256)0x82, 0, x) + v_f32_shuffle_b(x, (uchar256)0x83, 0, x);
    const float64 c = v_f32_shuffle_b(x, (uchar256)0x84, 0, x) + v_f32_shuffle_b(x, (uchar256)0x85, 0, x);
    const float64 d = v_f32_shuffle_b(x, (uchar256)0x86, 0, x) + v_f32_shuffle_b(x, (uchar256)0x87, 0, x);
    return (a + b) + (c + d);
}

static inline float64 rt_exp1(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.0f), 88.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 q = 0.0013333558f;
    q = v_f32_mac_b(q, f, 0.0096181291f);
    q = v_f32_mac_b(q, f, 0.0555041087f);
    q = v_f32_mac_b(q, f, 0.2402265070f);
    q = v_f32_mac_b(q, f, 0.6931471806f);
    q = v_f32_mac_b(q, f, 1.0f);
    return q * as_float64((n + 127) << 23);
}

void main(tensor logits, tensor idx, tensor rw)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const uint64 ulanes = read_lane_id_4b_b();
    const float64 lane_f = v_convert_i32_to_f32_b((int64)ulanes, 0);
    const float64 i0 = lane_f * 2.0f, i1 = i0 + 1.0f;
    const float64 i2 = i0 + 128.0f,   i3 = i1 + 128.0f;
    const float64 i4 = i0 + 256.0f,   i5 = i1 + 256.0f;
    const float64 i6 = i0 + 384.0f,   i7 = i1 + 384.0f;

    const int t0 = start[0], t1 = end[0];
    if (t0 >= t1) return;
    int5 c0 = {0, t0, 0, 0, 0}, c1 = {128, t0, 0, 0, 0}, c2 = {256, t0, 0, 0, 0}, c3 = {384, t0, 0, 0, 0};
    bfloat128 b0 = v_bf16_ld_tnsr_b(c0, logits, SW_L0CS);
    bfloat128 b1 = v_bf16_ld_tnsr_b(c1, logits, SW_L0CS);
    bfloat128 b2 = v_bf16_ld_tnsr_b(c2, logits, SW_L0CS);
    bfloat128 b3 = v_bf16_ld_tnsr_b(c3, logits, SW_L0CS);

    #pragma loop_unroll(1)
    for (int t = t0; t < t1; ++t) {
        const float64_pair_t f01 = v_convert_bf16_to_f32_all_b(b0);
        const float64_pair_t f23 = v_convert_bf16_to_f32_all_b(b1);
        const float64_pair_t f45 = v_convert_bf16_to_f32_all_b(b2);
        const float64_pair_t f67 = v_convert_bf16_to_f32_all_b(b3);
        if (t + 1 < t1) {
            c0[1] = t + 1; c1[1] = t + 1; c2[1] = t + 1; c3[1] = t + 1;
            b0 = v_bf16_ld_tnsr_b(c0, logits, SW_L0CS);
            b1 = v_bf16_ld_tnsr_b(c1, logits, SW_L0CS);
            b2 = v_bf16_ld_tnsr_b(c2, logits, SW_L0CS);
            b3 = v_bf16_ld_tnsr_b(c3, logits, SW_L0CS);
        }
        float64 p0 = f01.v1, p1 = f01.v2, p2 = f23.v1, p3 = f23.v2;
        float64 p4 = f45.v1, p5 = f45.v2, p6 = f67.v1, p7 = f67.v2;

        // Register-resident top-10 directly on raw F32 logits (strictly monotonic with softmax, lower-id tie-break!)
        float64 out_e = 0.0f, out_v = -1.0e30f;
        float64 top_max = 0.0f;
        #pragma loop_unroll(1)
        for (int k = 0; k < 10; ++k) {
            const float64 a0 = v_f32_max_b(p0, p1), a1 = v_f32_max_b(p2, p3);
            const float64 a2 = v_f32_max_b(p4, p5), a3 = v_f32_max_b(p6, p7);
            const float64 m = r_max64(v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3)));
            if (k == 0) top_max = m;

            const float64 e0 = v_f32_min_b(v_f32_sel_eq_f32_b(p0, m, i0, 1.0e9f), v_f32_sel_eq_f32_b(p1, m, i1, 1.0e9f));
            const float64 e1 = v_f32_min_b(v_f32_sel_eq_f32_b(p2, m, i2, 1.0e9f), v_f32_sel_eq_f32_b(p3, m, i3, 1.0e9f));
            const float64 e2 = v_f32_min_b(v_f32_sel_eq_f32_b(p4, m, i4, 1.0e9f), v_f32_sel_eq_f32_b(p5, m, i5, 1.0e9f));
            const float64 e3 = v_f32_min_b(v_f32_sel_eq_f32_b(p6, m, i6, 1.0e9f), v_f32_sel_eq_f32_b(p7, m, i7, 1.0e9f));
            const float64 best_e = r_min64(v_f32_min_b(v_f32_min_b(e0, e1), v_f32_min_b(e2, e3)));

            out_e = v_f32_sel_eq_f32_b(lane_f, (float)k, best_e, out_e);
            out_v = v_f32_sel_eq_f32_b(lane_f, (float)k, m, out_v);

            p0 = v_f32_sel_eq_f32_b(i0, best_e, -1.0e30f, p0);
            p1 = v_f32_sel_eq_f32_b(i1, best_e, -1.0e30f, p1);
            p2 = v_f32_sel_eq_f32_b(i2, best_e, -1.0e30f, p2);
            p3 = v_f32_sel_eq_f32_b(i3, best_e, -1.0e30f, p3);
            p4 = v_f32_sel_eq_f32_b(i4, best_e, -1.0e30f, p4);
            p5 = v_f32_sel_eq_f32_b(i5, best_e, -1.0e30f, p5);
            p6 = v_f32_sel_eq_f32_b(i6, best_e, -1.0e30f, p6);
            p7 = v_f32_sel_eq_f32_b(i7, best_e, -1.0e30f, p7);
        }

        // Single exp() ONLY on the 10 winners -> exact normalized top-10 softmax weights!
        const float64 out_w = v_f32_sel_less_f32_b(lane_f, 10.0f, rt_exp1(out_v - top_max), 0.0f);
        const float64 wn = out_w * ink_recip(r_sum64(out_w));
        float64_pair_t wp;
        wp.v1 = wn; wp.v2 = wn;
        const float64 wn_bf16 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wp)).v1;

        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, idx, v_convert_f32_to_i32_b(out_e, SW_RHNE), 9, 0);
        v_f32_st_tnsr_partial(oc, rw, wn_bf16, 9, 0);
    }
}
