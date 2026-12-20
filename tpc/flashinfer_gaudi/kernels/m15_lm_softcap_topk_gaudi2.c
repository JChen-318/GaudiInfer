// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Softcap + Exact Argmax + Streaming Exact Top-4/lane Shortlist over F32 logits [V=202048, T].
// V = 202048 = 3157 * 64 (exact multiple of 64, NOT 128!).
// Modes:
//   mode == 0 (grid=[24]):      24-TPC exact argmax partials -> part_val[64, 24, T], part_idx[64, 24, T]
//   mode == 1 (grid=[1]):       reduce 24 argmax partials -> out_argmax[T] (and out_val[0, T])
//   mode == 2 (grid=[24]):      in-place FP8 rescale + softcap on logits[V, T]
//   mode == 3 (grid=[P * T]):   1-pass streaming exact Top-4/lane certificate (same math as m5_logits_topk_f32!)
//                               writes part_val[256, P, T], part_idx[256, P, T], part_meta[64, P, T]
//                               with optional softcap applied to the 256 winning logits per partition!
// Scalars: mode, P, use_wsc, use_softcap, mult_div_cap_bits, cap_bits.
#include "m15_math_gaudi2.h"

void main(tensor logits, tensor w_sc, tensor x_sc,
          tensor part_val, tensor part_idx, tensor part_meta,
          tensor out_val, tensor out_argmax,
          int mode, int P, int use_wsc, int use_softcap, int mult_div_cap_bits, int cap_bits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits, 0);
    const int T = get_dim_size(logits, 1);
    const int nv = V >> 6;  // 202048 / 64 = 3157
    const float64 mdc = (float64)as_float(mult_div_cap_bits);
    const float64 sc_cap = (float64)as_float(cap_bits);

    if (mode == 2) {
        const int per = (nv + 23) / 24;
        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int v0 = tid * per;
            int v1 = v0 + per;
            if (v1 > nv) v1 = nv;
            for (int t = 0; t < T; ++t) {
                float64 xs = (float64)1.0f;
                if (use_wsc) {
                    int5 xc = {0, t, 0, 0, 0};
                    xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
                }
                for (int vi = v0; vi < v1; ++vi) {
                    const int j = vi << 6;
                    int5 lc = {j, t, 0, 0, 0};
                    float64 x = v_f32_ld_tnsr_b(lc, logits);
                    if (use_wsc) {
                        int5 wc = {j, 0, 0, 0, 0};
                        x = (x * xs) * v_f32_ld_tnsr_b(wc, w_sc, SW_L0CS);
                    }
                    if (use_softcap) x = sc_cap * m15_tanh64(x * mdc);
                    v_f32_st_tnsr(lc, logits, x);
                }
            }
        }
        return;
    }

    if (mode == 0) {
        const int per = (nv + 23) / 24;
        const int64 lanes = (int64)read_lane_id_4b_b();
        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int v0 = tid * per;
            int v1 = v0 + per;
            if (v1 > nv) v1 = nv;
            for (int t = 0; t < T; ++t) {
                float64 xs = (float64)1.0f;
                if (use_wsc) {
                    int5 xc = {0, t, 0, 0, 0};
                    xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
                }
                float64 bval = (float64)(-3.402823466e+38f);
                int64 bidx = 0;
                for (int vi = v0; vi < v1; ++vi) {
                    const int j = vi << 6;
                    int5 lc = {j, t, 0, 0, 0};
                    float64 x = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
                    if (use_wsc) {
                        int5 wc = {j, 0, 0, 0, 0};
                        x = (x * xs) * v_f32_ld_tnsr_b(wc, w_sc, SW_L0CS);
                    }
                    const int64 cur_idx = lanes + j;
                    bidx = v_i32_sel_grt_f32_b(x, bval, cur_idx, bidx);
                    bval = v_f32_max_b(x, bval);
                }
                const float64 rmax = m5_r_max64(bval);
                const int64 cand = v_i32_sel_eq_f32_b(bval, rmax, bidx, 0x7fffffff);
                const int64 rmin = m15_r_min_i32(cand);
                const float64 rv = use_softcap ? (sc_cap * m15_tanh64(rmax * mdc)) : rmax;
                const int5 pc = {0, tid, t, 0, 0};
                v_f32_st_tnsr(pc, part_val, rv);
                v_i32_st_tnsr(pc, part_idx, rmin);
            }
        }
        return;
    }

    if (mode == 1) {
        if (start[0] != 0) return;
        for (int t = 0; t < T; ++t) {
            float bv = -3.402823466e+38f;
            int bi = 0;
            for (int tid = 0; tid < 24; ++tid) {
                int5 pc = {0, tid, t, 0, 0};
                const float v = s_f32_ld_g((__global__ float*)gen_addr(pc, part_val));
                const int idx = s_i32_ld_g((__global__ int*)gen_addr(pc, part_idx));
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            int5 ac = {t, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(ac, out_argmax), bi);
            int5 oc = {0, t, 0, 0, 0};
            s_f32_st_g((__global__ float*)gen_addr(oc, out_val), bv);
        }
        cache_flush();
        return;
    }

    // mode == 3: 1-pass streaming exact Top-4/lane certificate (same math as m5_logits_topk_f32_gaudi2.c)
    const int nv_per = (nv + P - 1) / P;
    const int64 lanes = (int64)read_lane_id_4b_b();
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi / P;
        const int p = wi - t * P;
        const int v_beg = p * nv_per;
        int v_end = v_beg + nv_per;
        if (v_end > nv) v_end = nv;

        float row_xsc = 1.0f;
        if (use_wsc) {
            int5 xc = {0, t, 0, 0, 0};
            row_xsc = s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
        }
        const float64 xs = (float64)row_xsc;

        float64 m1 = -3.402823466e+38f;
        float64 m2 = -3.402823466e+38f;
        float64 m3 = -3.402823466e+38f;
        float64 m4 = -3.402823466e+38f;
        float64 m5 = -3.402823466e+38f;
        int64 i1 = 0, i2 = 0, i3 = 0, i4 = 0;

        for (int vi = v_beg; vi < v_end; ++vi) {
            const int j = vi << 6;
            int5 lc = {j, t, 0, 0, 0};
            float64 x = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
            if (use_wsc) {
                int5 wc = {j, 0, 0, 0, 0};
                x = (x * xs) * v_f32_ld_tnsr_b(wc, w_sc, SW_L0CS);
            }
            const int64 idx = lanes + j;
            const bool64 c4 = v_f32_cmp_grt_b(x, m4);
            const bool64 c3 = v_f32_cmp_grt_b(x, m3);
            const bool64 c2 = v_f32_cmp_grt_b(x, m2);
            const bool64 c1 = v_f32_cmp_grt_b(x, m1);
            const float64 ev = v_f32_mov_vb(m4, 0, x, c4, 0);
            m5 = v_f32_max_b(m5, ev);
            m4 = v_f32_mov_vb(x,  0, m4, c4, 0); i4 = v_i32_mov_vb(idx, 0, i4, c4, 0);
            m4 = v_f32_mov_vb(m3, 0, m4, c3, 0); i4 = v_i32_mov_vb(i3,  0, i4, c3, 0);
            m3 = v_f32_mov_vb(x,  0, m3, c3, 0); i3 = v_i32_mov_vb(idx, 0, i3, c3, 0);
            m3 = v_f32_mov_vb(m2, 0, m3, c2, 0); i3 = v_i32_mov_vb(i2,  0, i3, c2, 0);
            m2 = v_f32_mov_vb(x,  0, m2, c2, 0); i2 = v_i32_mov_vb(idx, 0, i2, c2, 0);
            m2 = v_f32_mov_vb(m1, 0, m2, c1, 0); i2 = v_i32_mov_vb(i1,  0, i2, c1, 0);
            m1 = v_f32_mov_vb(x,  0, m1, c1, 0); i1 = v_i32_mov_vb(idx, 0, i1, c1, 0);
        }
        if (use_softcap) {
            m1 = sc_cap * m15_tanh64(m1 * mdc);
            m2 = sc_cap * m15_tanh64(m2 * mdc);
            m3 = sc_cap * m15_tanh64(m3 * mdc);
            m4 = sc_cap * m15_tanh64(m4 * mdc);
            m5 = sc_cap * m15_tanh64(m5 * mdc);
        }
        int5 oc = {0, p, t, 0, 0};
        v_f32_st_tnsr(oc, part_val, m1); v_i32_st_tnsr(oc, part_idx, i1); oc[0] = 64;
        v_f32_st_tnsr(oc, part_val, m2); v_i32_st_tnsr(oc, part_idx, i2); oc[0] = 128;
        v_f32_st_tnsr(oc, part_val, m3); v_i32_st_tnsr(oc, part_idx, i3); oc[0] = 192;
        v_f32_st_tnsr(oc, part_val, m4); v_i32_st_tnsr(oc, part_idx, i4);

        const float64 max_m5 = m5_r_max64(m5);
        const float64 max_m1 = m5_r_max64(m1);
        float64 meta = max_m5;
        meta = v_f32_sel_eq_i32_b(lanes, 1, max_m1, meta);
        meta = v_f32_sel_eq_i32_b(lanes, 2, xs, meta);
        int5 mc = {0, p, t, 0, 0};
        v_f32_st_tnsr(mc, part_meta, meta);
    }
}
