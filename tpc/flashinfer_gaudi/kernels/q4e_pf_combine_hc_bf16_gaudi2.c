// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill fused MoE combine + w2 global scale g[e] + shared expert + 4-stream HC inject (LUT-free, 0 spills!).
// 2-deep SWP across J=10 expert pairs + native 128-lane BF16 shared/HC epilogue (bit-exact, zero F32 round-trips!).
// Tensors (dim 0 fastest):
//   y_flat   f32  [H=2560, R_flat]
//   slot_row i32  [J=10, T]
//   idx      i32  [J=10, T]
//   rw       f32  [J=10, T]
//   w2_g     f32  [E=512]
//   sh_dn    bf16 [H=2560, T]
//   sh_gate  bf16 [1, T]
//   h        bf16 [10240, T]
//   inj_raw  bf16 [4, T]
//   h_out    bf16 [10240, T]
// Index space: [24]. Params: valid_t (i32).
#include "ink_math_gaudi2.h"

#define PFC_SIG4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
        const float64 xc0_ = v_f32_max_b(-v_f32_abs_b(X0), -87.0f);                               \
        const float64 xc1_ = v_f32_max_b(-v_f32_abs_b(X1), -87.0f);                               \
        const float64 xc2_ = v_f32_max_b(-v_f32_abs_b(X2), -87.0f);                               \
        const float64 xc3_ = v_f32_max_b(-v_f32_abs_b(X3), -87.0f);                               \
        const float64 t0_ = xc0_ * 1.4426950408889634f, t1_ = xc1_ * 1.4426950408889634f;         \
        const float64 t2_ = xc2_ * 1.4426950408889634f, t3_ = xc3_ * 1.4426950408889634f;         \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
        float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f; \
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);   \
        p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);   \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);   \
        p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);   \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);            \
        p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);            \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23), e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 e2_ = p2_ * as_float64((n2_ + 127) << 23), e3_ = p3_ * as_float64((n3_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_, d2_ = 1.0f + e2_, d3_ = 1.0f + e3_;     \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                              \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                              \
        float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                              \
        float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                              \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_);                           \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_);                           \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_);                           \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_);                           \
        (O0) = v_f32_sel_less_f32_b((X0), 0.0f, e0_ * r0_, r0_);                                  \
        (O1) = v_f32_sel_less_f32_b((X1), 0.0f, e1_ * r1_, r1_);                                  \
        (O2) = v_f32_sel_less_f32_b((X2), 0.0f, e2_ * r2_, r2_);                                  \
        (O3) = v_f32_sel_less_f32_b((X3), 0.0f, e3_ * r3_, r3_);                                  \
    } while (0)

#define PFC_F32_2_TO_BF16(Q0, Q1, B0) do { \
        const bfloat128 sp0_ = v_convert_f32_to_bf16_b((Q0), 0, SW_RHNE, (bfloat128)0); \
        const bfloat128 sp1_ = v_convert_f32_to_bf16_b((Q1), 0, SW_RHNE, (bfloat128)0); \
        bfloat128 pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        bfloat128 pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        pk0_ = v_bf16_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, pk0_); \
        pk1_ = v_bf16_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, pk1_); \
        bfloat128 lo0_ = v_bf16_mov_dual_group_pack_b(pk0_, SW_PACK21, (bfloat128)0); \
        const bfloat128 lo1_ = v_bf16_mov_dual_group_pack_b(pk1_, SW_PACK21, (bfloat128)0); \
        lo0_ = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 0, 2, MkWr(1, 1), lo0_); \
        (B0) = v_bf16_mov_dual_group_b(lo1_, 0xffffffff, 1, 3, MkWr(1, 1), lo0_); \
    } while (0)

void main(tensor y_flat, tensor slot_row, tensor idx, tensor rw, tensor w2_g,
          tensor sh_dn, tensor sh_gate, tensor h, tensor inj_raw, tensor h_out, int valid_t)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H  = get_dim_size(y_flat, 0);
    const int H2 = H << 1;
    const int H3 = H + H2;
    const int NV = H >> 7;  // 20
    const int JJ = get_dim_size(idx, 0);
    const int T  = get_dim_size(idx, 1);
    const int vt = (valid_t > 0 && valid_t < T) ? valid_t : T;

    int   rows_s[16];
    float gw_s[16];

    const int per = (vt + 23) / 24;
    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
        for (int t = t0; t < t1; ++t) {
            for (int j = 0; j < JJ; ++j) {
                int5 jc = {j, t, 0, 0, 0};
                const int r = s_i32_ld_g((__global__ int*)gen_addr(jc, slot_row));
                const int e = s_i32_ld_g((__global__ int*)gen_addr(jc, idx));
                const float rwj = s_f32_ld_g((__global__ float*)gen_addr(jc, rw));
                if (e >= 0 && r >= 0) {
                    rows_s[j] = r;
                    int5 gc = {e, 0, 0, 0, 0};
                    gw_s[j] = s_f32_ld_g((__global__ float*)gen_addr(gc, w2_g)) * rwj;
                } else {
                    rows_s[j] = 0;
                    gw_s[j] = 0.0f;
                }
            }
            int5 sgc = {0, t, 0, 0, 0};
            const float sh_g_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(sgc, sh_gate));
            float64_pair_t sp;
            sp.v1 = ink_sigmoid((float64)sh_g_raw); sp.v2 = sp.v1;
            const bfloat128 sg_b = v_convert_f32_to_bf16_all_b(sp);

            int5 ic = {0, t, 0, 0, 0};
            const float64 ir0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 1;
            const float64 ir1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 2;
            const float64 ir2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            ic[0] = 3;
            const float64 ir3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            float64 is0, is1, is2, is3;
            PFC_SIG4_F32(ir0, ir1, ir2, ir3, is0, is1, is2, is3);
            sp.v1 = 2.0f * is0; sp.v2 = sp.v1; const bfloat128 inj_b0 = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is1; sp.v2 = sp.v1; const bfloat128 inj_b1 = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is2; sp.v2 = sp.v1; const bfloat128 inj_b2 = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is3; sp.v2 = sp.v1; const bfloat128 inj_b3 = v_convert_f32_to_bf16_all_b(sp);

            #pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                const int col = v << 7;
                float64 al = 0.0f, ah = 0.0f;

                int5 ya0 = {col, rows_s[0], 0, 0, 0}, ya1 = {col + 64, rows_s[0], 0, 0, 0};
                int5 yb0 = {col, rows_s[1], 0, 0, 0}, yb1 = {col + 64, rows_s[1], 0, 0, 0};
                float64 va0 = v_f32_ld_tnsr_b(ya0, y_flat, SW_L0CS);
                float64 va1 = v_f32_ld_tnsr_b(ya1, y_flat, SW_L0CS);
                float64 vb0 = v_f32_ld_tnsr_b(yb0, y_flat, SW_L0CS);
                float64 vb1 = v_f32_ld_tnsr_b(yb1, y_flat, SW_L0CS);

                const int npairs = JJ >> 1;
                #pragma loop_unroll(1)
                for (int p = 0; p < npairs - 1; ++p) {
                    const int j = p << 1;
                    const int nra = rows_s[j + 2], nrb = rows_s[j + 3];
                    ya0[1] = nra; ya1[1] = nra;
                    yb0[1] = nrb; yb1[1] = nrb;
                    const float64 na0 = v_f32_ld_tnsr_b(ya0, y_flat, SW_L0CS);
                    const float64 na1 = v_f32_ld_tnsr_b(ya1, y_flat, SW_L0CS);
                    const float64 nb0 = v_f32_ld_tnsr_b(yb0, y_flat, SW_L0CS);
                    const float64 nb1 = v_f32_ld_tnsr_b(yb1, y_flat, SW_L0CS);

                    const float64 gwa = (float64)gw_s[j];
                    const float64 gwb = (float64)gw_s[j + 1];
                    al = v_f32_mac_b(va0, gwa, al);
                    ah = v_f32_mac_b(va1, gwa, ah);
                    al = v_f32_mac_b(vb0, gwb, al);
                    ah = v_f32_mac_b(vb1, gwb, ah);
                    va0 = na0; va1 = na1; vb0 = nb0; vb1 = nb1;
                }

                // Prefetch sh_dn + h[0..3] BEFORE final expert pair's MACs to hide HBM latency!
                int5 sc = {col, t, 0, 0, 0};
                int5 hc0 = {col,      t, 0, 0, 0}, hc1 = {H + col,  t, 0, 0, 0};
                int5 hc2 = {H2 + col, t, 0, 0, 0}, hc3 = {H3 + col, t, 0, 0, 0};
                const bfloat128 sh_b = v_bf16_ld_tnsr_b(sc, sh_dn, SW_L0CS);
                const bfloat128 hb0  = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS);
                const bfloat128 hb1  = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
                const bfloat128 hb2  = v_bf16_ld_tnsr_b(hc2, h, SW_L0CS);
                const bfloat128 hb3  = v_bf16_ld_tnsr_b(hc3, h, SW_L0CS);

                {
                    const int j = (npairs - 1) << 1;
                    const float64 gwa = (float64)gw_s[j];
                    const float64 gwb = (float64)gw_s[j + 1];
                    al = v_f32_mac_b(va0, gwa, al);
                    ah = v_f32_mac_b(va1, gwa, ah);
                    al = v_f32_mac_b(vb0, gwb, al);
                    ah = v_f32_mac_b(vb1, gwb, ah);
                }

                // Pure 128-lane BF16 shared expert combine + 4-stream HC injection (exact, 0 spills!)
                bfloat128 r_b;
                PFC_F32_2_TO_BF16(al, ah, r_b);
                const bfloat128 y_b = v_bf16_add_b(r_b, v_bf16_mul_b(sh_b, sg_b));
                const bfloat128 p0 = v_bf16_mul_b(y_b, inj_b0);
                const bfloat128 p1 = v_bf16_mul_b(y_b, inj_b1);
                const bfloat128 p2 = v_bf16_mul_b(y_b, inj_b2);
                const bfloat128 p3 = v_bf16_mul_b(y_b, inj_b3);
                v_bf16_st_tnsr(hc0, h_out, v_bf16_add_b(hb0, p0));
                v_bf16_st_tnsr(hc1, h_out, v_bf16_add_b(hb1, p1));
                v_bf16_st_tnsr(hc2, h_out, v_bf16_add_b(hb2, p2));
                v_bf16_st_tnsr(hc3, h_out, v_bf16_add_b(hb3, p3));
            }
        }
    }
}
