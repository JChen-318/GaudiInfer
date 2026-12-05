// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill FP8 fused MoE combine + (w2_g * 0.03125 * aq_scale) + native BF16 de-interleave + shared + HC inject!
// Pipelined aq_scale scalar loads + prefetched sh_dn/h[0..3] + native 16-bit BF16 de-interleave (0 spills!).
// Tensors (dim 0 fastest):
//   y_flat   f32  [H=2560, R_flat]
//   slot_row i32  [J=10, T]
//   idx      i32  [J=10, T]
//   rw       f32  [J=10, T]
//   w2_g     f32  [E=512]
//   aq_scale f32  [1, R_flat]
//   sh_dn    bf16 [H=2560, T]
//   sh_gate  bf16 [1, T]
//   h        bf16 [10240, T]
//   inj_raw  bf16 [4, T]
//   h_out    bf16 [10240, T]
// Index space: [24]. Params: valid_t (i32).
#include "ink_math_gaudi2.h"

#define PFC8_SIG4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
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

#define PFC8_F32_2_TO_BF16(Q0, Q1, B0) do { \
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

static inline bfloat128 bf16_pack_even_pair(bfloat128 r0, bfloat128 r1) {
    bfloat128 p0 = v_bf16_pack_b(r0, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    bfloat128 p1 = v_bf16_pack_b(r1, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    p0 = v_bf16_pack_b(r0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_bf16_pack_b(r1, SW_GROUP_1 | SW_STRIDE_2, p1);
    bfloat128 lo0 = v_bf16_mov_dual_group_pack_b(p0, SW_PACK21, (bfloat128)0);
    const bfloat128 lo1 = v_bf16_mov_dual_group_pack_b(p1, SW_PACK21, (bfloat128)0);
    lo0 = v_bf16_mov_dual_group_b(lo1, 0xffffffff, 0, 2, MkWr(1, 1), lo0);
    return v_bf16_mov_dual_group_b(lo1, 0xffffffff, 1, 3, MkWr(1, 1), lo0);
}

void main(tensor y_flat, tensor slot_row, tensor idx, tensor rw, tensor w2_g, tensor aq_scale,
          tensor sh_dn, tensor sh_gate, tensor h, tensor inj_raw, tensor h_out, int valid_t)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H  = get_dim_size(y_flat, 0);
    const int H2 = H << 1;
    const int H3 = H + H2;
    const int NB = H >> 8;  // 10 chunks of 256 cols
    const int JJ = get_dim_size(idx, 0);
    const int T  = get_dim_size(idx, 1);
    const int vt = (valid_t > 0 && valid_t < T) ? valid_t : T;

    int   rows_s[16];
    int   exps_s[16];
    float rw_s[16];
    float asc_s[16];
    float w2g_s[16];
    float gw_s[16];

    const int per = (vt + 23) / 24;
    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
        for (int t = t0; t < t1; ++t) {
            // Pass 1: contiguous slot_row / idx / rw loads (L1D hits!)
            for (int j = 0; j < JJ; ++j) {
                int5 jc = {j, t, 0, 0, 0};
                const int r = s_i32_ld_g((__global__ int*)gen_addr(jc, slot_row));
                const int e = s_i32_ld_g((__global__ int*)gen_addr(jc, idx));
                const float w = s_f32_ld_g((__global__ float*)gen_addr(jc, rw));
                const int ok = (e >= 0 && r >= 0);
                rows_s[j] = ok ? r : 0;
                exps_s[j] = ok ? e : 0;
                rw_s[j]   = ok ? w : 0.0f;
            }
            // Pass 2: issue all scattered aq_scale[r] + w2_g[e] loads back-to-back so SPU overlaps HBM misses!
            for (int j = 0; j < JJ; ++j) {
                int5 rc = {0, rows_s[j], 0, 0, 0};
                int5 gc = {exps_s[j], 0, 0, 0, 0};
                asc_s[j] = s_f32_ld_g((__global__ float*)gen_addr(rc, aq_scale));
                w2g_s[j] = s_f32_ld_g((__global__ float*)gen_addr(gc, w2_g));
            }
            for (int j = 0; j < JJ; ++j) {
                gw_s[j] = (w2g_s[j] * 0.03125f) * (rw_s[j] * asc_s[j]);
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
            PFC8_SIG4_F32(ir0, ir1, ir2, ir3, is0, is1, is2, is3);
            sp.v1 = 2.0f * is0; sp.v2 = sp.v1; const bfloat128 inj_b0 = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is1; sp.v2 = sp.v1; const bfloat128 inj_b1 = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is2; sp.v2 = sp.v1; const bfloat128 inj_b2 = v_convert_f32_to_bf16_all_b(sp);
            sp.v1 = 2.0f * is3; sp.v2 = sp.v1; const bfloat128 inj_b3 = v_convert_f32_to_bf16_all_b(sp);

            #pragma loop_unroll(1)
            for (int b = 0; b < NB; ++b) {
                const int col = b << 8;  // 0, 256, 512, ..., 2304
                float64 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                int5 c0 = {col,       rows_s[0], 0, 0, 0};
                int5 c1c = {col + 64,  rows_s[0], 0, 0, 0};
                int5 c2 = {col + 128, rows_s[0], 0, 0, 0};
                int5 c3 = {col + 192, rows_s[0], 0, 0, 0};
                float64 v0 = v_f32_ld_tnsr_b(c0,  y_flat, SW_L0CS);
                float64 v1 = v_f32_ld_tnsr_b(c1c, y_flat, SW_L0CS);
                float64 v2 = v_f32_ld_tnsr_b(c2,  y_flat, SW_L0CS);
                float64 v3 = v_f32_ld_tnsr_b(c3,  y_flat, SW_L0CS);

                #pragma loop_unroll(1)
                for (int j = 0; j < JJ - 1; ++j) {
                    const int nr = rows_s[j + 1];
                    c0[1] = nr; c1c[1] = nr; c2[1] = nr; c3[1] = nr;
                    const float64 n0 = v_f32_ld_tnsr_b(c0,  y_flat, SW_L0CS);
                    const float64 n1 = v_f32_ld_tnsr_b(c1c, y_flat, SW_L0CS);
                    const float64 n2 = v_f32_ld_tnsr_b(c2,  y_flat, SW_L0CS);
                    const float64 n3 = v_f32_ld_tnsr_b(c3,  y_flat, SW_L0CS);
                    const float64 gw = (float64)gw_s[j];
                    a0 = v_f32_mac_b(v0, gw, a0);
                    a1 = v_f32_mac_b(v1, gw, a1);
                    a2 = v_f32_mac_b(v2, gw, a2);
                    a3 = v_f32_mac_b(v3, gw, a3);
                    v0 = n0; v1 = n1; v2 = n2; v3 = n3;
                }

                // Prefetch lo-half sh_dn + h[0..3] BEFORE final MACs + BF16 de-interleave!
                int5 scl = {col, t, 0, 0, 0};
                int5 hcl0 = {col,      t, 0, 0, 0}, hcl1 = {H + col,  t, 0, 0, 0};
                int5 hcl2 = {H2 + col, t, 0, 0, 0}, hcl3 = {H3 + col, t, 0, 0, 0};
                const bfloat128 sh_lo = v_bf16_ld_tnsr_b(scl,  sh_dn, SW_L0CS);
                const bfloat128 hl0   = v_bf16_ld_tnsr_b(hcl0, h, SW_L0CS);
                const bfloat128 hl1   = v_bf16_ld_tnsr_b(hcl1, h, SW_L0CS);
                const bfloat128 hl2   = v_bf16_ld_tnsr_b(hcl2, h, SW_L0CS);
                const bfloat128 hl3   = v_bf16_ld_tnsr_b(hcl3, h, SW_L0CS);

                {
                    const float64 gw = (float64)gw_s[JJ - 1];
                    a0 = v_f32_mac_b(v0, gw, a0);
                    a1 = v_f32_mac_b(v1, gw, a1);
                    a2 = v_f32_mac_b(v2, gw, a2);
                    a3 = v_f32_mac_b(v3, gw, a3);
                }

                // Native 16-bit BF16 de-interleave [2i]=col_i, [2i+1]=col_{128+i} -> r_lo, r_hi!
                bfloat128 raw0, raw1;
                PFC8_F32_2_TO_BF16(a0, a1, raw0);
                PFC8_F32_2_TO_BF16(a2, a3, raw1);
                const bfloat128 r_lo = bf16_pack_even_pair(raw0, raw1);

                // Prefetch hi-half sh_dn + h[0..3] BEFORE hi de-interleave + lo stores!
                const int colh = col + 128;
                int5 sch = {colh, t, 0, 0, 0};
                int5 hch0 = {colh,      t, 0, 0, 0}, hch1 = {H + colh,  t, 0, 0, 0};
                int5 hch2 = {H2 + colh, t, 0, 0, 0}, hch3 = {H3 + colh, t, 0, 0, 0};
                const bfloat128 sh_hi = v_bf16_ld_tnsr_b(sch,  sh_dn, SW_L0CS);
                const bfloat128 hh0   = v_bf16_ld_tnsr_b(hch0, h, SW_L0CS);
                const bfloat128 hh1   = v_bf16_ld_tnsr_b(hch1, h, SW_L0CS);
                const bfloat128 hh2   = v_bf16_ld_tnsr_b(hch2, h, SW_L0CS);
                const bfloat128 hh3   = v_bf16_ld_tnsr_b(hch3, h, SW_L0CS);

                const uint64 odd0_u = (*((uint64*)&raw0)) >> 16;
                const uint64 odd1_u = (*((uint64*)&raw1)) >> 16;
                const bfloat128 r_hi = bf16_pack_even_pair(*((bfloat128*)&odd0_u), *((bfloat128*)&odd1_u));

                const bfloat128 yl = v_bf16_add_b(r_lo, v_bf16_mul_b(sh_lo, sg_b));
                v_bf16_st_tnsr(hcl0, h_out, v_bf16_add_b(hl0, v_bf16_mul_b(yl, inj_b0)));
                v_bf16_st_tnsr(hcl1, h_out, v_bf16_add_b(hl1, v_bf16_mul_b(yl, inj_b1)));
                v_bf16_st_tnsr(hcl2, h_out, v_bf16_add_b(hl2, v_bf16_mul_b(yl, inj_b2)));
                v_bf16_st_tnsr(hcl3, h_out, v_bf16_add_b(hl3, v_bf16_mul_b(yl, inj_b3)));

                const bfloat128 yh = v_bf16_add_b(r_hi, v_bf16_mul_b(sh_hi, sg_b));
                v_bf16_st_tnsr(hch0, h_out, v_bf16_add_b(hh0, v_bf16_mul_b(yh, inj_b0)));
                v_bf16_st_tnsr(hch1, h_out, v_bf16_add_b(hh1, v_bf16_mul_b(yh, inj_b1)));
                v_bf16_st_tnsr(hch2, h_out, v_bf16_add_b(hh2, v_bf16_mul_b(yh, inj_b2)));
                v_bf16_st_tnsr(hch3, h_out, v_bf16_add_b(hh3, v_bf16_mul_b(yh, inj_b3)));
            }
        }
    }
}
