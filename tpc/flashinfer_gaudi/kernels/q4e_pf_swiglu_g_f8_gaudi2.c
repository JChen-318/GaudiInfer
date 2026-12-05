// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill FP8 MoE SwiGLU + NVFP4/FP8 rescaling + fused dynamic per-row FP8 E4M3 quantization!
// Fast 4-op (shuffle + sel_eq) gate/up split + 2-deep SWP chunk prefetch + native BF16 de-interleave (0 spills!).
// Input gu f32 [2F=1280, R_flat] is 256-col interleaved ([2i]=gate_i, [2i+1]=up_i) directly from FP8 MME x q4e_pf_deq_sram_f8.
// Folds (w13_g * 0.03125f * xq_scale[r]), computes exact 4-way F32 SwiGLU, quantizes natural [0..639] to aq f8 + aq_scale f32.
// Tensors (dim 0 fastest):
//   gu       f32 [2F=1280, R_flat]
//   cnt      i32 [E=512]
//   w13_g    f32 [2, E=512]
//   exp_base i32 [E+1=513]
//   xq_scale f32 [1, R_flat]
//   aq       f8  [F=640, R_flat]
//   aq_scale f32 [1, R_flat]
// Index space: [24]. Params: none.
#include "ink_math_gaudi2.h"

#define PF8_F32_2_TO_BF16(Q0, Q1, B0) do { \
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

// Convert Y0=[y0,y32,...,y31,y63], Y1=[y64,y96,...,y95,y127] -> natural BF16 A_OUT=[y0..y127]
#define PF8_SWAPPED_TO_BF16(Y0, Y1, A_OUT) do { \
        bfloat128 raw_; \
        PF8_F32_2_TO_BF16((Y0), (Y1), raw_); \
        const uint64 odd_u_ = (*((uint64*)&raw_)) >> 16; \
        const bfloat128 raw_odd_ = *((bfloat128*)&odd_u_); \
        bfloat128 ev_ = v_bf16_pack_b(raw_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        ev_ = v_bf16_pack_b(raw_, SW_GROUP_1 | SW_STRIDE_2, ev_); \
        bfloat128 od_ = v_bf16_pack_b(raw_odd_, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0); \
        od_ = v_bf16_pack_b(raw_odd_, SW_GROUP_1 | SW_STRIDE_2, od_); \
        const bfloat128 ev_p_ = v_bf16_mov_dual_group_pack_b(ev_, SW_PACK21, (bfloat128)0); \
        const bfloat128 od_p_ = v_bf16_mov_dual_group_pack_b(od_, SW_PACK21, (bfloat128)0); \
        bfloat128 ao_ = v_bf16_mov_dual_group_b(ev_p_, 0xffffffff, 1, 2, MkWr(1, 1), ev_p_); \
        ao_ = v_bf16_mov_dual_group_b(od_p_, 0xffffffff, 0, 1, MkWr(1, 1), ao_); \
        (A_OUT) = v_bf16_mov_dual_group_b(od_p_, 0xffffffff, 1, 3, MkWr(1, 1), ao_); \
    } while (0)

#define PF8_SPLIT_GU(V0, V1, V2, V3, G0, G1, U0, U1) do { \
        const float64 v0s_ = v_f32_shuffle_b((V0), sh_sw, 0, (V0)); \
        const float64 v1s_ = v_f32_shuffle_b((V1), sh_sw, 0, (V1)); \
        const float64 v2s_ = v_f32_shuffle_b((V2), sh_sw, 0, (V2)); \
        const float64 v3s_ = v_f32_shuffle_b((V3), sh_sw, 0, (V3)); \
        (G0) = v_f32_sel_eq_u32_b(l_odd, (unsigned int)0u, (V0), v1s_) * sg_r; \
        (U0) = v_f32_sel_eq_u32_b(l_odd, (unsigned int)0u, v0s_, (V1)) * su_r; \
        (G1) = v_f32_sel_eq_u32_b(l_odd, (unsigned int)0u, (V2), v3s_) * sg_r; \
        (U1) = v_f32_sel_eq_u32_b(l_odd, (unsigned int)0u, v2s_, (V3)) * su_r; \
    } while (0)

#define PF8_SIGMOID_4(X0, X1, X2, X3, O0, O1, O2, O3) do { \
        const float64 xc0_ = v_f32_max_b(-v_f32_abs_b(X0), -87.0f); \
        const float64 xc1_ = v_f32_max_b(-v_f32_abs_b(X1), -87.0f); \
        const float64 xc2_ = v_f32_max_b(-v_f32_abs_b(X2), -87.0f); \
        const float64 xc3_ = v_f32_max_b(-v_f32_abs_b(X3), -87.0f); \
        const float64 t0_ = xc0_ * 1.4426950408889634f, t1_ = xc1_ * 1.4426950408889634f; \
        const float64 t2_ = xc2_ * 1.4426950408889634f, t3_ = xc3_ * 1.4426950408889634f; \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
        float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f; \
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f); \
        p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f); \
        p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f); \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f); \
        p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f); \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23), e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 e2_ = p2_ * as_float64((n2_ + 127) << 23), e3_ = p3_ * as_float64((n3_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_, d2_ = 1.0f + e2_, d3_ = 1.0f + e3_; \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_)); \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_)); \
        float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_)); \
        float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_)); \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_); \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_); \
        (O0) = v_f32_sel_less_f32_b((X0), 0.0f, e0_ * r0_, r0_); \
        (O1) = v_f32_sel_less_f32_b((X1), 0.0f, e1_ * r1_, r1_); \
        (O2) = v_f32_sel_less_f32_b((X2), 0.0f, e2_ * r2_, r2_); \
        (O3) = v_f32_sel_less_f32_b((X3), 0.0f, e3_ * r3_, r3_); \
    } while (0)

#define PF8_SIGMOID_2(X0, X1, O0, O1) do { \
        const float64 xc0_ = v_f32_max_b(-v_f32_abs_b(X0), -87.0f); \
        const float64 xc1_ = v_f32_max_b(-v_f32_abs_b(X1), -87.0f); \
        const float64 t0_ = xc0_ * 1.4426950408889634f, t1_ = xc1_ * 1.4426950408889634f; \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f; \
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f); \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f); \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23), e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_; \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_)); \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_)); \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
        (O0) = v_f32_sel_less_f32_b((X0), 0.0f, e0_ * r0_, r0_); \
        (O1) = v_f32_sel_less_f32_b((X1), 0.0f, e1_ * r1_, r1_); \
    } while (0)

static inline float64 max64_sw(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 bf16_to_f8_lo128(bfloat128 x) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(x, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

static inline minifloat256 bf16_pair_to_f8_256(bfloat128 a, bfloat128 b) {
    minifloat256 p0 = bf16_to_f8_lo128(a);
    const minifloat256 p1 = bf16_to_f8_lo128(b);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

#define LOAD4_GU(BASE, V0, V1, V2, V3) do { \
        int5 c0_ = {(BASE),       r, 0, 0, 0}, c1_ = {(BASE) + 64,  r, 0, 0, 0}; \
        int5 c2_ = {(BASE) + 128, r, 0, 0, 0}, c3_ = {(BASE) + 192, r, 0, 0, 0}; \
        (V0) = v_f32_ld_tnsr_b(c0_, gu, SW_L0CS); \
        (V1) = v_f32_ld_tnsr_b(c1_, gu, SW_L0CS); \
        (V2) = v_f32_ld_tnsr_b(c2_, gu, SW_L0CS); \
        (V3) = v_f32_ld_tnsr_b(c3_, gu, SW_L0CS); \
    } while (0)

void main(tensor gu, tensor cnt, tensor w13_g, tensor exp_base, tensor xq_scale, tensor aq, tensor aq_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int E = get_dim_size(w13_g, 1);  // 512
    int5 rtc = {E, 0, 0, 0, 0};
    const int R_tot = s_i32_ld_g((__global__ int*)gen_addr(rtc, exp_base));
    if (R_tot <= 0) return;
    const int per = (((R_tot + 23) / 24) + 63) & ~63;  // 64-row stride -> 256B-aligned TPC boundaries on BOTH aq_scale [1, R] & aq [640, R]!
    const minifloat256 z256 = (minifloat256)0;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7;
    const uint64 l_odd = lanes & 1;
    const uint64 g1_bit = (lanes & 8) << 2;  // bit 5 (0x20) selects group 1 in v_f32_shuffle_b!
    const uint64 c4u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uint64 swu = ((l8 ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const uchar256 sh_sw = *((uchar256*)&swu);

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int r0 = tid * per;
        int r1 = r0 + per;
        if (r1 > R_tot) r1 = R_tot;
        if (r0 >= r1) continue;

        int lo = 0, hi = E;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            int5 mc = {mid, 0, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(mc, exp_base)) <= r0) lo = mid;
            else hi = mid;
        }
        int e = lo;
        int5 ec = {e, 0, 0, 0, 0};
        int e_base = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
        int e_valid_end = e_base + s_i32_ld_g((__global__ int*)gen_addr(ec, cnt));
        ec[0] = e + 1;
        int e_next = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
        int5 gc = {0, e, 0, 0, 0};
        float sg_e = s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g)) * 0.03125f;
        gc[0] = 1;
        float su_e = s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g)) * 0.03125f;

        #pragma loop_unroll(1)
        for (int r = r0; r < r1; ++r) {
            if (r >= e_next) {
                while (e + 1 < E) {
                    ++e;
                    ec[0] = e + 1;
                    e_next = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
                    if (r < e_next) break;
                }
                ec[0] = e;
                e_base = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base));
                e_valid_end = e_base + s_i32_ld_g((__global__ int*)gen_addr(ec, cnt));
                gc[0] = 0; gc[1] = e;
                sg_e = s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g)) * 0.03125f;
                gc[0] = 1;
                su_e = s_f32_ld_g((__global__ float*)gen_addr(gc, w13_g)) * 0.03125f;
            }
            int5 rc = {0, r, 0, 0, 0};
            if (r >= e_valid_end) {
                int5 oc0 = {0, r, 0, 0, 0}, oc1 = {256, r, 0, 0, 0}, oc2 = {512, r, 0, 0, 0};
                v_f8_st_tnsr(oc0, aq, z256);
                v_f8_st_tnsr(oc1, aq, z256);
                v_f8_st_tnsr_partial(oc2, aq, z256, 127, 0);
                v_f32_st_tnsr(rc, aq_scale, (float64)0.0f);
                continue;
            }

            const float xsc = s_f32_ld_g((__global__ float*)gen_addr(rc, xq_scale));
            const float64 sg_r = (float64)(sg_e * xsc);
            const float64 su_r = (float64)(su_e * xsc);

            // Prefetch chunks 0 & 1 (cols 0..511)
            float64 v0, v1, v2, v3, w0, w1, w2, w3;
            LOAD4_GU(0,   v0, v1, v2, v3);
            LOAD4_GU(256, w0, w1, w2, w3);

            bfloat128 a0, a1, a2, a3, a4;
            {
                float64 ga0, ga1, ua0, ua1, gb0, gb1, ub0, ub1, sa0, sa1, sb0, sb1;
                PF8_SPLIT_GU(v0, v1, v2, v3, ga0, ga1, ua0, ua1);
                PF8_SPLIT_GU(w0, w1, w2, w3, gb0, gb1, ub0, ub1);
                // Prefetch chunks 2 & 3 (cols 512..1023) BEFORE 4-way sigmoid + BF16 pack!
                LOAD4_GU(512, v0, v1, v2, v3);
                LOAD4_GU(768, w0, w1, w2, w3);
                PF8_SIGMOID_4(ga0, ga1, gb0, gb1, sa0, sa1, sb0, sb1);
                PF8_SWAPPED_TO_BF16((ga0 * sa0) * ua0, (ga1 * sa1) * ua1, a0);
                PF8_SWAPPED_TO_BF16((gb0 * sb0) * ub0, (gb1 * sb1) * ub1, a1);
            }
            {
                float64 gc0, gc1, uc0, uc1, gd0, gd1, ud0, ud1, sc0, sc1, sd0, sd1;
                PF8_SPLIT_GU(v0, v1, v2, v3, gc0, gc1, uc0, uc1);
                PF8_SPLIT_GU(w0, w1, w2, w3, gd0, gd1, ud0, ud1);
                // Prefetch chunk 4 (cols 1024..1279) BEFORE 4-way sigmoid + BF16 pack!
                LOAD4_GU(1024, v0, v1, v2, v3);
                PF8_SIGMOID_4(gc0, gc1, gd0, gd1, sc0, sc1, sd0, sd1);
                PF8_SWAPPED_TO_BF16((gc0 * sc0) * uc0, (gc1 * sc1) * uc1, a2);
                PF8_SWAPPED_TO_BF16((gd0 * sd0) * ud0, (gd1 * sd1) * ud1, a3);
            }
            {
                float64 ge0, ge1, ue0, ue1, se0, se1;
                PF8_SPLIT_GU(v0, v1, v2, v3, ge0, ge1, ue0, ue1);
                PF8_SIGMOID_2(ge0, ge1, se0, se1);
                PF8_SWAPPED_TO_BF16((ge0 * se0) * ue0, (ge1 * se1) * ue1, a4);
            }

            // Dynamic per-row FP8 E4M3 quantization across all 640 elements in VRF!
            bfloat128 mx = v_bf16_max_b(v_bf16_abs_b(a0), v_bf16_abs_b(a1));
            mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_abs_b(a2), v_bf16_abs_b(a3)));
            mx = v_bf16_max_b(mx, v_bf16_abs_b(a4));
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
            const float64 mx64 = max64_sw(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 asc_v = (mx64 + 1e-8f) * (1.0f / 240.0f);
            float64 ainv_v = as_float64((int64)0x7ef311c3 - as_int64(asc_v));
            ainv_v = ainv_v * (2.0f - asc_v * ainv_v);
            ainv_v = ainv_v * (2.0f - asc_v * ainv_v);
            ainv_v = ainv_v * (2.0f - asc_v * ainv_v);
            const float64_pair_t ainvp = {ainv_v, ainv_v};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(ainvp);

            v_f32_st_tnsr(rc, aq_scale, asc_v);
            int5 oc0 = {0, r, 0, 0, 0}, oc1 = {256, r, 0, 0, 0}, oc2 = {512, r, 0, 0, 0};
            v_f8_st_tnsr(oc0, aq, bf16_pair_to_f8_256(a0 * inv_b, a1 * inv_b));
            v_f8_st_tnsr(oc1, aq, bf16_pair_to_f8_256(a2 * inv_b, a3 * inv_b));
            v_f8_st_tnsr_partial(oc2, aq, bf16_to_f8_lo128(a4 * inv_b), 127, 0);
        }
    }
}
