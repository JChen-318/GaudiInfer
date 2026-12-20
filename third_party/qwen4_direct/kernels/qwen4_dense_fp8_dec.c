// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   Qwen4-35B-A3B Native-FP8 Zero-Overhead Fused Decode Dense Suite (small_vlm = 0, .text < 32 KiB)
//   Compile with `-DQ4_DFP8_KERNEL={1,2,3,4}`:
//     1: qwen4_fp8_hc_dec.o       — Fused HC Res-Inject (in-reg FP8 rescale y) + RMSNorm + Collapse-Quant (xin+xin_f8+xin_sc) + AlphaDot
//     2: qwen4_fp8_gdn_conv_dec.o — Fused GDN k=4 Conv1d + SiLU + ab2gb with in-register FP8 qkv_raw rescale
//     3: qwen4_fp8_gdn_dec.o      — Fused GDN WY-Decode with in-register FP8 z rescale
//     4: qwen4_fp8_attn_qkv_dec.o — Fused Paged Attn QKV/Idx-QK Prep with in-register FP8 q_gate/kv_raw/idx_qk rescale
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_DFP8_KERNEL
#define Q4_DFP8_KERNEL 1
#endif

// Exact bit-for-bit match with qwen4_fp8_col_rescale (pre-interleaved per-128 weight scales!)
static inline __attribute__((unused)) bfloat128 dfp8_rescale_bf128(
    bfloat128 raw, float64 w0, float64 w1, float64 xsc) {
    const float128 yv = v_convert_bf16_to_f32_all_b(raw);
    return v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(yv, w0 * xsc, w1 * xsc));
}

// =====================================================================================================
// KERNEL 1: qwen4_fp8_hc_dec.o — Fused HC Sub0 (ResInject+FP8-Rescale+Norm), Sub1 (Collapse+RowQuant), Sub2 (AlphaDot)
//   8 Tensors:
//     0 in0:  Sub0=X_in[8192,R]  | Sub1=X_hat[8192,R]    | Sub2=X_hat[8192,R]
//     1 in1:  Sub0=y[2048,R]     | Sub1=hc_up[8192,R]    | Sub2=W_inj[8192,4]
//     2 in2:  Sub0=alpha[4,R]    | Sub1=dummy            | Sub2=dummy
//     3 in3:  Sub0=w_eff[8192]   | Sub1=dummy            | Sub2=dummy
//     4 aux0: Sub0=act_sc[R]     | Sub1=out_f8[2048,R]   | Sub2=dummy
//     5 aux1: Sub0=out_ws[2048]  | Sub1=out_sc[R]        | Sub2=dummy
//     6 out0: Sub0=X_new[8192,R] | Sub1=out_bf16[2048,R] | Sub2=alpha[4,R]
//     7 out1: Sub0=X_hat[8192,R] | Sub1=dummy            | Sub2=dummy
//   SRFs (2): float eps, int flags:
//     bits 0..1: sub (0, 1, 2)
//     Sub 0: bit2=skip_inject, bit3=skip_x_store, bit4=fp8_rescale_y
//     Sub 1: grid = R_pad (1 TPC per row -> emits out_bf16 + out_f8 + out_sc in 1 pass!)
//     Sub 2: bit2=mode_4tpc, bits8..15=R_srf
// =====================================================================================================
#if (Q4_DFP8_KERNEL == 1)

__local__ float64   df1_w_vlm[128];  // 32 KiB: deinterleaved w_eff[4][32]
__local__ float64   df1_ws_vlm[32];  //  8 KiB: pre-interleaved out_proj_fp8_s[2048]
__local__ bfloat128 df1_bf_buf[16];  //  4 KiB: 16 bfloat128 buffer (total 44 KiB <= 80 KiB Large-VLM!)

#define DF1_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, 0);                                   \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, 0);                                   \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, 0);                                   \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, 0);                                   \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, 0); (V1) += v_f32_shuffle_b((V1), (M4), 0, 0);           \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, 0); (V3) += v_f32_shuffle_b((V3), (M4), 0, 0);           \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, 0); (V1) += v_f32_shuffle_b((V1), (M2), 0, 0);           \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, 0); (V3) += v_f32_shuffle_b((V3), (M2), 0, 0);           \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, 0); (V1) += v_f32_shuffle_b((V1), (M1), 0, 0);           \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, 0); (V3) += v_f32_shuffle_b((V3), (M1), 0, 0);           \
} while (0)

static inline float64 df1_max64(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c4, 0, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c2, 0, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c1, 0, 0));
    return v;
}

static inline minifloat256 df1_pack_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline float128 df1_sigmoid_x2_exact(float64 a, float64 b) {
    const float64 k_nle = -1.4426950408889634f;
    const float64 k_c4  = 0.0096181291f;
    const float128 xc = {
        v_f32_min_b(v_f32_max_b(a, -87.0f), 87.0f),
        v_f32_min_b(v_f32_max_b(b, -87.0f), 87.0f)
    };
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, k_c4, 0.0555041087f, k_c4, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {
        as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
        as_float64((int64)0x7ef311c3 - as_int64(d.v2))
    };
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

#define DF1_SIGMOID_X2_QUAD_BF16(B0, B1, B2, B3, KNLE, KC3, KONE, O0, O1, O2, O3) do {             \
    const bfloat128 c0_ = v_bf16_min_b(v_bf16_max_b((B0), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c1_ = v_bf16_min_b(v_bf16_max_b((B1), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c2_ = v_bf16_min_b(v_bf16_max_b((B2), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c3_ = v_bf16_min_b(v_bf16_max_b((B3), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const float128 x0_ = v_convert_bf16_to_f32_all_b(c0_);                                          \
    const float128 x1_ = v_convert_bf16_to_f32_all_b(c1_);                                          \
    const float128 x2_ = v_convert_bf16_to_f32_all_b(c2_);                                          \
    const float128 x3_ = v_convert_bf16_to_f32_all_b(c3_);                                          \
    const float128 m0_ = v_f32_madd_x2_vvsv_b(x0_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m1_ = v_f32_madd_x2_vvsv_b(x1_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m2_ = v_f32_madd_x2_vvsv_b(x2_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m3_ = v_f32_madd_x2_vvsv_b(x3_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 k0_ = v_f32_madd_x2_vvsv_b(m0_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k1_ = v_f32_madd_x2_vvsv_b(m1_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k2_ = v_f32_madd_x2_vvsv_b(m2_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k3_ = v_f32_madd_x2_vvsv_b(m3_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 f0_ = v_f32_madd_x2_b(x0_, (KNLE), k0_, (KNLE), 0);                              \
    const float128 f1_ = v_f32_madd_x2_b(x1_, (KNLE), k1_, (KNLE), 0);                              \
    const float128 f2_ = v_f32_madd_x2_b(x2_, (KNLE), k2_, (KNLE), 0);                              \
    const float128 f3_ = v_f32_madd_x2_b(x3_, (KNLE), k3_, (KNLE), 0);                              \
    float128 p0_ = v_f32_madd_x2_vvsv_b(f0_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p1_ = v_f32_madd_x2_vvsv_b(f1_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p2_ = v_f32_madd_x2_vvsv_b(f2_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p3_ = v_f32_madd_x2_vvsv_b(f3_, (KC3), 0.2402265070f, (KC3), 0);                       \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.6931471806f, f0_.v2, 0);                              \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.6931471806f, f1_.v2, 0);                              \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 0.6931471806f, f2_.v2, 0);                              \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 0.6931471806f, f3_.v2, 0);                              \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 1.0f, f0_.v2, 0);                                       \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 1.0f, f1_.v2, 0);                                       \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 1.0f, f2_.v2, 0);                                       \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 1.0f, f3_.v2, 0);                                       \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, as_float64(as_int64(m0_.v1) << 23), 1.0f, as_float64(as_int64(m0_.v2) << 23), 0); \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, as_float64(as_int64(m1_.v1) << 23), 1.0f, as_float64(as_int64(m1_.v2) << 23), 0); \
    const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, as_float64(as_int64(m2_.v1) << 23), 1.0f, as_float64(as_int64(m2_.v2) << 23), 0); \
    const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, as_float64(as_int64(m3_.v1) << 23), 1.0f, as_float64(as_int64(m3_.v2) << 23), 0); \
    float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))}; \
    float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))}; \
    float128 e2_ = {as_float64((int64)0x7ef311c3 - as_int64(d2_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d2_.v2))}; \
    float128 e3_ = {as_float64((int64)0x7ef311c3 - as_int64(d3_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d3_.v2))}; \
    float128 r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                         \
    float128 r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                         \
    float128 r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                         \
    float128 r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                         \
    e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2); e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);           \
    e2_ = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2); e3_ = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);           \
    r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                  \
    r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                  \
    r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                                  \
    r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                                  \
    (O0) = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2); (O1) = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);         \
    (O2) = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2); (O3) = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);         \
} while (0)

static inline void df1_load_w_stream(int c, tensor w_f32, uchar256 shuf_eo, int64 pick_hi) {
    const int w_col = c << 11;
    const int dst   = c << 5;
#pragma loop_unroll(1)
    for (int t = 0; t < 16; ++t) {
        const int off = t << 7;
        const float64 w0 = v_f32_ld_tnsr_b((int5){w_col + off,      0, 0, 0, 0}, w_f32, SW_L0CS);
        const float64 w1 = v_f32_ld_tnsr_b((int5){w_col + off + 64, 0, 0, 0, 0}, w_f32, SW_L0CS);
        const float64_pair_t wp = dm_deinterleave_f32_128(w0, w1, shuf_eo, pick_hi);
        df1_w_vlm[dst + (t << 1) + 0] = wp.v1;
        df1_w_vlm[dst + (t << 1) + 1] = wp.v2;
    }
}

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor aux0, tensor aux1, tensor out0, tensor out1,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int sub = flags & 3;
    const uint64 lid = read_lane_id_4b_b();
    const int64 lanes = as_int64(lid);

    // Sub 0: Fused hc_res_inject (with optional FP8 rescale of y!) + RMSNorm_2048 -> X_new + X_hat
    if (sub == 0) {
        const int skip_inject  = (flags >> 2) & 1;
        const int skip_x_store = (flags >> 3) & 1;
        const int fp8_res_y    = (flags >> 4) & 1;
        const int b4_xhat      = (flags >> 5) & 1;
        const int r_srf        = (flags >> 8) & 0xff;
        const float inv_2048   = 1.0f / 2048.0f;
        const float128 z128    = {0.0f, 0.0f};
        const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi    = (int64)((lid >> 2) & 1u);
        int loaded_mask = 0;

        if (!skip_inject && fp8_res_y) {
#pragma loop_unroll(1)
            for (int i = 0; i < 32; ++i) {
                df1_ws_vlm[i] = v_f32_ld_tnsr_b((int5){i << 6, 0, 0, 0, 0}, aux1, SW_L0CS);
            }
        }

#pragma loop_unroll(1)
        for (int item = start[1]; item < end[1]; ++item) {
            const int c = (r_srf > 0) ? (item / r_srf) : (item & 3);
            const int r = (r_srf > 0) ? (item - c * r_srf) : (item >> 2);
            const int col_base = c << 11;
            const float a_s = skip_inject ? 0.0f : s_f32_ld_g((__global__ float*)gen_addr((int5){c, r, 0, 0, 0}, in2));
            const float64 ysc = (!skip_inject && fp8_res_y)
                ? (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, aux0))
                : (float64)1.0f;

            if (!(loaded_mask & (1 << c))) {
                df1_load_w_stream(c, in3, shuf_eo, pick_hi);
                loaded_mask |= (1 << c);
            }
            const int wb = c << 5;
            float128 sq0 = z128, sq1 = z128;
#pragma loop_unroll(1)
            for (int t = 0; t < 16; t += 2) {
                const int d0 = t << 7, d1 = (t + 1) << 7;
                bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){col_base + d0, r, 0, 0, 0}, in0, SW_L0CS);
                bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){col_base + d1, r, 0, 0, 0}, in0, SW_L0CS);
                float128 xf0 = v_convert_bf16_to_f32_all_b(xb0);
                float128 xf1 = v_convert_bf16_to_f32_all_b(xb1);
                if (!skip_inject) {
                    bfloat128 yb0 = v_bf16_ld_tnsr_b((int5){d0, r, 0, 0, 0}, in1);
                    bfloat128 yb1 = v_bf16_ld_tnsr_b((int5){d1, r, 0, 0, 0}, in1);
                    if (fp8_res_y) {
                        yb0 = dfp8_rescale_bf128(yb0, df1_ws_vlm[(t << 1) + 0], df1_ws_vlm[(t << 1) + 1], ysc);
                        yb1 = dfp8_rescale_bf128(yb1, df1_ws_vlm[(t << 1) + 2], df1_ws_vlm[(t << 1) + 3], ysc);
                    }
                    const float128 yf0 = v_convert_bf16_to_f32_all_b(yb0);
                    const float128 yf1 = v_convert_bf16_to_f32_all_b(yb1);
                    const float128 ay0 = v_f32_mul_x2_svv_b(a_s, yf0.v1, yf0.v2);
                    const float128 ay1 = v_f32_mul_x2_svv_b(a_s, yf1.v1, yf1.v2);
                    xf0 = v_f32_add_x2_b(xf0, ay0.v1, ay0.v2);
                    xf1 = v_f32_add_x2_b(xf1, ay1.v1, ay1.v2);
                    xb0 = v_convert_f32_to_bf16_all_b(xf0);
                    xb1 = v_convert_f32_to_bf16_all_b(xf1);
                    if (!skip_x_store) {
                        v_bf16_st_tnsr((int5){col_base + d0, r, 0, 0, 0}, out0, xb0);
                        v_bf16_st_tnsr((int5){col_base + d1, r, 0, 0, 0}, out0, xb1);
                    }
                    xf0 = v_convert_bf16_to_f32_all_b(xb0);
                    xf1 = v_convert_bf16_to_f32_all_b(xb1);
                }
                df1_bf_buf[t + 0] = xb0;
                df1_bf_buf[t + 1] = xb1;
                sq0 = v_f32_mac_x2_b(xf0, xf0.v1, xf0.v2, sq0, 0);
                sq1 = v_f32_mac_x2_b(xf1, xf1.v1, xf1.v2, sq1, 0);
            }
            const float64 rrms = dm_rsqrt(dm_row_sum((sq0.v1 + sq0.v2) + (sq1.v1 + sq1.v2)) * inv_2048 + eps);
            const int out_db = b4_xhat ? 0 : col_base;
            const int out_c  = b4_xhat ? c : 0;
#pragma loop_unroll(1)
            for (int t = 0; t < 16; t += 2) {
                const int d0 = t << 7, d1 = (t + 1) << 7;
                const float128 xf0 = v_convert_bf16_to_f32_all_b(df1_bf_buf[t + 0]);
                const float128 xf1 = v_convert_bf16_to_f32_all_b(df1_bf_buf[t + 1]);
                const float128 w0  = {df1_w_vlm[wb + (t << 1) + 0], df1_w_vlm[wb + (t << 1) + 1]};
                const float128 w1  = {df1_w_vlm[wb + (t << 1) + 2], df1_w_vlm[wb + (t << 1) + 3]};
                v_bf16_st_tnsr((int5){out_db + d0, r, out_c, 0, 0}, out1,
                               v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(v_f32_mul_x2_b(xf0, rrms, rrms), w0.v1, w0.v2)));
                v_bf16_st_tnsr((int5){out_db + d1, r, out_c, 0, 0}, out1,
                               v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(v_f32_mul_x2_b(xf1, rrms, rrms), w1.v1, w1.v2)));
            }
        }
        return;
    }

    // Sub 1: Fused hc_collapse + per-row FP8 quant (grid = R_pad -> writes out_bf16 + out_f8 + out_sc!)
    if (sub == 1) {
        const int b4_xhat   = (flags >> 5) & 1;
        const int b4_up     = (flags >> 6) & 1;
        const float64 k_nle = -1.4426950408889634f;
        const float64 k_c3  = 0.0555041087f;
        const float64 k_one = 1.0f;
        const uint64 l8     = lid & 7u;
        const uint64 c4u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 c4   = *((const uchar256*)&c4u);
        const uchar256 c2   = *((const uchar256*)&c2u);
        const uchar256 c1   = *((const uchar256*)&c1u);

        const int u_d1 = b4_up   ? 0 : 2048, u_d2 = u_d1 << 1, u_d3 = u_d1 + u_d2;
        const int u_c1 = b4_up   ? 1 : 0,    u_c2 = u_c1 << 1, u_c3 = u_c1 + u_c2;
        const int x_d1 = b4_xhat ? 0 : 2048, x_d2 = x_d1 << 1, x_d3 = x_d1 + x_d2;
        const int x_c1 = b4_xhat ? 1 : 0,    x_c2 = x_c1 << 1, x_c3 = x_c1 + x_c2;
#pragma loop_unroll(1)
        for (int r = start[1]; r < end[1]; ++r) {
            bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
#pragma loop_unroll(1)
            for (int t = 0; t < 16; ++t) {
                const int d = t << 7;
                const bfloat128 u0 = v_bf16_ld_tnsr_b((int5){d,        r, 0,    0, 0}, in1, SW_L0CS);
                const bfloat128 u1 = v_bf16_ld_tnsr_b((int5){d + u_d1, r, u_c1, 0, 0}, in1, SW_L0CS);
                const bfloat128 u2 = v_bf16_ld_tnsr_b((int5){d + u_d2, r, u_c2, 0, 0}, in1, SW_L0CS);
                const bfloat128 u3 = v_bf16_ld_tnsr_b((int5){d + u_d3, r, u_c3, 0, 0}, in1, SW_L0CS);
                float128 s0, s1, s2, s3;
                DF1_SIGMOID_X2_QUAD_BF16(u0, u1, u2, u3, k_nle, k_c3, k_one, s0, s1, s2, s3);

                const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d,        r, 0,    0, 0}, in0, SW_L0CS));
                const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + x_d1, r, x_c1, 0, 0}, in0, SW_L0CS));
                const float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + x_d2, r, x_c2, 0, 0}, in0, SW_L0CS));
                const float128 x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + x_d3, r, x_c3, 0, 0}, in0, SW_L0CS));
                float128 a0 = v_f32_mul_x2_b(s0, x0.v1, x0.v2);
                float128 a1 = v_f32_mul_x2_b(s1, x1.v1, x1.v2);
                a0 = v_f32_mac_x2_b(s2, x2.v1, x2.v2, a0, 0);
                a1 = v_f32_mac_x2_b(s3, x3.v1, x3.v2, a1, 0);
                const float128 res = v_f32_mul_x2_svv_b(0.25f, a0.v1 + a1.v1, a0.v2 + a1.v2);
                const bfloat128 xb = v_convert_f32_to_bf16_all_b(res);
                v_bf16_st_tnsr((int5){d, r, 0, 0, 0}, out0, xb);
                df1_bf_buf[t] = xb;
                if (t & 1) mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(xb));
                else       mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(xb));
            }
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
            const float64 mx64  = df1_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 sc_v  = (mx64 + 1e-8f) * (1.0f / 240.0f);
            const float64 inv_v = dm_rcp(sc_v);
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_v, inv_v});
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, aux1, sc_v, 0, 0);
#pragma loop_unroll(1)
            for (int p = 0; p < 8; ++p) {
                const bfloat128 sa = df1_bf_buf[p * 2 + 0] * inv_b;
                const bfloat128 sb = df1_bf_buf[p * 2 + 1] * inv_b;
                v_f8_st_tnsr((int5){p << 8, r, 0, 0, 0}, aux0, df1_pack_pair256(sa, sb));
            }
        }
        return;
    }

    // Sub 2: Overlapped hc_alpha_dot (Sub 2A: grid = R -> writes alpha[4, R] to out0!)
    if (sub == 2) {
        const int b4_xhat = (flags >> 5) & 1;
        const uint64 l8   = lid & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);
        const bfloat128 zbf = (bfloat128)0;
#pragma loop_unroll(1)
        for (int r = start[1]; r < end[1]; ++r) {
            float128 d0 = {0}, d1 = {0}, d2 = {0}, d3 = {0};
#pragma loop_unroll(1)
            for (int d = 0; d < 8192; d += 256) {
                const int xc = b4_xhat ? (d >> 11) : 0;
                const int xd = b4_xhat ? (d & 2047) : d;
                const bfloat128 xa  = v_bf16_ld_tnsr_b((int5){xd +   0, r, xc, 0, 0}, in0);
                const bfloat128 xb  = v_bf16_ld_tnsr_b((int5){xd + 128, r, xc, 0, 0}, in0);
                const bfloat128 w0a = v_bf16_ld_tnsr_b((int5){d +   0, 0, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                const bfloat128 w1a = v_bf16_ld_tnsr_b((int5){d +   0, 1, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                const bfloat128 w2a = v_bf16_ld_tnsr_b((int5){d +   0, 2, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                const bfloat128 w3a = v_bf16_ld_tnsr_b((int5){d +   0, 3, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                const bfloat128 w0b = v_bf16_ld_tnsr_b((int5){d + 128, 0, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                const bfloat128 w1b = v_bf16_ld_tnsr_b((int5){d + 128, 1, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                const bfloat128 w2b = v_bf16_ld_tnsr_b((int5){d + 128, 2, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                const bfloat128 w3b = v_bf16_ld_tnsr_b((int5){d + 128, 3, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                d0 = v_bf16_mac_acc32_b(xa, w0a, d0, 0); d1 = v_bf16_mac_acc32_b(xa, w1a, d1, 0);
                d2 = v_bf16_mac_acc32_b(xa, w2a, d2, 0); d3 = v_bf16_mac_acc32_b(xa, w3a, d3, 0);
                d0 = v_bf16_mac_acc32_b(xb, w0b, d0, 0); d1 = v_bf16_mac_acc32_b(xb, w1b, d1, 0);
                d2 = v_bf16_mac_acc32_b(xb, w2b, d2, 0); d3 = v_bf16_mac_acc32_b(xb, w3b, d3, 0);
            }
            float64 s0 = d0.v1 + d0.v2, s1 = d1.v1 + d1.v2, s2 = d2.v1 + d2.v2, s3 = d3.v1 + d3.v2;
            DF1_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
            float64 pa = s0;
            pa = v_f32_sel_eq_i32_b(lanes, 1, s1, pa);
            pa = v_f32_sel_eq_i32_b(lanes, 2, s2, pa);
            pa = v_f32_sel_eq_i32_b(lanes, 3, s3, pa);
            const float64 q = pa * 0.25f;
            const float128 sig = df1_sigmoid_x2_exact(q, q);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, sig.v1 * 2.0f, 3, 0);
        }
        return;
    }

    // Sub 3: In-ELF HC SiLU(x / 4.0f) on [256, R_pad] (or [256, R_pad, 4] b4 sum + optional 4x replicate!)
    if (sub == 3) {
        const int b4_dn  = (flags >> 5) & 1;
        const int b4_up  = (flags >> 6) & 1;
        const int nc_in  = b4_dn ? 4 : 1;
        const int nc_out = b4_up ? 4 : 1;
#pragma loop_unroll(1)
        for (int r = start[1]; r < end[1]; ++r) {
            float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in0, SW_L0CS));
            float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, in0, SW_L0CS));
#pragma loop_unroll(1)
            for (int c = 1; c < nc_in; ++c) {
                const float128 ac = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   r, c, 0, 0}, in0, SW_L0CS));
                const float128 bc = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, r, c, 0, 0}, in0, SW_L0CS));
                a = v_f32_add_x2_b(a, ac.v1, ac.v2);
                b = v_f32_add_x2_b(b, bc.v1, bc.v2);
            }
            const float128 za = v_f32_mul_x2_svv_b(0.25f, a.v1, a.v2);
            const float128 zb = v_f32_mul_x2_svv_b(0.25f, b.v1, b.v2);
            const float128 sa = df1_sigmoid_x2_exact(za.v1, za.v2);
            const float128 sb = df1_sigmoid_x2_exact(zb.v1, zb.v2);
            const bfloat128 oa = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(za, sa.v1, sa.v2));
            const bfloat128 ob = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(zb, sb.v1, sb.v2));
#pragma loop_unroll(1)
            for (int c = 0; c < nc_out; ++c) {
                v_bf16_st_tnsr((int5){0,   r, c, 0, 0}, out0, oa);
                v_bf16_st_tnsr((int5){128, r, c, 0, 0}, out0, ob);
            }
        }
    }
}
#endif

// =====================================================================================================
// KERNEL 2: qwen4_fp8_gdn_conv_dec.o — Fused GDN k=4 Conv1d + SiLU + ab2gb with in-reg FP8 qkv rescale!
// =====================================================================================================
#if (Q4_DFP8_KERNEL == 2)

static inline float64 df2_exp_f32(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 87.0f), -87.0f);
    const float64 t  = v_f32_mac_b(xc, 1.4426950408889634f, (float64)127.0f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 r = p * as_float64(n << 23);
    return v_f32_sel_less_f32_b(x, -87.0f, 0.0f, r);
}

#define DF2_SILU2_F32(z0, z1, o0, o1) do {                                                          \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f;                                               \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    const float64 d0_ = 1.0f + p0_ * as_float64(n0_ << 23);                                         \
    const float64 d1_ = 1.0f + p1_ * as_float64(n1_ << 23);                                         \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                              \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                              \
    e0_ = v_f32_mac_b(e0_, v_f32_mac_b(-d0_, e0_, (float64)1.0f), e0_);                             \
    e1_ = v_f32_mac_b(e1_, v_f32_mac_b(-d1_, e1_, (float64)1.0f), e1_);                             \
    (o0) = (z0) * e0_;                                                                              \
    (o1) = (z1) * e1_;                                                                              \
} while (0)

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor in4, tensor in5, tensor in6, tensor in7,
          tensor out0, tensor out1, tensor out2, tensor out3,
          tensor in_xsc, tensor in_ws,
          int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int B            = (B_srf > 0) ? B_srf : 1;
    const int K            = (K_srf > 0) ? K_srf : 1;
    const int global_reset = flags & 1;
    const int save_snaps   = (flags >> 1) & 1;
    const int has_bias     = (flags >> 2) & 1;
    const int do_ab        = (flags >> 4) & 1;
    const int ab_is_bf16   = (flags >> 5) & 1;
    const int a_is_log     = (flags >> 6) & 1;
    const bfloat128 zbf    = (bfloat128)0;

    const uint64 lid       = read_lane_id_4b_b();
    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi    = (int64)((lid >> 2) & 1u);

    int prev_ct = -1;
    float64 w0_lo = 0.0f, w0_hi = 0.0f, w1_lo = 0.0f, w1_hi = 0.0f;
    float64 w2_lo = 0.0f, w2_hi = 0.0f, w3_lo = 0.0f, w3_hi = 0.0f;
    float64 b_lo  = 0.0f, b_hi  = 0.0f;
    float64 qws_lo = 1.0f, qws_hi = 1.0f;
    float64 neg_exp_a = 0.0f, dt_bias = 0.0f;
    int ab_loaded = 0;

    int cur_ct = (B > 1) ? (start[1] / B) : start[1];
    int cur_b  = start[1] - cur_ct * B;

    for (int item = start[1]; item < end[1]; ++item) {
        const int ct = cur_ct;
        const int b  = cur_b;
        if (++cur_b == B) { cur_b = 0; ++cur_ct; }
        const int c  = ct << 7;

        if (ct != prev_ct) {
            const float64_pair_t w0p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in1), v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w1p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 1, 0, 0, 0}, in1), v_f32_ld_tnsr_b((int5){c + 64, 1, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w2p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 2, 0, 0, 0}, in1), v_f32_ld_tnsr_b((int5){c + 64, 2, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w3p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 3, 0, 0, 0}, in1), v_f32_ld_tnsr_b((int5){c + 64, 3, 0, 0, 0}, in1), shuf_eo, pick_hi);
            w0_lo = w0p.v1; w0_hi = w0p.v2; w1_lo = w1p.v1; w1_hi = w1p.v2;
            w2_lo = w2p.v1; w2_hi = w2p.v2; w3_lo = w3p.v1; w3_hi = w3p.v2;
            qws_lo = v_f32_ld_tnsr_b((int5){c +  0, 0, 0, 0, 0}, in_ws, SW_L0CS);
            qws_hi = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in_ws, SW_L0CS);
            if (has_bias) {
                const float64_pair_t bp = dm_deinterleave_f32_128(
                    v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in3), v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in3), shuf_eo, pick_hi);
                b_lo = bp.v1; b_hi = bp.v2;
            } else {
                b_lo = 0.0f; b_hi = 0.0f;
            }
            prev_ct = ct;
        }

        const int slot    = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, in4));
        const int flags_b = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, in4));
        const int is_rst  = global_reset | (flags_b & 1);
        const int r_base  = b * K;

        if (do_ab && ct == (b & 63)) {
            if (!ab_loaded) {
                const float64 a_raw = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, in6, 31, 0, 0, (float64)0.0f);
                neg_exp_a = a_is_log ? -df2_exp_f32(a_raw) : a_raw;
                dt_bias   = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, in7, 31, 0, 0, (float64)0.0f);
                ab_loaded = 1;
            }
#pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                const int r = r_base + k;
                float64 ab = ab_is_bf16
                    ? convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, in5, 63, 0, 0, zbf), SW_LINEAR).v1
                    : v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, in5);
                const float64 b_vec    = v_f32_mov_dual_group_all_b(ab, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ab);
                const float64 g_vec    = neg_exp_a * dm_softplus_f32(ab + dt_bias);
                const float64 beta_vec = dm_sigmoid_f32(b_vec);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, g_vec,    31, 0);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out3, beta_vec, 31, 0);
            }
        }

        bfloat128 h0 = zbf, h1 = zbf, h2 = zbf;
        float64 f0_lo = 0.0f, f0_hi = 0.0f, f1_lo = 0.0f, f1_hi = 0.0f, f2_lo = 0.0f, f2_hi = 0.0f;
        if (!is_rst) {
            h0 = v_bf16_ld_tnsr_b((int5){c, 0, slot, 0, 0}, in2);
            h1 = v_bf16_ld_tnsr_b((int5){c, 1, slot, 0, 0}, in2);
            h2 = v_bf16_ld_tnsr_b((int5){c, 2, slot, 0, 0}, in2);
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(h0);
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(h1);
            const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(h2);
            f0_lo = p0.v1; f0_hi = p0.v2; f1_lo = p1.v1; f1_hi = p1.v2; f2_lo = p2.v1; f2_hi = p2.v2;
        }

#pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_xsc));
            const bfloat128 cur = dfp8_rescale_bf128(
                v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0), qws_lo, qws_hi, xsc);
            const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(cur);

            float64 acc_lo = v_f32_mac_b(f0_lo, w0_lo, b_lo);
            float64 acc_hi = v_f32_mac_b(f0_hi, w0_hi, b_hi);
            acc_lo = v_f32_mac_b(f1_lo, w1_lo, acc_lo); acc_hi = v_f32_mac_b(f1_hi, w1_hi, acc_hi);
            acc_lo = v_f32_mac_b(f2_lo, w2_lo, acc_lo); acc_hi = v_f32_mac_b(f2_hi, w2_hi, acc_hi);
            acc_lo = v_f32_mac_b(f3.v1, w3_lo, acc_lo); acc_hi = v_f32_mac_b(f3.v2, w3_hi, acc_hi);

            float64 s_lo, s_hi;
            DF2_SILU2_F32(acc_lo, acc_hi, s_lo, s_hi);
            v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s_lo, s_hi}));

            f0_lo = f1_lo; f0_hi = f1_hi; f1_lo = f2_lo; f1_hi = f2_hi; f2_lo = f3.v1; f2_hi = f3.v2;
            h0 = h1; h1 = h2; h2 = cur;
            if (save_snaps) {
                v_bf16_st_tnsr((int5){c, 0, k, slot, 0}, out1, h0);
                v_bf16_st_tnsr((int5){c, 1, k, slot, 0}, out1, h1);
                v_bf16_st_tnsr((int5){c, 2, k, slot, 0}, out1, h2);
            }
        }
        if (!save_snaps) {
            v_bf16_st_tnsr((int5){c, 0, slot, 0, 0}, out1, h0);
            v_bf16_st_tnsr((int5){c, 1, slot, 0, 0}, out1, h1);
            v_bf16_st_tnsr((int5){c, 2, slot, 0, 0}, out1, h2);
        }
    }
}
#endif

// =====================================================================================================
// KERNEL 3: qwen4_fp8_gdn_dec.o — Fused GDN WY-Decode with in-register FP8 z rescale!
// =====================================================================================================
#if (Q4_DFP8_KERNEL == 3)

__local__ float64 df3_s_lo[128];
__local__ float64 df3_s_hi[128];
__local__ float64 df3_q[16];
__local__ float64 df3_k[16];

#define DF3_WY_P_LO(i)  df3_s_lo[(i)]
#define DF3_WY_P_HI(i)  df3_s_hi[(i)]
#define DF3_WY_U_LO(i)  df3_s_lo[10 + (i)]
#define DF3_WY_U_HI(i)  df3_s_hi[10 + (i)]
#define DF3_WY_D_LO(i)  df3_s_lo[20 + (i)]
#define DF3_WY_D_HI(i)  df3_s_hi[20 + (i)]
#define DF3_WY_KI(i)    df3_s_lo[30 + (i)]

static inline float64 df3_exp_f32(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 87.0f), -87.0f);
    const float64 t  = v_f32_mac_b(xc, 1.4426950408889634f, (float64)127.0f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 r = p * as_float64(n << 23);
    return v_f32_sel_less_f32_b(x, -87.0f, 0.0f, r);
}

static inline float64 df3_rsqrt(float64 x) {
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(x) >> 1));
    const float64 hx = x * -0.5f;
    y = y * v_f32_mac_b(hx, y * y, (float64)1.5f);
    return y * v_f32_mac_b(hx, y * y, (float64)1.5f);
}

static inline float64 df3_rep_src_h16(float64 src, int h16) {
    const int d2 = (h16 >> 1) & 3;
    float64 g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src, d2 == 0, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, d2 == 1, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, d2 == 2, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, d2 == 3, 0);
    return v_f32_mov_group_b(g, DM_ALL_MASK, DM_SWAP_GRP, g, h16 & 1, 0);
}

static inline float64 df3_rep_h16(float64 lo, float64 hi, int h16) {
    const int dg = h16 >> 1;
    const int d2 = dg & 3;
    const float64 src = (dg < 4) ? lo : hi;
    float64 g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src, d2 == 0, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, d2 == 1, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, d2 == 2, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, d2 == 3, 0);
    return v_f32_mov_group_b(g, DM_ALL_MASK, DM_SWAP_GRP, g, h16 & 1, 0);
}

static inline float128 df3_sigmoid_x2(float128 x) {
    const float64 k_nle = -1.4426950408889634f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(x.v1, -87.0f), 87.0f), v_f32_min_b(v_f32_max_b(x.v2, -87.0f), 87.0f)};
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f  = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, (float64)0.0096181291f, 0.0555041087f, (float64)0.0096181291f, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)), as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

#define DF3_RSQRT2(X0, X1, Y0, Y1) do {                                                             \
    const float64 hx0_ = (X0) * -0.5f, hx1_ = (X1) * -0.5f;                                         \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64((X0)) >> 1));                            \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64((X1)) >> 1));                            \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                        \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                        \
    (Y0) = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                       \
    (Y1) = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                       \
} while (0)

#define DF3_ROW_SUM1(V0, M4, M2, M1) do {                                                           \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                   \
} while (0)

#define DF3_ROW_SUM2(V0, V1, M4, M2, M1) do {                                                       \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
} while (0)

#define DF3_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));     \
} while (0)

#define DF3_R1_LOAD_A0_2(KB, D0, D1) do {                                                           \
    tk0 = v_f32_shuffle_b(k0_grp, (uchar256)(D0), 0, tk0);                                          \
    tk1 = v_f32_shuffle_b(k0_grp, (uchar256)(D1), 0, tk1);                                          \
    const float128 s0_ = {v_f32_ld_tnsr_b((int5){0,  (KB)+0, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), \
                          v_f32_ld_tnsr_b((int5){64, (KB)+0, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)}; \
    const float128 s1_ = {v_f32_ld_tnsr_b((int5){0,  (KB)+1, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), \
                          v_f32_ld_tnsr_b((int5){64, (KB)+1, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)}; \
    df3_s_lo[(KB) + 0] = s0_.v1; df3_s_hi[(KB) + 0] = s0_.v2;                                       \
    df3_s_lo[(KB) + 1] = s1_.v1; df3_s_hi[(KB) + 1] = s1_.v2;                                       \
    vp0 = v_f32_mac_x2_b(s0_, tk0, tk0, vp0, 0); vp1 = v_f32_mac_x2_b(s1_, tk1, tk1, vp1, 0);       \
} while (0)

#define DF3_R1_BLAST_2(KB, D0, D1) do {                                                             \
    tk0 = v_f32_shuffle_b(kc_grp, (uchar256)(D0), 0, tk0); tk1 = v_f32_shuffle_b(kc_grp, (uchar256)(D1), 0, tk1); \
    tq0 = v_f32_shuffle_b(qc_grp, (uchar256)(D0), 0, tq0); tq1 = v_f32_shuffle_b(qc_grp, (uchar256)(D1), 0, tq1); \
    float128 s0_ = {df3_s_lo[(KB) + 0], df3_s_hi[(KB) + 0]};                                        \
    float128 s1_ = {df3_s_lo[(KB) + 1], df3_s_hi[(KB) + 1]};                                        \
    s0_ = v_f32_mac_x2_b(delta, tk0, tk0, v_f32_mul_x2_b(s0_, decay, decay), 0);                    \
    s1_ = v_f32_mac_x2_b(delta, tk1, tk1, v_f32_mul_x2_b(s1_, decay, decay), 0);                    \
    v_f32_st_tnsr((int5){0,  (KB) + 0, h, slot, 0}, s_pool_out, s0_.v1);                            \
    v_f32_st_tnsr((int5){64, (KB) + 0, h, slot, 0}, s_pool_out, s0_.v2);                            \
    v_f32_st_tnsr((int5){0,  (KB) + 1, h, slot, 0}, s_pool_out, s1_.v1);                            \
    v_f32_st_tnsr((int5){64, (KB) + 1, h, slot, 0}, s_pool_out, s1_.v2);                            \
    o0 = v_f32_mac_x2_b(s0_, tq0, tq0, o0, 0); o1 = v_f32_mac_x2_b(s1_, tq1, tq1, o1, 0);           \
} while (0)

#define DF3_WY_UPD_4(SA, SB, SC, SD, D0, D1, D2, D3) do {                                           \
    tk0 = v_f32_shuffle_b(kj_grp, (uchar256)(D0), 0, tk0); tk1 = v_f32_shuffle_b(kj_grp, (uchar256)(D1), 0, tk1); \
    tq0 = v_f32_shuffle_b(kj_grp, (uchar256)(D2), 0, tq0); tq1 = v_f32_shuffle_b(kj_grp, (uchar256)(D3), 0, tq1); \
    (SA) = v_f32_mac_x2_b(dj, tk0, tk0, (SA), 0); (SB) = v_f32_mac_x2_b(dj, tk1, tk1, (SB), 0);     \
    (SC) = v_f32_mac_x2_b(dj, tq0, tq0, (SC), 0); (SD) = v_f32_mac_x2_b(dj, tq1, tq1, (SD), 0);     \
} while (0)

#define DF3_WY_PROJ2T_ROW(SV, IDX) do {                                                             \
    const uchar256 shm_ = (uchar256)(IDX);                                                          \
    tk0 = v_f32_shuffle_b(kr0, shm_, 0, tk0); tq0 = v_f32_shuffle_b(qr0, shm_, 0, tq0);             \
    tk1 = v_f32_shuffle_b(kr1, shm_, 0, tk1); tq1 = v_f32_shuffle_b(qr1, shm_, 0, tq1);             \
    p0 = v_f32_mac_x2_b((SV), tk0, tk0, p0, 0); u0 = v_f32_mac_x2_b((SV), tq0, tq0, u0, 0);         \
    p1 = v_f32_mac_x2_b((SV), tk1, tk1, p1, 0); u1 = v_f32_mac_x2_b((SV), tq1, tq1, u1, 0);         \
} while (0)

void main(tensor qkv_in, tensor z_in, tensor g_in, tensor beta_in,
          tensor norm_w, tensor s_pool_in, tensor s_pool_out, tensor out_bf16,
          tensor log_pool_in, tensor log_pool_out, tensor slot_meta,
          tensor in_xsc, tensor in_z_ws,
          float l2_eps, float norm_eps, int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    (void)B_srf;
    const int global_reset  = flags & 1;
    const int snap_mode     = (flags >> 1) & 3;
    const int use_silu_gate = (flags >> 3) & 1;
    const int commit_only   = (flags >> 4) & 1;
    const int K = commit_only ? 0 : ((K_srf > 0) ? K_srf : 1);

    const float q_scale = 0.08838834764831845f;
    const float inv_128 = 1.0f / 128.0f;
    const float64 z0    = 0.0f;
    const float128 z128 = {0.0f, 0.0f};

    const uint64 l8   = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const float128 nw = {v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w), v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)};

    for (int item = start[1]; item < end[1]; ++item) {
        const int b = item >> 5;
        const int h = item & 31;
        const int slot      = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, slot_meta));
        const int pending_a = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, slot_meta));
        const int log_cur   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, b, 0, 0, 0}, slot_meta)) & 1;
        const int flags_b   = s_i32_ld_g((__global__ int*)gen_addr((int5){3, b, 0, 0, 0}, slot_meta));
        const int reset_b   = global_reset | (flags_b & 1);
        const int do_ld     = !reset_b;
        const int log_nxt   = log_cur ^ 1;
        if (commit_only && pending_a <= 0 && !reset_b) continue;

        const int h_kv   = h >> 1;
        const int q_col  = h_kv << 7;
        const int k_col  = 2048 + q_col;
        const int v_col  = 4096 + (h << 7);
        const int z_col  = h << 7;
        const int r_base = b * K;
        float64 tk0 = z0, tk1 = z0, tq0 = z0, tq1 = z0;

#pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float128 qf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float128 kf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            float64 sq_q = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            float64 sq_k = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            DF3_ROW_SUM2(sq_q, sq_k, m4, m2, m1);
            float64 rq, rk;
            DF3_RSQRT2(sq_q + l2_eps, sq_k + l2_eps, rq, rk);
            const float64 rqs = rq * q_scale;
            df3_q[k] = qf.v1 * rqs; df3_q[8 + k] = qf.v2 * rqs;
            df3_k[k] = kf.v1 * rk;  df3_k[8 + k] = kf.v2 * rk;
        }

        const int fast_r1 = (!commit_only && snap_mode == 0 && K == 1 && pending_a == 0);
        if (fast_r1) {
            const float64 k0_lo = df3_k[0], k0_hi = df3_k[8], q0_lo = df3_q[0], q0_hi = df3_q[8];
            float128 vp0 = z128, vp1 = z128;
#pragma loop_unroll(1)
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 k0_grp = df3_rep_h16(k0_lo, k0_hi, h16);
                const int kb = h16 << 3;
                DF3_R1_LOAD_A0_2(kb + 0, 128, 129); DF3_R1_LOAD_A0_2(kb + 2, 130, 131);
                DF3_R1_LOAD_A0_2(kb + 4, 132, 133); DF3_R1_LOAD_A0_2(kb + 6, 134, 135);
            }
            const float128 vp_cur = v_f32_add_x2_b(vp0, vp1.v1, vp1.v2);
            const float128 v_cur  = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r_base, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float g_cur     = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r_base, 0, 0, 0}, g_in));
            const float beta_cur  = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r_base, 0, 0, 0}, beta_in));
            const float64 decay   = df3_exp_f32((float64)g_cur);
            const float64 beta_v  = (float64)beta_cur;
            const float128 delta  = v_f32_mul_x2_b(v_f32_madd_x2_b(vp_cur, -decay, v_cur, -decay, 0), beta_v, beta_v);
            float128 o0 = z128, o1 = z128;
#pragma loop_unroll(1)
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 kc_grp = df3_rep_h16(k0_lo, k0_hi, h16);
                const float64 qc_grp = df3_rep_h16(q0_lo, q0_hi, h16);
                const int kb = h16 << 3;
                DF3_R1_BLAST_2(kb + 0, 128, 129); DF3_R1_BLAST_2(kb + 2, 130, 131);
                DF3_R1_BLAST_2(kb + 4, 132, 133); DF3_R1_BLAST_2(kb + 6, 134, 135);
            }
            const float128 o = v_f32_add_x2_b(o0, o1.v1, o1.v2);
            df3_q[0] = o.v1; df3_q[8] = o.v2;
        } else {
            float64 D_tot = 1.0f;
            if (pending_a > 0) {
                float64 suf = 1.0f;
#pragma loop_unroll(1)
                for (int j = pending_a - 1; j >= 0; --j) {
                    const float128 d_raw = {v_f32_ld_tnsr_b((int5){0,  h, j, log_cur, slot}, log_pool_in),
                                            v_f32_ld_tnsr_b((int5){64, h, j, log_cur, slot}, log_pool_in)};
                    const float128 d_sc = v_f32_mul_x2_b(d_raw, suf, suf);
                    DF3_WY_D_LO(j) = d_sc.v1; DF3_WY_D_HI(j) = d_sc.v2;
                    DF3_WY_KI(j)     = v_f32_ld_tnsr_b((int5){0,  32 + h, j, log_cur, slot}, log_pool_in);
                    DF3_WY_KI(8 + j) = v_f32_ld_tnsr_b((int5){64, 32 + h, j, log_cur, slot}, log_pool_in);
                    const float gj_s = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 64, j, log_cur, slot}, log_pool_in));
                    suf = suf * df3_exp_f32((float64)gj_s);
                }
                D_tot = suf;
            }
#pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                DF3_WY_P_LO(k) = z0; DF3_WY_P_HI(k) = z0; DF3_WY_U_LO(k) = z0; DF3_WY_U_HI(k) = z0;
            }
            const int commit_sa_now = (snap_mode != 0 || commit_only) && ((pending_a > 0) || reset_b);
#pragma loop_unroll(1)
            for (int h16 = 0; h16 < 16; ++h16) {
                const int kb = h16 << 3;
                const int h_off = (h16 >= 8) ? 8 : 0;
                float128 s0 = {v_f32_ld_tnsr_b((int5){0, kb+0, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+0, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s1 = {v_f32_ld_tnsr_b((int5){0, kb+1, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+1, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s2 = {v_f32_ld_tnsr_b((int5){0, kb+2, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+2, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s3 = {v_f32_ld_tnsr_b((int5){0, kb+3, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+3, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s4 = {v_f32_ld_tnsr_b((int5){0, kb+4, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+4, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s5 = {v_f32_ld_tnsr_b((int5){0, kb+5, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+5, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s6 = {v_f32_ld_tnsr_b((int5){0, kb+6, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+6, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s7 = {v_f32_ld_tnsr_b((int5){0, kb+7, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+7, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                if (pending_a > 0) {
                    s0 = v_f32_mul_x2_b(s0, D_tot, D_tot); s1 = v_f32_mul_x2_b(s1, D_tot, D_tot);
                    s2 = v_f32_mul_x2_b(s2, D_tot, D_tot); s3 = v_f32_mul_x2_b(s3, D_tot, D_tot);
                    s4 = v_f32_mul_x2_b(s4, D_tot, D_tot); s5 = v_f32_mul_x2_b(s5, D_tot, D_tot);
                    s6 = v_f32_mul_x2_b(s6, D_tot, D_tot); s7 = v_f32_mul_x2_b(s7, D_tot, D_tot);
#pragma loop_unroll(1)
                    for (int j = 0; j < pending_a; ++j) {
                        const float128 dj = {DF3_WY_D_LO(j), DF3_WY_D_HI(j)};
                        const float64 kj_grp = df3_rep_src_h16(DF3_WY_KI(h_off + j), h16);
                        DF3_WY_UPD_4(s0, s1, s2, s3, 128, 129, 130, 131);
                        DF3_WY_UPD_4(s4, s5, s6, s7, 132, 133, 134, 135);
                    }
                }
                if (commit_sa_now) {
                    v_f32_st_tnsr((int5){0, kb+0, h, slot, 0}, s_pool_out, s0.v1); v_f32_st_tnsr((int5){64, kb+0, h, slot, 0}, s_pool_out, s0.v2);
                    v_f32_st_tnsr((int5){0, kb+1, h, slot, 0}, s_pool_out, s1.v1); v_f32_st_tnsr((int5){64, kb+1, h, slot, 0}, s_pool_out, s1.v2);
                    v_f32_st_tnsr((int5){0, kb+2, h, slot, 0}, s_pool_out, s2.v1); v_f32_st_tnsr((int5){64, kb+2, h, slot, 0}, s_pool_out, s2.v2);
                    v_f32_st_tnsr((int5){0, kb+3, h, slot, 0}, s_pool_out, s3.v1); v_f32_st_tnsr((int5){64, kb+3, h, slot, 0}, s_pool_out, s3.v2);
                    v_f32_st_tnsr((int5){0, kb+4, h, slot, 0}, s_pool_out, s4.v1); v_f32_st_tnsr((int5){64, kb+4, h, slot, 0}, s_pool_out, s4.v2);
                    v_f32_st_tnsr((int5){0, kb+5, h, slot, 0}, s_pool_out, s5.v1); v_f32_st_tnsr((int5){64, kb+5, h, slot, 0}, s_pool_out, s5.v2);
                    v_f32_st_tnsr((int5){0, kb+6, h, slot, 0}, s_pool_out, s6.v1); v_f32_st_tnsr((int5){64, kb+6, h, slot, 0}, s_pool_out, s6.v2);
                    v_f32_st_tnsr((int5){0, kb+7, h, slot, 0}, s_pool_out, s7.v1); v_f32_st_tnsr((int5){64, kb+7, h, slot, 0}, s_pool_out, s7.v2);
                }
#pragma loop_unroll(1)
                for (int k = 0; k < K; k += 2) {
                    const int k1 = (k + 1 < K) ? (k + 1) : k;
                    const float64 kr0 = df3_rep_src_h16(df3_k[h_off + k],  h16);
                    const float64 qr0 = df3_rep_src_h16(df3_q[h_off + k],  h16);
                    const float64 kr1 = df3_rep_src_h16(df3_k[h_off + k1], h16);
                    const float64 qr1 = df3_rep_src_h16(df3_q[h_off + k1], h16);
                    float128 p0 = {DF3_WY_P_LO(k), DF3_WY_P_HI(k)}, u0 = {DF3_WY_U_LO(k), DF3_WY_U_HI(k)};
                    float128 p1 = {DF3_WY_P_LO(k + 1), DF3_WY_P_HI(k + 1)}, u1 = {DF3_WY_U_LO(k + 1), DF3_WY_U_HI(k + 1)};
                    DF3_WY_PROJ2T_ROW(s0, 128); DF3_WY_PROJ2T_ROW(s1, 129);
                    DF3_WY_PROJ2T_ROW(s2, 130); DF3_WY_PROJ2T_ROW(s3, 131);
                    DF3_WY_PROJ2T_ROW(s4, 132); DF3_WY_PROJ2T_ROW(s5, 133);
                    DF3_WY_PROJ2T_ROW(s6, 134); DF3_WY_PROJ2T_ROW(s7, 135);
                    DF3_WY_P_LO(k) = p0.v1; DF3_WY_P_HI(k) = p0.v2; DF3_WY_U_LO(k) = u0.v1; DF3_WY_U_HI(k) = u0.v2;
                    DF3_WY_P_LO(k + 1) = p1.v1; DF3_WY_P_HI(k + 1) = p1.v2; DF3_WY_U_LO(k + 1) = u1.v1; DF3_WY_U_HI(k + 1) = u1.v2;
                }
            }
            if (commit_only) continue;

            float64 D_r = 1.0f;
#pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                const int r = r_base + k;
                const float64 kr_lo = df3_k[k], kr_hi = df3_k[8 + k], qr_lo = df3_q[k], qr_hi = df3_q[8 + k];
                float128 vp    = v_f32_mul_x2_b((float128){DF3_WY_P_LO(k), DF3_WY_P_HI(k)}, D_r, D_r);
                float128 o_pre = v_f32_mul_x2_b((float128){DF3_WY_U_LO(k), DF3_WY_U_HI(k)}, D_r, D_r);
#pragma loop_unroll(1)
                for (int j = 0; j < k; j += 2) {
                    const int has1 = (j + 1 < k), j1 = has1 ? (j + 1) : j;
                    const float64 kj0_lo = df3_k[j], kj0_hi = df3_k[8 + j], kj1_lo = df3_k[j1], kj1_hi = df3_k[8 + j1];
                    float64 kk0 = v_f32_mac_b(kr_lo, kj0_lo, kr_hi * kj0_hi);
                    float64 qk0 = v_f32_mac_b(qr_lo, kj0_lo, qr_hi * kj0_hi);
                    float64 kk1 = v_f32_mac_b(kr_lo, kj1_lo, kr_hi * kj1_hi);
                    float64 qk1 = v_f32_mac_b(qr_lo, kj1_lo, qr_hi * kj1_hi);
                    DF3_ROW_SUM4(kk0, qk0, kk1, qk1, m4, m2, m1);
                    kk1 = v_f32_mov_b(z0, 0, kk1, !has1, 0);
                    qk1 = v_f32_mov_b(z0, 0, qk1, !has1, 0);
                    const float128 dj0 = {DF3_WY_D_LO(j), DF3_WY_D_HI(j)}, dj1 = {DF3_WY_D_LO(j1), DF3_WY_D_HI(j1)};
                    vp = v_f32_mac_x2_b(dj0, kk0, kk0, vp, 0); o_pre = v_f32_mac_x2_b(dj0, qk0, qk0, o_pre, 0);
                    vp = v_f32_mac_x2_b(dj1, kk1, kk1, vp, 0); o_pre = v_f32_mac_x2_b(dj1, qk1, qk1, o_pre, 0);
                }
                const float128 v_cur = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
                const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, g_in));
                const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, beta_in));
                const float64 dec_r  = df3_exp_f32((float64)g_cur);
                float64 qk_rr = v_f32_mac_b(qr_lo, kr_lo, qr_hi * kr_hi);
                DF3_ROW_SUM1(qk_rr, m4, m2, m1);
                const float64 beta_v = (float64)beta_cur;
                const float128 delta = v_f32_mul_x2_b(v_f32_madd_x2_b(vp, -dec_r, v_cur, -dec_r, 0), beta_v, beta_v);
                const float128 o     = v_f32_mac_x2_b(delta, qk_rr, qk_rr, v_f32_mul_x2_b(o_pre, dec_r, dec_r), 0);
                df3_q[k] = o.v1; df3_q[8 + k] = o.v2;
                if (snap_mode == 2) {
                    v_f32_st_tnsr((int5){0,  h,      k, log_nxt, slot}, log_pool_out, delta.v1);
                    v_f32_st_tnsr((int5){64, h,      k, log_nxt, slot}, log_pool_out, delta.v2);
                    v_f32_st_tnsr((int5){0,  32 + h, k, log_nxt, slot}, log_pool_out, kr_lo);
                    v_f32_st_tnsr((int5){64, 32 + h, k, log_nxt, slot}, log_pool_out, kr_hi);
                    s_f32_st_g((__global__ float*)gen_addr((int5){h, 64, k, log_nxt, slot}, log_pool_out), g_cur);
                }
#pragma loop_unroll(1)
                for (int j = 0; j < k; ++j) {
                    const float128 dj = v_f32_mul_x2_b((float128){DF3_WY_D_LO(j), DF3_WY_D_HI(j)}, dec_r, dec_r);
                    DF3_WY_D_LO(j) = dj.v1; DF3_WY_D_HI(j) = dj.v2;
                }
                DF3_WY_D_LO(k) = delta.v1; DF3_WY_D_HI(k) = delta.v2;
                D_r = D_r * dec_r;
            }
        }

        // Load head h's 128 pre-interleaved z weight scales ONCE across K tokens!
        const float64 zws0 = v_f32_ld_tnsr_b((int5){z_col +  0, 0, 0, 0, 0}, in_z_ws, SW_L0CS);
        const float64 zws1 = v_f32_ld_tnsr_b((int5){z_col + 64, 0, 0, 0, 0}, in_z_ws, SW_L0CS);
#pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float128 o = {df3_q[k], df3_q[8 + k]};
            float64 sum_sq_o = v_f32_mac_b(o.v1, o.v1, o.v2 * o.v2);
            DF3_ROW_SUM1(sum_sq_o, m4, m2, m1);
            const float64 rrms_o = df3_rsqrt(sum_sq_o * inv_128 + norm_eps);
            const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_xsc));
            const bfloat128 zb = dfp8_rescale_bf128(v_bf16_ld_tnsr_b((int5){z_col, r, 0, 0, 0}, z_in), zws0, zws1, xsc);
            const float128 zf = convert_bfloat128_to_float128(zb, SW_LINEAR);
            float128 g_act = df3_sigmoid_x2(zf);
            const float128 g_silu = v_f32_mul_x2_b(g_act, zf.v1, zf.v2);
            g_act.v1 = v_f32_mov_b(g_silu.v1, 0, g_act.v1, use_silu_gate, 0);
            g_act.v2 = v_f32_mov_b(g_silu.v2, 0, g_act.v2, use_silu_gate, 0);
            const float128 y = v_f32_mul_x2_b(v_f32_mul_x2_b(v_f32_mul_x2_b(o, rrms_o, rrms_o), nw.v1, nw.v2), g_act.v1, g_act.v2);
            v_bf16_st_tnsr((int5){z_col, r, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128(y, SW_LINEAR));
        }
    }
}
#endif

// =====================================================================================================
// KERNEL 4: qwen4_fp8_attn_qkv_dec.o — Fused Paged Attn QKV / Idx-QK Prep with in-reg FP8 rescale!
//   Sub 0: in_ws = [9216] F32 (q_gate[0..8191], kv_raw[8192..9215])
//   Sub 1: in_ws = [640]  F32 (idx_qk[0..639]) -> ONLY rescales current-round rows (gp >= cur_pos0)!
// =====================================================================================================
#if (Q4_DFP8_KERNEL == 4)

static inline float64 df4_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}

static inline int df4_find_seq(int r, int B, tensor meta_t) {
    int lo = 0, hi = B - 1;
#pragma nounroll
    while (lo < hi) {
        const int mid  = (lo + hi + 1) >> 1;
        const int roff = s_i32_ld_g((__global__ int*)gen_addr((int5){2, mid, 0, 0, 0}, meta_t));
        if (r >= roff) lo = mid;
        else           hi = mid - 1;
    }
    return lo;
}

static inline float64 df4_rope64(float64 x0, float64 cos64, float64 sin_s) {
    const float64 x_sw = v_f32_mov_dual_group_all_b(x0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, df4_undef_f32());
    return v_f32_mac_b(x_sw, sin_s, x0 * cos64);
}

static inline float64_pair_t df4_load_rope64(tensor cos_tab, tensor sin_tab, int pos, int max_pos, int64 lane64) {
    const int p = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
    const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, p, 0, 0, 0}, cos_tab, 31, 0, 0, (float64)1.0f);
    const float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, p, 0, 0, 0}, sin_tab, 31, 0, 0, (float64)0.0f);
    const float64 c64 = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, df4_undef_f32());
    const float64 s64 = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, df4_undef_f32());
    float64_pair_t res;
    res.v1 = c64;
    res.v2 = v_f32_sel_less_i32_b(lane64, 32, -s64, s64);
    return res;
}

typedef struct { bfloat128 lo; bfloat128 hi; } df4_bf128_pair_t;

static inline df4_bf128_pair_t df4_norm_rope_d256(
    float64 x0, float64 x1, float64 x2, float64 x3,
    float64 w0, float64 w1, float64 w2, float64 w3,
    float64 cos64, float64 sin_s, float eps) {
    const float64 mx = dm_row_max(v_f32_max_b(v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)),
                                              v_f32_max_b(v_f32_abs_b(x2), v_f32_abs_b(x3))));
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, v_f32_cmp_grt_b(mx, 1.0e15f), 0);
    const float64 s0 = x0 * sc, s1 = x1 * sc, s2 = x2 * sc, s3 = x3 * sc;
    const float64 sq = v_f32_mac_b(s0, s0, v_f32_mac_b(s1, s1, v_f32_mac_b(s2, s2, s3 * s3)));
    const float64 rrms = dm_rsqrt(dm_row_sum(sq) * (1.0f / 256.0f) + (eps * sc) * sc);
    const float64 n0 = dm_bf16_round64((s0 * rrms) * w0), n1 = dm_bf16_round64((s1 * rrms) * w1);
    const float64 n2 = dm_bf16_round64((s2 * rrms) * w2), n3 = dm_bf16_round64((s3 * rrms) * w3);
    df4_bf128_pair_t res;
    res.lo = dm_f32_pair_to_bf16_linear(df4_rope64(n0, cos64, sin_s), n1);
    res.hi = dm_f32_pair_to_bf16_linear(n2, n3);
    return res;
}

static inline bfloat128 df4_norm_rope_d128(
    float64 x0, float64 x1, float64 w0, float64 w1, float64 cos64, float64 sin_s, float eps) {
    const float64 mx = dm_row_max(v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)));
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, v_f32_cmp_grt_b(mx, 1.0e15f), 0);
    const float64 s0 = x0 * sc, s1 = x1 * sc;
    const float64 sq = v_f32_mac_b(s0, s0, s1 * s1);
    const float64 rrms = dm_rsqrt(dm_row_sum(sq) * (1.0f / 128.0f) + (eps * sc) * sc);
    const float64 n0 = dm_bf16_round64((s0 * rrms) * w0), n1 = dm_bf16_round64((s1 * rrms) * w1);
    return dm_f32_pair_to_bf16_linear(df4_rope64(n0, cos64, sin_s), n1);
}

static inline bfloat128 df4_ld_rescale(tensor t_bf, int col, int r, tensor in_ws, int ws_col, float64 xsc) {
    const bfloat128 raw = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, t_bf);
    const float64 w0 = v_f32_ld_tnsr_b((int5){ws_col +  0, 0, 0, 0, 0}, in_ws, SW_L0CS);
    const float64 w1 = v_f32_ld_tnsr_b((int5){ws_col + 64, 0, 0, 0, 0}, in_ws, SW_L0CS);
    return dfp8_rescale_bf128(raw, w0, w1, xsc);
}

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6, tensor in7,
          tensor out0, tensor out1, tensor out2, tensor out3,
          tensor in_xsc, tensor in_ws,
          float eps, int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int B             = (B_srf > 0) ? B_srf : 1;
    const int K             = K_srf;
    const int sub_mode      = flags & 1;
    const int q_grp_major   = (flags >> 2) & 1;
    const int pingpong_tail = (flags >> 3) & 1;
    const int max_pos       = get_dim_size(in4, 1);

    int cur_b = (K > 0) ? ((B > 1) ? (start[1] / K) : ((start[1] < K) ? 0 : 1))
                        : df4_find_seq(start[1], B, in6);
    if (cur_b >= B) return;
    --cur_b;
    int cur_slot = 0, cur_pos0 = 0, cur_roff = 0, cur_rlen = 0, cur_rend = -1, cur_tcur = 0;
    const int64 i_lanes = as_int64(read_lane_id_4b_b());
    int cache_slot = -1, cache_lp = -1, cache_pp = 0;

    if (sub_mode == 0) {
        const float64 qw0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in2);
        const float64 qw1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in2);
        const float64 qw2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in2);
        const float64 qw3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in2);
        const float64 kw0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in3);
        const float64 kw1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in3);
        const float64 kw2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in3);
        const float64 kw3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in3);

        for (int r = start[1]; r < end[1]; ++r) {
#pragma nounroll
            while (r >= cur_rend) {
                ++cur_b;
                if (cur_b >= B) return;
                cur_slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, in6));
                cur_pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, in6));
                cur_roff = (K > 0) ? (cur_b * K) : s_i32_ld_g((__global__ int*)gen_addr((int5){2, cur_b, 0, 0, 0}, in6));
                cur_rlen = (K > 0) ? K           : s_i32_ld_g((__global__ int*)gen_addr((int5){3, cur_b, 0, 0, 0}, in6));
                cur_rend = cur_roff + cur_rlen;
            }
            const int pos = cur_pos0 + (r - cur_roff);
            const int lp  = pos >> 8;
            if (cur_slot != cache_slot || lp != cache_lp) {
                cache_pp = s_i32_ld_g((__global__ int*)gen_addr((int5){lp, cur_slot, 0, 0, 0}, in7));
                cache_slot = cur_slot; cache_lp = lp;
            }
            const int phys_tok = (cache_pp << 8) | (pos & 255);
            const float64 xsc  = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_xsc));
            const float64_pair_t cs = df4_load_rope64(in4, in5, pos, max_pos, i_lanes);
            const float64 cos64 = cs.v1, sin_s = cs.v2;

#pragma loop_unroll(1)
            for (int h = 0; h < 18; ++h) {
                const int is_k = (h >= 16);
                const int kh   = h - 16;
                const int col0 = is_k ? (kh << 8) : (h << 9);
                const int ws0  = is_k ? (8192 + col0) : col0;
                const bfloat128 raw0 = is_k
                    ? df4_ld_rescale(in1, col0,       r, in_ws, ws0,       xsc)
                    : df4_ld_rescale(in0, col0,       r, in_ws, ws0,       xsc);
                const bfloat128 raw1 = is_k
                    ? df4_ld_rescale(in1, col0 + 128, r, in_ws, ws0 + 128, xsc)
                    : df4_ld_rescale(in0, col0 + 128, r, in_ws, ws0 + 128, xsc);
                const float128 xl0 = convert_bfloat128_to_float128(raw0, SW_LINEAR);
                const float128 xl1 = convert_bfloat128_to_float128(raw1, SW_LINEAR);
                const df4_bf128_pair_t yo = df4_norm_rope_d256(
                    xl0.v1, xl0.v2, xl1.v1, xl1.v2,
                    is_k ? kw0 : qw0, is_k ? kw1 : qw1, is_k ? kw2 : qw2, is_k ? kw3 : qw3,
                    cos64, sin_s, eps);
                if (!is_k) {
                    if (q_grp_major) {
                        v_bf16_st_tnsr((int5){0,   h & 7, r, h >> 3, 0}, out0, yo.lo);
                        v_bf16_st_tnsr((int5){128, h & 7, r, h >> 3, 0}, out0, yo.hi);
                    } else {
                        v_bf16_st_tnsr((int5){0,   h, r, 0, 0}, out0, yo.lo);
                        v_bf16_st_tnsr((int5){128, h, r, 0, 0}, out0, yo.hi);
                    }
                    const int g_col = (h << 9) + 256, go_col = h << 8;
                    v_bf16_st_tnsr((int5){go_col,       r, 0, 0, 0}, out1, df4_ld_rescale(in0, g_col,       r, in_ws, g_col,       xsc));
                    v_bf16_st_tnsr((int5){go_col + 128, r, 0, 0, 0}, out1, df4_ld_rescale(in0, g_col + 128, r, in_ws, g_col + 128, xsc));
                } else {
                    const int v_col = 512 + (kh << 8), v_ws = 8192 + v_col;
                    v_bf16_st_tnsr((int5){0,   phys_tok, kh, 0, 0}, out2, yo.lo);
                    v_bf16_st_tnsr((int5){128, phys_tok, kh, 0, 0}, out2, yo.hi);
                    v_bf16_st_tnsr((int5){0,   phys_tok, kh, 0, 0}, out3, df4_ld_rescale(in1, v_col,       r, in_ws, v_ws,       xsc));
                    v_bf16_st_tnsr((int5){128, phys_tok, kh, 0, 0}, out3, df4_ld_rescale(in1, v_col + 128, r, in_ws, v_ws + 128, xsc));
                }
            }
        }
        return;
    }

    // Sub 1: Idx-QK Prep (in_ws = [640] F32: q_idx[0..511], k_idx[512..639])
    const float64 qw0  = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in1);
    const float64 qw1  = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in1);
    const float64 kw0  = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in2);
    const float64 kw1  = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in2);
    const float64 kws0 = v_f32_ld_tnsr_b((int5){512, 0, 0, 0, 0}, in_ws, SW_L0CS);
    const float64 kws1 = v_f32_ld_tnsr_b((int5){576, 0, 0, 0, 0}, in_ws, SW_L0CS);

    for (int r = start[1]; r < end[1]; ++r) {
#pragma nounroll
        while (r >= cur_rend) {
            ++cur_b;
            if (cur_b >= B) return;
            cur_slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, in6));
            cur_pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, in6));
            cur_roff = (K > 0) ? (cur_b * K) : s_i32_ld_g((__global__ int*)gen_addr((int5){2, cur_b, 0, 0, 0}, in6));
            cur_rlen = (K > 0) ? K           : s_i32_ld_g((__global__ int*)gen_addr((int5){3, cur_b, 0, 0, 0}, in6));
            cur_rend = cur_roff + cur_rlen;
            cur_tcur = s_i32_ld_g((__global__ int*)gen_addr((int5){4, cur_b, 0, 0, 0}, in6)) & 1;
        }
        const int k   = r - cur_roff;
        const int pos = cur_pos0 + k;
        const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_xsc));
        const float64_pair_t cs = df4_load_rope64(in4, in5, pos, max_pos, i_lanes);
        const float64 cos64 = cs.v1, sin_s = cs.v2;

#pragma loop_unroll(1)
        for (int h = 0; h < 4; ++h) {
            const int hc = h << 7;
            const bfloat128 qb = df4_ld_rescale(in0, hc, r, in_ws, hc, xsc);
            const float128 qf  = convert_bfloat128_to_float128(qb, SW_LINEAR);
            v_bf16_st_tnsr((int5){0, h, r, 0, 0}, out0, df4_norm_rope_d128(qf.v1, qf.v2, qw0, qw1, cos64, sin_s, eps));
        }

        if ((pos & 3) == 3) {
            const int g = pos >> 2, base_p = g << 2;
            float64 sum0 = 0.0f, sum1 = 0.0f;
#pragma loop_unroll(1)
            for (int m = 0; m < 4; ++m) {
                const int gp = base_p + m;
                bfloat128 kb;
                if (gp < cur_pos0) {
                    kb = v_bf16_ld_tnsr_b((int5){0, m, cur_tcur, cur_slot, 0}, in3);
                } else {
                    const int r_gp = cur_roff + (gp - cur_pos0);
                    const float64 xsc_gp = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r_gp, 0, 0, 0, 0}, in_xsc));
                    kb = dfp8_rescale_bf128(v_bf16_ld_tnsr_b((int5){512, r_gp, 0, 0, 0}, in0), kws0, kws1, xsc_gp);
                }
                const float128 kf = convert_bfloat128_to_float128(kb, SW_LINEAR);
                sum0 += kf.v1; sum1 += kf.v2;
            }
            const float64 m0 = dm_bf16_round64(sum0 * 0.25f), m1 = dm_bf16_round64(sum1 * 0.25f);
            const float64_pair_t cb = df4_load_rope64(in4, in5, base_p, max_pos, i_lanes);
            const int lp = g >> 6;
            if (cur_slot != cache_slot || lp != cache_lp) {
                cache_pp = s_i32_ld_g((__global__ int*)gen_addr((int5){lp, cur_slot, 0, 0, 0}, in7));
                cache_slot = cur_slot; cache_lp = lp;
            }
            const int phys_blk = (cache_pp << 6) | (g & 63);
            v_bf16_st_tnsr((int5){0, phys_blk, 0, 0, 0}, out1, df4_norm_rope_d128(m0, m1, kw0, kw1, cb.v1, cb.v2, eps));
        }

        if (k == cur_rlen - 1) {
            const int end_pos = cur_pos0 + cur_rlen, rem = end_pos & 3, tail_base = end_pos - rem;
            const int tail_dst = pingpong_tail ? (cur_tcur ^ 1) : cur_tcur;
#pragma loop_unroll(1)
            for (int m = 0; m < rem; ++m) {
                const int gp = tail_base + m;
                bfloat128 kb;
                if (gp < cur_pos0) {
                    kb = v_bf16_ld_tnsr_b((int5){0, m, cur_tcur, cur_slot, 0}, in3);
                } else {
                    const int r_gp = cur_roff + (gp - cur_pos0);
                    const float64 xsc_gp = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r_gp, 0, 0, 0, 0}, in_xsc));
                    kb = dfp8_rescale_bf128(v_bf16_ld_tnsr_b((int5){512, r_gp, 0, 0, 0}, in0), kws0, kws1, xsc_gp);
                }
                v_bf16_st_tnsr((int5){0, m, tail_dst, cur_slot, 0}, out2, kb);
            }
        }
    }
}
#endif

// =====================================================================================================
// KERNEL 5: qwen4_fp8_gdn_dec_2h.o — ZERO-SPILL 2-Pass (VLM S + Register P/U) Full-float128 GDN Decode!
//   - flags bit 6 (64): 0 = single-kernel grid=32*B (full dk=0..127 -> writes out_bf16 directly!)
//                       1 = split-dk grid=64*B (dk_h in {0,1} -> commit_only is 1-kernel; K>0 writes out_pu SRAM!)
//   - Pass 1: streams s_pool_in (SW_L0CS) 4 rows (s0..s3 = 8 VRFs -> 0 spills!) -> WY_UPD -> s_pool_out + VLM S!
//   - Pass 2: OUTER k+=2, INNER h16: p0,u0,p1,u1 stay 100% in 8 VRFs -> 20 VRFs total -> 0 spills, 128 FMA/cyc!
// =====================================================================================================
#if (Q4_DFP8_KERNEL == 5)

// Compact 56 KiB VLM (224 vecs <= 320 vecs Large-VLM -> 24 KiB headroom, ZERO stack arrays, ZERO spills!):
// Processes S in two 64-row chunks (h16=0..7, then h16=8..15) for !split_dk, or 1 chunk (dk_h) for split_dk!
__local__ float64 df5_s_lo[64];    // 16 KiB
__local__ float64 df5_s_hi[64];    // 16 KiB
__local__ float64 df5_q[16];       //  4 KiB (0..7 lo, 8..15 hi)
__local__ float64 df5_k[16];       //  4 KiB (0..7 lo, 8..15 hi)
__local__ float64 df5_d_lo[8];     //  2 KiB
__local__ float64 df5_d_hi[8];     //  2 KiB
__local__ float64 df5_ki[16];      //  4 KiB
__local__ float64 df5_p_lo[8];     //  2 KiB
__local__ float64 df5_p_hi[8];     //  2 KiB
__local__ float64 df5_u_lo[8];     //  2 KiB
__local__ float64 df5_u_hi[8];     //  2 KiB
// Total VLM = 56 KiB!

static inline float64 df5_exp_f32(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 87.0f), -87.0f);
    const float64 t  = v_f32_mac_b(xc, 1.4426950408889634f, (float64)127.0f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 r = p * as_float64(n << 23);
    return v_f32_sel_less_f32_b(x, -87.0f, 0.0f, r);
}

static inline float64 df5_rsqrt(float64 x) {
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(x) >> 1));
    const float64 hx = x * -0.5f;
    y = y * v_f32_mac_b(hx, y * y, (float64)1.5f);
    return y * v_f32_mac_b(hx, y * y, (float64)1.5f);
}

static inline float64 df5_rep_src_h16(float64 src, int h16) {
    const int d2 = (h16 >> 1) & 3;
    float64 g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src, d2 == 0, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, d2 == 1, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, d2 == 2, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, d2 == 3, 0);
    return v_f32_mov_group_b(g, DM_ALL_MASK, DM_SWAP_GRP, g, h16 & 1, 0);
}

static inline float128 df5_sigmoid_x2(float128 x) {
    const float64 k_nle = -1.4426950408889634f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(x.v1, -87.0f), 87.0f), v_f32_min_b(v_f32_max_b(x.v2, -87.0f), 87.0f)};
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f  = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, (float64)0.0096181291f, 0.0555041087f, (float64)0.0096181291f, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)), as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

#define DF5_RSQRT2(X0, X1, Y0, Y1) do {                                                             \
    const float64 hx0_ = (X0) * -0.5f, hx1_ = (X1) * -0.5f;                                         \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64((X0)) >> 1));                            \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64((X1)) >> 1));                            \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                        \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                        \
    (Y0) = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                       \
    (Y1) = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                       \
} while (0)

#define DF5_ROW_SUM1(V0, M4, M2, M1) do {                                                           \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                   \
} while (0)

#define DF5_ROW_SUM2(V0, V1, M4, M2, M1) do {                                                       \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
} while (0)

#define DF5_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));     \
} while (0)

#define DF5_WY_UPD_4_X2(SA, SB, SC, SD, D0, D1, D2, D3) do {                                        \
    tk0 = v_f32_shuffle_b(kj_grp, (uchar256)(D0), 0, tk0); tk1 = v_f32_shuffle_b(kj_grp, (uchar256)(D1), 0, tk1); \
    tq0 = v_f32_shuffle_b(kj_grp, (uchar256)(D2), 0, tq0); tq1 = v_f32_shuffle_b(kj_grp, (uchar256)(D3), 0, tq1); \
    (SA) = v_f32_mac_x2_b(dj, tk0, tk0, (SA), 0); (SB) = v_f32_mac_x2_b(dj, tk1, tk1, (SB), 0);     \
    (SC) = v_f32_mac_x2_b(dj, tq0, tq0, (SC), 0); (SD) = v_f32_mac_x2_b(dj, tq1, tq1, (SD), 0);     \
} while (0)

#define DF5_PROJ_VLM_ROW(R_IDX, SH_IDX) do {                                                        \
    const float128 sv_ = {df5_s_lo[(R_IDX)], df5_s_hi[(R_IDX)]};                                    \
    const uchar256 shm_ = (uchar256)(SH_IDX);                                                       \
    tk0 = v_f32_shuffle_b(kr0, shm_, 0, tk0); tq0 = v_f32_shuffle_b(qr0, shm_, 0, tq0);             \
    tk1 = v_f32_shuffle_b(kr1, shm_, 0, tk1); tq1 = v_f32_shuffle_b(qr1, shm_, 0, tq1);             \
    p0 = v_f32_mac_x2_b(sv_, tk0, tk0, p0, 0); u0 = v_f32_mac_x2_b(sv_, tq0, tq0, u0, 0);           \
    p1 = v_f32_mac_x2_b(sv_, tk1, tk1, p1, 0); u1 = v_f32_mac_x2_b(sv_, tq1, tq1, u1, 0);           \
} while (0)

void main(tensor qkv_in,       // 0: [8192, R_pad] BF16
          tensor z_in,         // 1: [4096, R_pad] BF16
          tensor g_in,         // 2: [32, R_pad] F32
          tensor beta_in,      // 3: [32, R_pad] F32
          tensor norm_w,       // 4: [128] F32
          tensor s_pool_in,    // 5: [128, 128, 32, max_slots] F32
          tensor s_pool_out,   // 6: [128, 128, 32, max_slots] F32
          tensor out_bf16,     // 7: [4096, R_pad] BF16 (when !split_dk) OR out_pu[128, 16, 2, 32] F32 (when split_dk!)
          tensor log_pool_in,  // 8: [128, 65, 8, 2, max_slots] F32
          tensor log_pool_out, // 9: [128, 65, 8, 2, max_slots] F32
          tensor slot_meta,    // 10: [4, B] I32
          tensor in_xsc,       // 11: [R_pad] F32
          tensor in_z_ws,      // 12: [4096] F32
          float l2_eps, float norm_eps, int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    (void)B_srf;
    const int global_reset  = flags & 1;
    const int snap_mode     = (flags >> 1) & 3;
    const int use_silu_gate = (flags >> 3) & 1;
    const int commit_only   = (flags >> 4) & 1;
    const int split_dk      = (flags >> 6) & 1;
    const int K = commit_only ? 0 : ((K_srf > 0) ? K_srf : 1);

    const float q_scale = 0.08838834764831845f;
    const float inv_128 = 1.0f / 128.0f;
    const float64 z0    = 0.0f;
    const float128 z128 = {0.0f, 0.0f};

    const uint64 l8   = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const float128 nw = {v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w), v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)};

#pragma loop_unroll(1)
    for (int item = start[1]; item < end[1]; ++item) {
        const int b    = split_dk ? (item >> 6) : (item >> 5);
        const int h    = split_dk ? ((item >> 1) & 31) : (item & 31);
        const int dk_h = split_dk ? (item & 1) : 0;

        const int slot      = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, slot_meta));
        const int pending_a = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, slot_meta));
        const int log_cur   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, b, 0, 0, 0}, slot_meta)) & 1;
        const int flags_b   = s_i32_ld_g((__global__ int*)gen_addr((int5){3, b, 0, 0, 0}, slot_meta));
        const int reset_b   = global_reset | (flags_b & 1);
        const int do_ld     = !reset_b;
        const int log_nxt   = log_cur ^ 1;
        if (commit_only && pending_a <= 0 && !reset_b) continue;

        const int h_kv   = h >> 1;
        const int q_col  = h_kv << 7;
        const int k_col  = 2048 + q_col;
        const int v_col  = 4096 + (h << 7);
        const int z_col  = h << 7;
        const int r_base = b * K;
        float64 tk0 = z0, tk1 = z0, tq0 = z0, tq1 = z0;

#pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float128 qf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, r, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
            const float128 kf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, r, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
            float64 sq_q = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            float64 sq_k = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            DF5_ROW_SUM2(sq_q, sq_k, m4, m2, m1);
            float64 rq, rk;
            DF5_RSQRT2(sq_q + l2_eps, sq_k + l2_eps, rq, rk);
            const float64 rqs = rq * q_scale;
            df5_q[k] = qf.v1 * rqs; df5_q[8 + k] = qf.v2 * rqs;
            df5_k[k] = kf.v1 * rk;  df5_k[8 + k] = kf.v2 * rk;
        }

        float64 D_tot = 1.0f;
        if (pending_a > 0) {
            float64 suf = 1.0f;
#pragma loop_unroll(1)
            for (int j = pending_a - 1; j >= 0; --j) {
                const float128 d_raw = {v_f32_ld_tnsr_b((int5){0,  h, j, log_cur, slot}, log_pool_in, SW_L0CS),
                                        v_f32_ld_tnsr_b((int5){64, h, j, log_cur, slot}, log_pool_in, SW_L0CS)};
                const float128 d_sc = v_f32_mul_x2_b(d_raw, suf, suf);
                df5_d_lo[j] = d_sc.v1; df5_d_hi[j] = d_sc.v2;
                df5_ki[j]     = v_f32_ld_tnsr_b((int5){0,  32 + h, j, log_cur, slot}, log_pool_in, SW_L0CS);
                df5_ki[8 + j] = v_f32_ld_tnsr_b((int5){64, 32 + h, j, log_cur, slot}, log_pool_in, SW_L0CS);
                const float gj_s = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 64, j, log_cur, slot}, log_pool_in));
                suf = suf * df5_exp_f32((float64)gj_s);
            }
            D_tot = suf;
        }

        const int commit_sa_now = (snap_mode != 0 || commit_only) && ((pending_a > 0) || reset_b);
        const int c_beg = split_dk ? dk_h : 0;
        const int c_end = split_dk ? (dk_h + 1) : 2;

        // Chunked 64-row 2-Pass (Pass 1: 4-row WY_UPD -> VLM S[0..63]; Pass 2: OUTER k+=2, INNER 64-row S -> P/U in 8 VRFs!)
#pragma loop_unroll(1)
        for (int ch = c_beg; ch < c_end; ++ch) {
            const int ch_h16_beg = ch << 3;
            const int ch_h16_end = ch_h16_beg + 8;
            const int h_off      = (ch != 0) ? 8 : 0;

            // PASS 1: Stream 64 rows of s_pool_in 8 rows at a time (s0..s7 = 16 VRFs + 7 = 23 <= 32 VRFs -> 0 spills, 2x fewer dj/rep!)
#pragma loop_unroll(1)
            for (int h16 = ch_h16_beg; h16 < ch_h16_end; ++h16) {
                const int kb  = h16 << 3;
                const int lkb = (h16 & 7) << 3;
                float128 s0 = {v_f32_ld_tnsr_b((int5){0, kb+0, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+0, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                float128 s1 = {v_f32_ld_tnsr_b((int5){0, kb+1, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+1, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                float128 s2 = {v_f32_ld_tnsr_b((int5){0, kb+2, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+2, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                float128 s3 = {v_f32_ld_tnsr_b((int5){0, kb+3, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+3, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                float128 s4 = {v_f32_ld_tnsr_b((int5){0, kb+4, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+4, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                float128 s5 = {v_f32_ld_tnsr_b((int5){0, kb+5, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+5, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                float128 s6 = {v_f32_ld_tnsr_b((int5){0, kb+6, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+6, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                float128 s7 = {v_f32_ld_tnsr_b((int5){0, kb+7, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                               v_f32_ld_tnsr_b((int5){64,kb+7, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                if (pending_a > 0) {
                    s0 = v_f32_mul_x2_b(s0, D_tot, D_tot); s1 = v_f32_mul_x2_b(s1, D_tot, D_tot);
                    s2 = v_f32_mul_x2_b(s2, D_tot, D_tot); s3 = v_f32_mul_x2_b(s3, D_tot, D_tot);
                    s4 = v_f32_mul_x2_b(s4, D_tot, D_tot); s5 = v_f32_mul_x2_b(s5, D_tot, D_tot);
                    s6 = v_f32_mul_x2_b(s6, D_tot, D_tot); s7 = v_f32_mul_x2_b(s7, D_tot, D_tot);
#pragma loop_unroll(1)
                    for (int j = 0; j < pending_a; ++j) {
                        const float128 dj = {df5_d_lo[j], df5_d_hi[j]};
                        const float64 kj_grp = df5_rep_src_h16(df5_ki[h_off + j], h16);
                        DF5_WY_UPD_4_X2(s0, s1, s2, s3, 128, 129, 130, 131);
                        DF5_WY_UPD_4_X2(s4, s5, s6, s7, 132, 133, 134, 135);
                    }
                }
                if (commit_sa_now) {
                    v_f32_st_tnsr((int5){0, kb+0, h, slot, 0}, s_pool_out, s0.v1); v_f32_st_tnsr((int5){64, kb+0, h, slot, 0}, s_pool_out, s0.v2);
                    v_f32_st_tnsr((int5){0, kb+1, h, slot, 0}, s_pool_out, s1.v1); v_f32_st_tnsr((int5){64, kb+1, h, slot, 0}, s_pool_out, s1.v2);
                    v_f32_st_tnsr((int5){0, kb+2, h, slot, 0}, s_pool_out, s2.v1); v_f32_st_tnsr((int5){64, kb+2, h, slot, 0}, s_pool_out, s2.v2);
                    v_f32_st_tnsr((int5){0, kb+3, h, slot, 0}, s_pool_out, s3.v1); v_f32_st_tnsr((int5){64, kb+3, h, slot, 0}, s_pool_out, s3.v2);
                    v_f32_st_tnsr((int5){0, kb+4, h, slot, 0}, s_pool_out, s4.v1); v_f32_st_tnsr((int5){64, kb+4, h, slot, 0}, s_pool_out, s4.v2);
                    v_f32_st_tnsr((int5){0, kb+5, h, slot, 0}, s_pool_out, s5.v1); v_f32_st_tnsr((int5){64, kb+5, h, slot, 0}, s_pool_out, s5.v2);
                    v_f32_st_tnsr((int5){0, kb+6, h, slot, 0}, s_pool_out, s6.v1); v_f32_st_tnsr((int5){64, kb+6, h, slot, 0}, s_pool_out, s6.v2);
                    v_f32_st_tnsr((int5){0, kb+7, h, slot, 0}, s_pool_out, s7.v1); v_f32_st_tnsr((int5){64, kb+7, h, slot, 0}, s_pool_out, s7.v2);
                }
                if (!commit_only) {
                    df5_s_lo[lkb + 0] = s0.v1; df5_s_hi[lkb + 0] = s0.v2;
                    df5_s_lo[lkb + 1] = s1.v1; df5_s_hi[lkb + 1] = s1.v2;
                    df5_s_lo[lkb + 2] = s2.v1; df5_s_hi[lkb + 2] = s2.v2;
                    df5_s_lo[lkb + 3] = s3.v1; df5_s_hi[lkb + 3] = s3.v2;
                    df5_s_lo[lkb + 4] = s4.v1; df5_s_hi[lkb + 4] = s4.v2;
                    df5_s_lo[lkb + 5] = s5.v1; df5_s_hi[lkb + 5] = s5.v2;
                    df5_s_lo[lkb + 6] = s6.v1; df5_s_hi[lkb + 6] = s6.v2;
                    df5_s_lo[lkb + 7] = s7.v1; df5_s_hi[lkb + 7] = s7.v2;
                }
            }
            if (commit_only) continue;

            // PASS 2: OUTER k+=2, INNER 8 x h16 (64 rows in VLM) -> p0,u0,p1,u1 stay 100% in 8 VRFs! 128 FMA/cyc!
#pragma loop_unroll(1)
            for (int k = 0; k < K; k += 2) {
                const int k1 = (k + 1 < K) ? (k + 1) : k;
                float128 p0, u0, p1, u1;
                if (split_dk || ch == 0) {
                    p0 = z128; u0 = z128; p1 = z128; u1 = z128;
                } else {
                    p0 = (float128){df5_p_lo[k],  df5_p_hi[k]};
                    u0 = (float128){df5_u_lo[k],  df5_u_hi[k]};
                    p1 = (float128){df5_p_lo[k1], df5_p_hi[k1]};
                    u1 = (float128){df5_u_lo[k1], df5_u_hi[k1]};
                }
#pragma loop_unroll(1)
                for (int h16 = ch_h16_beg; h16 < ch_h16_end; ++h16) {
                    const int lkb = (h16 & 7) << 3;
                    const float64 kr0 = df5_rep_src_h16(df5_k[h_off + k],  h16);
                    const float64 qr0 = df5_rep_src_h16(df5_q[h_off + k],  h16);
                    const float64 kr1 = df5_rep_src_h16(df5_k[h_off + k1], h16);
                    const float64 qr1 = df5_rep_src_h16(df5_q[h_off + k1], h16);
                    DF5_PROJ_VLM_ROW(lkb + 0, 128); DF5_PROJ_VLM_ROW(lkb + 1, 129);
                    DF5_PROJ_VLM_ROW(lkb + 2, 130); DF5_PROJ_VLM_ROW(lkb + 3, 131);
                    DF5_PROJ_VLM_ROW(lkb + 4, 132); DF5_PROJ_VLM_ROW(lkb + 5, 133);
                    DF5_PROJ_VLM_ROW(lkb + 6, 134); DF5_PROJ_VLM_ROW(lkb + 7, 135);
                }
                if (split_dk) {
                    v_f32_st_tnsr((int5){0,  k,      dk_h, h, b}, out_bf16, p0.v1);
                    v_f32_st_tnsr((int5){64, k,      dk_h, h, b}, out_bf16, p0.v2);
                    v_f32_st_tnsr((int5){0,  8 + k,  dk_h, h, b}, out_bf16, u0.v1);
                    v_f32_st_tnsr((int5){64, 8 + k,  dk_h, h, b}, out_bf16, u0.v2);
                    if (k + 1 < K) {
                        v_f32_st_tnsr((int5){0,  k1,     dk_h, h, b}, out_bf16, p1.v1);
                        v_f32_st_tnsr((int5){64, k1,     dk_h, h, b}, out_bf16, p1.v2);
                        v_f32_st_tnsr((int5){0,  8 + k1, dk_h, h, b}, out_bf16, u1.v1);
                        v_f32_st_tnsr((int5){64, 8 + k1, dk_h, h, b}, out_bf16, u1.v2);
                    }
                } else {
                    df5_p_lo[k] = p0.v1; df5_p_hi[k] = p0.v2;
                    df5_u_lo[k] = u0.v1; df5_u_hi[k] = u0.v2;
                    if (k + 1 < K) {
                        df5_p_lo[k1] = p1.v1; df5_p_hi[k1] = p1.v2;
                        df5_u_lo[k1] = u1.v1; df5_u_hi[k1] = u1.v2;
                    }
                }
            }
        }
        if (commit_only || split_dk) continue;

        float64 D_r = 1.0f;
#pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float64 kr_lo = df5_k[k], kr_hi = df5_k[8 + k], qr_lo = df5_q[k], qr_hi = df5_q[8 + k];
            float128 vp    = v_f32_mul_x2_b((float128){df5_p_lo[k], df5_p_hi[k]}, D_r, D_r);
            float128 o_pre = v_f32_mul_x2_b((float128){df5_u_lo[k], df5_u_hi[k]}, D_r, D_r);
#pragma loop_unroll(1)
            for (int j = 0; j < k; j += 2) {
                const int has1 = (j + 1 < k), j1 = has1 ? (j + 1) : j;
                const float64 kj0_lo = df5_k[j], kj0_hi = df5_k[8 + j], kj1_lo = df5_k[j1], kj1_hi = df5_k[8 + j1];
                float64 kk0 = v_f32_mac_b(kr_lo, kj0_lo, kr_hi * kj0_hi);
                float64 qk0 = v_f32_mac_b(qr_lo, kj0_lo, qr_hi * kj0_hi);
                float64 kk1 = v_f32_mac_b(kr_lo, kj1_lo, kr_hi * kj1_hi);
                float64 qk1 = v_f32_mac_b(qr_lo, kj1_lo, qr_hi * kj1_hi);
                DF5_ROW_SUM4(kk0, qk0, kk1, qk1, m4, m2, m1);
                kk1 = v_f32_mov_b(z0, 0, kk1, !has1, 0);
                qk1 = v_f32_mov_b(z0, 0, qk1, !has1, 0);
                const float128 dj0 = {df5_d_lo[j], df5_d_hi[j]}, dj1 = {df5_d_lo[j1], df5_d_hi[j1]};
                vp = v_f32_mac_x2_b(dj0, kk0, kk0, vp, 0); o_pre = v_f32_mac_x2_b(dj0, qk0, qk0, o_pre, 0);
                vp = v_f32_mac_x2_b(dj1, kk1, kk1, vp, 0); o_pre = v_f32_mac_x2_b(dj1, qk1, qk1, o_pre, 0);
            }
            const float128 v_cur = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
            const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, g_in));
            const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, beta_in));
            const float64 dec_r  = df5_exp_f32((float64)g_cur);
            float64 qk_rr = v_f32_mac_b(qr_lo, kr_lo, qr_hi * kr_hi);
            DF5_ROW_SUM1(qk_rr, m4, m2, m1);
            const float64 beta_v = (float64)beta_cur;
            const float128 delta = v_f32_mul_x2_b(v_f32_madd_x2_b(vp, -dec_r, v_cur, -dec_r, 0), beta_v, beta_v);
            const float128 o     = v_f32_mac_x2_b(delta, qk_rr, qk_rr, v_f32_mul_x2_b(o_pre, dec_r, dec_r), 0);
            df5_q[k] = o.v1; df5_q[8 + k] = o.v2;
            if (snap_mode == 2) {
                v_f32_st_tnsr((int5){0,  h,      k, log_nxt, slot}, log_pool_out, delta.v1);
                v_f32_st_tnsr((int5){64, h,      k, log_nxt, slot}, log_pool_out, delta.v2);
                v_f32_st_tnsr((int5){0,  32 + h, k, log_nxt, slot}, log_pool_out, kr_lo);
                v_f32_st_tnsr((int5){64, 32 + h, k, log_nxt, slot}, log_pool_out, kr_hi);
                s_f32_st_g((__global__ float*)gen_addr((int5){h, 64, k, log_nxt, slot}, log_pool_out), g_cur);
            }
#pragma loop_unroll(1)
            for (int j = 0; j < k; ++j) {
                const float128 dj = v_f32_mul_x2_b((float128){df5_d_lo[j], df5_d_hi[j]}, dec_r, dec_r);
                df5_d_lo[j] = dj.v1; df5_d_hi[j] = dj.v2;
            }
            df5_d_lo[k] = delta.v1; df5_d_hi[k] = delta.v2;
            D_r = D_r * dec_r;
        }

        // If snap_mode == 0 (non-speculative K==1 decode), update s_pool_out in-place with final state!
        if (snap_mode == 0) {
            const float128 d0 = {df5_d_lo[0], df5_d_hi[0]};
            const float64 k0_lo = df5_k[0], k0_hi = df5_k[8];
#pragma loop_unroll(1)
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 k0_grp = df5_rep_src_h16((h16 >= 8) ? k0_hi : k0_lo, h16);
#pragma loop_unroll(1)
                for (int sub4 = 0; sub4 < 2; ++sub4) {
                    const int kb = (h16 << 3) + (sub4 << 2);
                    float128 s0 = {v_f32_ld_tnsr_b((int5){0, kb+0, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                                   v_f32_ld_tnsr_b((int5){64,kb+0, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                    float128 s1 = {v_f32_ld_tnsr_b((int5){0, kb+1, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                                   v_f32_ld_tnsr_b((int5){64,kb+1, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                    float128 s2 = {v_f32_ld_tnsr_b((int5){0, kb+2, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                                   v_f32_ld_tnsr_b((int5){64,kb+2, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                    float128 s3 = {v_f32_ld_tnsr_b((int5){0, kb+3, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0),
                                   v_f32_ld_tnsr_b((int5){64,kb+3, h, slot, 0}, s_pool_in, SW_L0CS, z0, do_ld, 0)};
                    s0 = v_f32_mul_x2_b(s0, D_r, D_r); s1 = v_f32_mul_x2_b(s1, D_r, D_r);
                    s2 = v_f32_mul_x2_b(s2, D_r, D_r); s3 = v_f32_mul_x2_b(s3, D_r, D_r);
                    const int d_base = 128 + (sub4 << 2);
                    const float128 dj = d0;
                    const float64 kj_grp = k0_grp;
                    DF5_WY_UPD_4_X2(s0, s1, s2, s3, d_base + 0, d_base + 1, d_base + 2, d_base + 3);
                    v_f32_st_tnsr((int5){0, kb+0, h, slot, 0}, s_pool_out, s0.v1); v_f32_st_tnsr((int5){64, kb+0, h, slot, 0}, s_pool_out, s0.v2);
                    v_f32_st_tnsr((int5){0, kb+1, h, slot, 0}, s_pool_out, s1.v1); v_f32_st_tnsr((int5){64, kb+1, h, slot, 0}, s_pool_out, s1.v2);
                    v_f32_st_tnsr((int5){0, kb+2, h, slot, 0}, s_pool_out, s2.v1); v_f32_st_tnsr((int5){64, kb+2, h, slot, 0}, s_pool_out, s2.v2);
                    v_f32_st_tnsr((int5){0, kb+3, h, slot, 0}, s_pool_out, s3.v1); v_f32_st_tnsr((int5){64, kb+3, h, slot, 0}, s_pool_out, s3.v2);
                }
            }
        }

        const float64 zws0 = v_f32_ld_tnsr_b((int5){z_col +  0, 0, 0, 0, 0}, in_z_ws, SW_L0CS);
        const float64 zws1 = v_f32_ld_tnsr_b((int5){z_col + 64, 0, 0, 0, 0}, in_z_ws, SW_L0CS);
#pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float128 o = {df5_q[k], df5_q[8 + k]};
            float64 sum_sq_o = v_f32_mac_b(o.v1, o.v1, o.v2 * o.v2);
            DF5_ROW_SUM1(sum_sq_o, m4, m2, m1);
            const float64 rrms_o = df5_rsqrt(sum_sq_o * inv_128 + norm_eps);
            const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_xsc));
            const bfloat128 zb = dfp8_rescale_bf128(v_bf16_ld_tnsr_b((int5){z_col, r, 0, 0, 0}, z_in, SW_L0CS), zws0, zws1, xsc);
            const float128 zf = convert_bfloat128_to_float128(zb, SW_LINEAR);
            float128 g_act = df5_sigmoid_x2(zf);
            const float128 g_silu = v_f32_mul_x2_b(g_act, zf.v1, zf.v2);
            g_act.v1 = v_f32_mov_b(g_silu.v1, 0, g_act.v1, use_silu_gate, 0);
            g_act.v2 = v_f32_mov_b(g_silu.v2, 0, g_act.v2, use_silu_gate, 0);
            const float128 y = v_f32_mul_x2_b(v_f32_mul_x2_b(v_f32_mul_x2_b(o, rrms_o, rrms_o), nw.v1, nw.v2), g_act.v1, g_act.v2);
            v_bf16_st_tnsr((int5){z_col, r, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128(y, SW_LINEAR));
        }
    }
}
#endif

// =====================================================================================================
// KERNEL 6: qwen4_fp8_gdn_out_nq.o — Fused GDN Out RMSNorm + Rescaled z-Gate + Per-Row FP8 Quant!
//   Replaces the final stage of gdn_dec + standalone fp8_row_quant(4096) in ONE kernel (0 extra barriers!)
//   Grid = R_pad (1 TPC per token row -> 32 heads x 128 = 4096 -> emits out_f8[4096, R] + out_sc[R]!)
// =====================================================================================================
#if (Q4_DFP8_KERNEL == 6)

__local__ bfloat128 df6_bf[32];  // 8 KiB VLM: 32 heads x 128 BF16

static inline float64 df6_rsqrt(float64 x) {
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(x) >> 1));
    const float64 hx = x * -0.5f;
    y = y * v_f32_mac_b(hx, y * y, (float64)1.5f);
    return y * v_f32_mac_b(hx, y * y, (float64)1.5f);
}

static inline float64 df6_max64(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c4, 0, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c2, 0, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c1, 0, 0));
    return v;
}

static inline minifloat256 df6_pack_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline float128 df6_sigmoid_x2(float128 x) {
    const float64 k_nle = -1.4426950408889634f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(x.v1, -87.0f), 87.0f), v_f32_min_b(v_f32_max_b(x.v2, -87.0f), 87.0f)};
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f  = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, (float64)0.0096181291f, 0.0555041087f, (float64)0.0096181291f, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)), as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

#define DF6_ROW_SUM1(V0, M4, M2, M1) do {                                                           \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                   \
} while (0)

void main(tensor in_o_f32,  // 0: [128, 32, R_pad] F32 (SRAM)
          tensor z_in,      // 1: [4096, R_pad] BF16 (SRAM)
          tensor norm_w,    // 2: [128] F32 (HBM)
          tensor in_xsc,    // 3: [R_pad] F32 (SRAM)
          tensor in_z_ws,   // 4: [4096] F32 (HBM, pre-interleaved per 128-col)
          tensor out_f8,    // 5: [4096, R_pad] FP8_143 (SRAM)
          tensor out_sc,    // 6: [R_pad] F32 (SRAM)
          float norm_eps, int R, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int r_end  = (end[1] < R) ? end[1] : R;
    if (start[1] >= r_end) return;
    cache_invalidate(SW_D);

    const int use_silu_gate = flags & 1;
    const float inv_128     = 1.0f / 128.0f;
    const uint64 l8         = read_lane_id_4b_b() & 7u;
    const uint64 c4_u       = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u       = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u       = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4       = *((const uchar256*)&c4_u);
    const uchar256 m2       = *((const uchar256*)&c2_u);
    const uchar256 m1       = *((const uchar256*)&c1_u);

    const float128 nw = {v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w), v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)};

#pragma loop_unroll(1)
    for (int r = start[1]; r < r_end; ++r) {
        const float64 xsc = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in_xsc));
        bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
#pragma loop_unroll(1)
        for (int h = 0; h < 32; ++h) {
            const int z_col = h << 7;
            const float128 o = {
                v_f32_ld_tnsr_b((int5){0,  h, r, 0, 0}, in_o_f32, SW_L0CS),
                v_f32_ld_tnsr_b((int5){64, h, r, 0, 0}, in_o_f32, SW_L0CS)
            };
            const float64 zws0 = v_f32_ld_tnsr_b((int5){z_col +  0, 0, 0, 0, 0}, in_z_ws, SW_L0CS);
            const float64 zws1 = v_f32_ld_tnsr_b((int5){z_col + 64, 0, 0, 0, 0}, in_z_ws, SW_L0CS);
            const bfloat128 zb = dfp8_rescale_bf128(v_bf16_ld_tnsr_b((int5){z_col, r, 0, 0, 0}, z_in, SW_L0CS), zws0, zws1, xsc);
            float64 sum_sq_o = v_f32_mac_b(o.v1, o.v1, o.v2 * o.v2);
            DF6_ROW_SUM1(sum_sq_o, m4, m2, m1);
            const float64 rrms_o = df6_rsqrt(sum_sq_o * inv_128 + norm_eps);
            const float128 zf = convert_bfloat128_to_float128(zb, SW_LINEAR);
            float128 g_act = df6_sigmoid_x2(zf);
            const float128 g_silu = v_f32_mul_x2_b(g_act, zf.v1, zf.v2);
            g_act.v1 = v_f32_mov_b(g_silu.v1, 0, g_act.v1, use_silu_gate, 0);
            g_act.v2 = v_f32_mov_b(g_silu.v2, 0, g_act.v2, use_silu_gate, 0);
            const float128 y = v_f32_mul_x2_b(v_f32_mul_x2_b(v_f32_mul_x2_b(o, rrms_o, rrms_o), nw.v1, nw.v2), g_act.v1, g_act.v2);
            const bfloat128 yb = convert_float128_to_bfloat128(y, SW_LINEAR);
            df6_bf[h] = yb;
            if (h & 1) mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(yb));
            else       mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(yb));
        }
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64  = df6_max64(v_f32_max_b(mxf.v1, mxf.v2), m4, m2, m1);
        const float64 sc_v  = (mx64 + 1e-8f) * (1.0f / 240.0f);
        const float64 inv_v = dm_rcp(sc_v);
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_v, inv_v});
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_sc, sc_v, 0, 0);
#pragma loop_unroll(1)
        for (int p = 0; p < 16; ++p) {
            const bfloat128 sa = df6_bf[p * 2 + 0] * inv_b;
            const bfloat128 sb = df6_bf[p * 2 + 1] * inv_b;
            v_f8_st_tnsr((int5){p << 8, r, 0, 0, 0}, out_f8, df6_pack_pair256(sa, sb));
        }
    }
}
#endif

// =====================================================================================================
// KERNEL 7: qwen4_fp8_gdn_s2.o — Stage-2 GDN Split-dk Reduction + K-Token Recurrence -> out_o_f32!
//   Pairs with gdn_dec_2h (split_dk=1, grid=64) and gdn_out_nq (grid=R_pad, fused norm+gate+FP8 quant)!
//   Tiny (<8 KiB .text, ZERO S-matrix traffic, 100% SRAM inputs -> ~5-6 us!)
// =====================================================================================================
#if (Q4_DFP8_KERNEL == 7)

__local__ float64 df7_q[16];     // 4 KiB
__local__ float64 df7_k[16];     // 4 KiB
__local__ float64 df7_d_lo[8];   // 2 KiB
__local__ float64 df7_d_hi[8];   // 2 KiB

static inline float64 df7_exp_f32(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 87.0f), -87.0f);
    const float64 t  = v_f32_mac_b(xc, 1.4426950408889634f, (float64)127.0f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 r = p * as_float64(n << 23);
    return v_f32_sel_less_f32_b(x, -87.0f, 0.0f, r);
}

#define DF7_RSQRT2(X0, X1, Y0, Y1) do {                                                             \
    const float64 hx0_ = (X0) * -0.5f, hx1_ = (X1) * -0.5f;                                         \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64((X0)) >> 1));                            \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64((X1)) >> 1));                            \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                        \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                        \
    (Y0) = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                       \
    (Y1) = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                       \
} while (0)

#define DF7_ROW_SUM1(V0, M4, M2, M1) do {                                                           \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                   \
} while (0)

#define DF7_ROW_SUM2(V0, V1, M4, M2, M1) do {                                                       \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
} while (0)

#define DF7_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));     \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0)); (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));     \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2)); (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));     \
} while (0)

void main(tensor qkv_in,       // 0: [8192, R_pad] BF16 (SRAM)
          tensor g_in,         // 1: [32, R_pad] F32 (SRAM)
          tensor beta_in,      // 2: [32, R_pad] F32 (SRAM)
          tensor in_pu,        // 3: [128, 16, 2, 32, B] F32 (SRAM)
          tensor out_o_f32,    // 4: [128, 32, R_pad] F32 (SRAM)
          tensor log_pool_out, // 5: [128, 65, 8, 2, max_slots] F32 (HBM)
          tensor slot_meta,    // 6: [4, B] I32 (HBM)
          float l2_eps, int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    (void)B_srf;
    const int snap_mode = (flags >> 1) & 3;
    const int K = (K_srf > 0) ? K_srf : 1;
    const float q_scale = 0.08838834764831845f;
    const float64 z0    = 0.0f;

    const uint64 l8   = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

#pragma loop_unroll(1)
    for (int item = start[1]; item < end[1]; ++item) {
        const int b = item >> 5;
        const int h = item & 31;
        const int slot    = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, slot_meta));
        const int log_cur = s_i32_ld_g((__global__ int*)gen_addr((int5){2, b, 0, 0, 0}, slot_meta)) & 1;
        const int log_nxt = log_cur ^ 1;

        const int h_kv   = h >> 1;
        const int q_col  = h_kv << 7;
        const int k_col  = 2048 + q_col;
        const int v_col  = 4096 + (h << 7);
        const int r_base = b * K;

#pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float128 qf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, r, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
            const float128 kf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, r, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
            float64 sq_q = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            float64 sq_k = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            DF7_ROW_SUM2(sq_q, sq_k, m4, m2, m1);
            float64 rq, rk;
            DF7_RSQRT2(sq_q + l2_eps, sq_k + l2_eps, rq, rk);
            const float64 rqs = rq * q_scale;
            df7_q[k] = qf.v1 * rqs; df7_q[8 + k] = qf.v2 * rqs;
            df7_k[k] = kf.v1 * rk;  df7_k[8 + k] = kf.v2 * rk;
        }

        float64 D_r = 1.0f;
#pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float64 kr_lo = df7_k[k], kr_hi = df7_k[8 + k], qr_lo = df7_q[k], qr_hi = df7_q[8 + k];
            const float128 p_sum = {
                v_f32_ld_tnsr_b((int5){0,  k,     0, h, b}, in_pu, SW_L0CS) + v_f32_ld_tnsr_b((int5){0,  k,     1, h, b}, in_pu, SW_L0CS),
                v_f32_ld_tnsr_b((int5){64, k,     0, h, b}, in_pu, SW_L0CS) + v_f32_ld_tnsr_b((int5){64, k,     1, h, b}, in_pu, SW_L0CS)
            };
            const float128 u_sum = {
                v_f32_ld_tnsr_b((int5){0,  8 + k, 0, h, b}, in_pu, SW_L0CS) + v_f32_ld_tnsr_b((int5){0,  8 + k, 1, h, b}, in_pu, SW_L0CS),
                v_f32_ld_tnsr_b((int5){64, 8 + k, 0, h, b}, in_pu, SW_L0CS) + v_f32_ld_tnsr_b((int5){64, 8 + k, 1, h, b}, in_pu, SW_L0CS)
            };
            float128 vp    = v_f32_mul_x2_b(p_sum, D_r, D_r);
            float128 o_pre = v_f32_mul_x2_b(u_sum, D_r, D_r);
#pragma loop_unroll(1)
            for (int j = 0; j < k; j += 2) {
                const int has1 = (j + 1 < k), j1 = has1 ? (j + 1) : j;
                const float64 kj0_lo = df7_k[j], kj0_hi = df7_k[8 + j], kj1_lo = df7_k[j1], kj1_hi = df7_k[8 + j1];
                float64 kk0 = v_f32_mac_b(kr_lo, kj0_lo, kr_hi * kj0_hi);
                float64 qk0 = v_f32_mac_b(qr_lo, kj0_lo, qr_hi * kj0_hi);
                float64 kk1 = v_f32_mac_b(kr_lo, kj1_lo, kr_hi * kj1_hi);
                float64 qk1 = v_f32_mac_b(qr_lo, kj1_lo, qr_hi * kj1_hi);
                DF7_ROW_SUM4(kk0, qk0, kk1, qk1, m4, m2, m1);
                kk1 = v_f32_mov_b(z0, 0, kk1, !has1, 0);
                qk1 = v_f32_mov_b(z0, 0, qk1, !has1, 0);
                const float128 dj0 = {df7_d_lo[j], df7_d_hi[j]}, dj1 = {df7_d_lo[j1], df7_d_hi[j1]};
                vp = v_f32_mac_x2_b(dj0, kk0, kk0, vp, 0); o_pre = v_f32_mac_x2_b(dj0, qk0, qk0, o_pre, 0);
                vp = v_f32_mac_x2_b(dj1, kk1, kk1, vp, 0); o_pre = v_f32_mac_x2_b(dj1, qk1, qk1, o_pre, 0);
            }
            const float128 v_cur = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv_in, SW_L0CS), SW_LINEAR);
            const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, g_in));
            const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, beta_in));
            const float64 dec_r  = df7_exp_f32((float64)g_cur);
            float64 qk_rr = v_f32_mac_b(qr_lo, kr_lo, qr_hi * kr_hi);
            DF7_ROW_SUM1(qk_rr, m4, m2, m1);
            const float64 beta_v = (float64)beta_cur;
            const float128 delta = v_f32_mul_x2_b(v_f32_madd_x2_b(vp, -dec_r, v_cur, -dec_r, 0), beta_v, beta_v);
            const float128 o     = v_f32_mac_x2_b(delta, qk_rr, qk_rr, v_f32_mul_x2_b(o_pre, dec_r, dec_r), 0);
            v_f32_st_tnsr((int5){0,  h, r, 0, 0}, out_o_f32, o.v1);
            v_f32_st_tnsr((int5){64, h, r, 0, 0}, out_o_f32, o.v2);
            if (snap_mode == 2) {
                v_f32_st_tnsr((int5){0,  h,      k, log_nxt, slot}, log_pool_out, delta.v1);
                v_f32_st_tnsr((int5){64, h,      k, log_nxt, slot}, log_pool_out, delta.v2);
                v_f32_st_tnsr((int5){0,  32 + h, k, log_nxt, slot}, log_pool_out, kr_lo);
                v_f32_st_tnsr((int5){64, 32 + h, k, log_nxt, slot}, log_pool_out, kr_hi);
            }
#pragma loop_unroll(1)
            for (int j = 0; j < k; ++j) {
                const float128 dj = v_f32_mul_x2_b((float128){df7_d_lo[j], df7_d_hi[j]}, dec_r, dec_r);
                df7_d_lo[j] = dj.v1; df7_d_hi[j] = dj.v2;
            }
            df7_d_lo[k] = delta.v1; df7_d_hi[k] = delta.v2;
            D_r = D_r * dec_r;
        }
        // Single-TPC coalesced vector copy of g_in[0..31, r_base+k] -> log_pool_out[0..31, 64, k, log_nxt, slot]
        // Eliminates 24-TPC scalar HBM false-sharing storm on row 64!
        if (snap_mode == 2 && h == 0) {
#pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                const float64 gv = v_f32_ld_tnsr_partial_b((int5){0, r_base + k, 0, 0, 0}, g_in, 31, 0, 0, z0);
                v_f32_st_tnsr_partial((int5){0, 64, k, log_nxt, slot}, log_pool_out, gv, 31, 0);
            }
        }
    }
}
#endif

// =====================================================================================================
// KERNEL 8: qwen4_fp8_copy_spans256.o — 24-TPC Batched 256-Byte HBM Span Copy (replaces 50+ PDMA calls!)
//   Tensors (3):
//     0 pool_arena : [65536, pool_rows] F32 (256 KiB/row -> covers pool.arena up to 16 GiB; src & dst!)
//     1 p64_arena  : [65536, p64_rows]  F32 (256 KiB/row -> covers p64.hbm_arena read-only src!)
//     2 spans_tab  : [4, max_spans]     I32 (PCIe host RAM: {src_vec256, dst_vec256, prefix_end, src_is_p64})
//   SRFs (2): int n_spans, int total_vecs
// =====================================================================================================
#if (Q4_DFP8_KERNEL == 8)
void main(tensor pool_arena, tensor p64_arena, tensor spans_tab, int n_spans, int total_vecs) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || n_spans <= 0 || total_vecs <= 0) return;
    const int tid = start[1];
    if (tid < 0 || tid >= 24) return;
    cache_invalidate(SW_D);

    const int v_beg = (total_vecs * tid) / 24;
    const int v_end = (total_vecs * (tid + 1)) / 24;
    if (v_beg >= v_end) return;

    int si = 0;
    int prev_end = 0;
#pragma loop_unroll(1)
    for (; si < n_spans; ++si) {
        const int cur_end = s_i32_ld_g((__global__ int*)gen_addr((int5){2, si, 0, 0, 0}, spans_tab));
        if (cur_end > v_beg) break;
        prev_end = cur_end;
    }

    int v = v_beg;
#pragma loop_unroll(1)
    for (; v < v_end && si < n_spans; ++si) {
        const int src0  = s_i32_ld_g((__global__ int*)gen_addr((int5){0, si, 0, 0, 0}, spans_tab));
        const int dst0  = s_i32_ld_g((__global__ int*)gen_addr((int5){1, si, 0, 0, 0}, spans_tab));
        const int s_end = s_i32_ld_g((__global__ int*)gen_addr((int5){2, si, 0, 0, 0}, spans_tab));
        const int is_p  = s_i32_ld_g((__global__ int*)gen_addr((int5){3, si, 0, 0, 0}, spans_tab));
        const int take_end = (s_end < v_end) ? s_end : v_end;
        const int off0 = v - prev_end;
        int sv = src0 + off0;
        int dv = dst0 + off0;
        int rem = take_end - v;
        if (is_p) {
#pragma loop_unroll(1)
            for (int k = 0; k < rem; ++k) {
                const float64 x = v_f32_ld_tnsr_b((int5){(sv & 1023) << 6, sv >> 10, 0, 0, 0}, p64_arena, SW_L0CS);
                v_f32_st_tnsr((int5){(dv & 1023) << 6, dv >> 10, 0, 0, 0}, pool_arena, x);
                ++sv; ++dv;
            }
        } else {
            const int n4 = rem >> 2;
#pragma loop_unroll(1)
            for (int q = 0; q < n4; ++q) {
                const float64 x0 = v_f32_ld_tnsr_b((int5){((sv + 0) & 1023) << 6, (sv + 0) >> 10, 0, 0, 0}, pool_arena, SW_L0CS);
                const float64 x1 = v_f32_ld_tnsr_b((int5){((sv + 1) & 1023) << 6, (sv + 1) >> 10, 0, 0, 0}, pool_arena, SW_L0CS);
                const float64 x2 = v_f32_ld_tnsr_b((int5){((sv + 2) & 1023) << 6, (sv + 2) >> 10, 0, 0, 0}, pool_arena, SW_L0CS);
                const float64 x3 = v_f32_ld_tnsr_b((int5){((sv + 3) & 1023) << 6, (sv + 3) >> 10, 0, 0, 0}, pool_arena, SW_L0CS);
                v_f32_st_tnsr((int5){((dv + 0) & 1023) << 6, (dv + 0) >> 10, 0, 0, 0}, pool_arena, x0);
                v_f32_st_tnsr((int5){((dv + 1) & 1023) << 6, (dv + 1) >> 10, 0, 0, 0}, pool_arena, x1);
                v_f32_st_tnsr((int5){((dv + 2) & 1023) << 6, (dv + 2) >> 10, 0, 0, 0}, pool_arena, x2);
                v_f32_st_tnsr((int5){((dv + 3) & 1023) << 6, (dv + 3) >> 10, 0, 0, 0}, pool_arena, x3);
                sv += 4; dv += 4;
            }
            rem &= 3;
#pragma loop_unroll(1)
            for (int k = 0; k < rem; ++k) {
                const float64 x = v_f32_ld_tnsr_b((int5){(sv & 1023) << 6, sv >> 10, 0, 0, 0}, pool_arena, SW_L0CS);
                v_f32_st_tnsr((int5){(dv & 1023) << 6, dv >> 10, 0, 0, 0}, pool_arena, x);
                ++sv; ++dv;
            }
        }
        v = take_end;
        prev_end = s_end;
    }
}
#endif
