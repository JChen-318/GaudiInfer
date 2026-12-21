// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Ultra-Fast Branchless Prefill QKV+Gate+QK-Norm+RoPE+FP8-KV Commit!
// Specialized for fp8_proj=1, emit_f8_qkv=1, split_kv=0 (T>=48 prefill):
//   - Outer specialization on sdpa_q and use_rope (ZERO inner branches!)
//   - SW_L0CS on streamed qkvg / x_sc / cs_t
//   - v_bf16_mac_acc32_b for exact Q/K RMS accumulation (saves 4 bf16->f32 converts per 4 heads!)
//   - VLM-cached w_sc[68] (loaded ONCE per TPC!)
#include "m15_math_gaudi2.h"
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 m15_qf_wsc[68];  // 17 KiB VLM

static inline bfloat128 m15_qf_ld_wsc(tensor w_sc, int col) {
    return v_convert_f32_to_bf16_all_b((float64_pair_t){
        v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w_sc),
        v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, w_sc),
    });
}

static inline float64 m15_qf_rsqrt_qs(float64 ssq, float eps, float q_scale) {
    const float64 x = ssq * (1.0f / 128.0f) + eps;
    float64 r = as_float64((int64)0x5f3759df - (as_int64(x) >> 1));
    const float64 hx = x * 0.5f;
    r = r * (1.5f - hx * (r * r));
    r = r * (1.5f - hx * (r * r));
    r = r * (1.5f - hx * (r * r));
    return r * q_scale;
}

#define M15_QF_HEAD4(USE_ROPE, SDPA_Q) do { \
    const bfloat128 zb = (bfloat128)0; \
    for (int t = start[0]; t < end[0]; ++t) { \
        const float64 xf = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, x_sc, SW_L0CS); \
        const bfloat128 xsb = v_convert_f32_to_bf16_all_b((float64_pair_t){xf, xf}); \
        float64 cos_e = 0.0f, cos_o = 0.0f, sin_e = 0.0f, sin_o = 0.0f; \
        if (USE_ROPE) { \
            cos_e = v_f32_ld_tnsr_b((int5){0, 0, t, 0, 0}, cs_t, SW_L0CS); \
            cos_o = v_f32_ld_tnsr_b((int5){0, 1, t, 0, 0}, cs_t, SW_L0CS); \
            sin_e = v_f32_ld_tnsr_b((int5){0, 2, t, 0, 0}, cs_t, SW_L0CS); \
            sin_o = v_f32_ld_tnsr_b((int5){0, 3, t, 0, 0}, cs_t, SW_L0CS); \
        } \
        int dst_p = pos0 + t; \
        if (is_ring) dst_p &= (cap - 1); \
        _Pragma("loop_unroll(2)") \
        for (int h = 0; h < 32; h += 4) { \
            const bfloat128 q0 = (v_bf16_ld_tnsr_b((int5){(h + 0) << 7, t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[h + 0]; \
            const bfloat128 q1 = (v_bf16_ld_tnsr_b((int5){(h + 1) << 7, t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[h + 1]; \
            const bfloat128 q2 = (v_bf16_ld_tnsr_b((int5){(h + 2) << 7, t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[h + 2]; \
            const bfloat128 q3 = (v_bf16_ld_tnsr_b((int5){(h + 3) << 7, t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[h + 3]; \
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}; \
            a0 = v_bf16_mac_acc32_b(q0, q0, a0, 0); a1 = v_bf16_mac_acc32_b(q1, q1, a1, 0); \
            a2 = v_bf16_mac_acc32_b(q2, q2, a2, 0); a3 = v_bf16_mac_acc32_b(q3, q3, a3, 0); \
            float64 s0 = a0.v1 + a0.v2, s1 = a1.v1 + a1.v2, s2 = a2.v1 + a2.v2, s3 = a3.v1 + a3.v2; \
            M5_SUM64_X4(s0, s1, s2, s3, c4m, c2m, c1m); \
            const float64 r0 = m15_qf_rsqrt_qs(s0, eps, q_scale); \
            const float64 r1 = m15_qf_rsqrt_qs(s1, eps, q_scale); \
            const float64 r2 = m15_qf_rsqrt_qs(s2, eps, q_scale); \
            const float64 r3 = m15_qf_rsqrt_qs(s3, eps, q_scale); \
            bfloat128 qb0, qb1, qb2, qb3; \
            if (USE_ROPE) { \
                float64_pair_t f0 = v_convert_bf16_to_f32_all_b(q0); f0.v1 *= r0; f0.v2 *= r0; \
                float64_pair_t f1 = v_convert_bf16_to_f32_all_b(q1); f1.v1 *= r1; f1.v2 *= r1; \
                float64_pair_t f2 = v_convert_bf16_to_f32_all_b(q2); f2.v1 *= r2; f2.v2 *= r2; \
                float64_pair_t f3 = v_convert_bf16_to_f32_all_b(q3); f3.v1 *= r3; f3.v2 *= r3; \
                const float64 p01 = v_f32_mov_dual_group_all_b(f0.v1, 0xffffffff, 2, 3, 0, 1, all_dg, f0.v1); \
                const float64 p02 = v_f32_mov_dual_group_all_b(f0.v2, 0xffffffff, 2, 3, 0, 1, all_dg, f0.v2); \
                const float64 p11 = v_f32_mov_dual_group_all_b(f1.v1, 0xffffffff, 2, 3, 0, 1, all_dg, f1.v1); \
                const float64 p12 = v_f32_mov_dual_group_all_b(f1.v2, 0xffffffff, 2, 3, 0, 1, all_dg, f1.v2); \
                const float64 p21 = v_f32_mov_dual_group_all_b(f2.v1, 0xffffffff, 2, 3, 0, 1, all_dg, f2.v1); \
                const float64 p22 = v_f32_mov_dual_group_all_b(f2.v2, 0xffffffff, 2, 3, 0, 1, all_dg, f2.v2); \
                const float64 p31 = v_f32_mov_dual_group_all_b(f3.v1, 0xffffffff, 2, 3, 0, 1, all_dg, f3.v1); \
                const float64 p32 = v_f32_mov_dual_group_all_b(f3.v2, 0xffffffff, 2, 3, 0, 1, all_dg, f3.v2); \
                f0.v1 = v_f32_mac_b(p01, sin_e, f0.v1 * cos_e); f0.v2 = v_f32_mac_b(p02, sin_o, f0.v2 * cos_o); \
                f1.v1 = v_f32_mac_b(p11, sin_e, f1.v1 * cos_e); f1.v2 = v_f32_mac_b(p12, sin_o, f1.v2 * cos_o); \
                f2.v1 = v_f32_mac_b(p21, sin_e, f2.v1 * cos_e); f2.v2 = v_f32_mac_b(p22, sin_o, f2.v2 * cos_o); \
                f3.v1 = v_f32_mac_b(p31, sin_e, f3.v1 * cos_e); f3.v2 = v_f32_mac_b(p32, sin_o, f3.v2 * cos_o); \
                qb0 = v_convert_f32_to_bf16_all_b(f0); qb1 = v_convert_f32_to_bf16_all_b(f1); \
                qb2 = v_convert_f32_to_bf16_all_b(f2); qb3 = v_convert_f32_to_bf16_all_b(f3); \
            } else { \
                float64_pair_t f0 = v_convert_bf16_to_f32_all_b(q0); f0.v1 *= r0; f0.v2 *= r0; \
                float64_pair_t f1 = v_convert_bf16_to_f32_all_b(q1); f1.v1 *= r1; f1.v2 *= r1; \
                float64_pair_t f2 = v_convert_bf16_to_f32_all_b(q2); f2.v1 *= r2; f2.v2 *= r2; \
                float64_pair_t f3 = v_convert_bf16_to_f32_all_b(q3); f3.v1 *= r3; f3.v2 *= r3; \
                qb0 = v_convert_f32_to_bf16_all_b(f0); qb1 = v_convert_f32_to_bf16_all_b(f1); \
                qb2 = v_convert_f32_to_bf16_all_b(f2); qb3 = v_convert_f32_to_bf16_all_b(f3); \
            } \
            if (SDPA_Q) { \
                v_f8_st_tnsr_partial((int5){0, t, (h + 0) & 15, (h + 0) >> 4, 0}, q_out, \
                                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
                v_f8_st_tnsr_partial((int5){0, t, (h + 1) & 15, (h + 1) >> 4, 0}, q_out, \
                                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb1, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
                v_f8_st_tnsr_partial((int5){0, t, (h + 2) & 15, (h + 2) >> 4, 0}, q_out, \
                                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb2, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
                v_f8_st_tnsr_partial((int5){0, t, (h + 3) & 15, (h + 3) >> 4, 0}, q_out, \
                                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb3, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
            } else { \
                v_f8_st_tnsr_partial((int5){0, t * 16 + ((h + 0) & 15), (h + 0) >> 4, 0, 0}, q_out, \
                                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
                v_f8_st_tnsr_partial((int5){0, t * 16 + ((h + 1) & 15), (h + 1) >> 4, 0, 0}, q_out, \
                                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb1, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
                v_f8_st_tnsr_partial((int5){0, t * 16 + ((h + 2) & 15), (h + 2) >> 4, 0, 0}, q_out, \
                                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb2, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
                v_f8_st_tnsr_partial((int5){0, t * 16 + ((h + 3) & 15), (h + 3) >> 4, 0, 0}, q_out, \
                                     v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb3, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
            } \
            const bfloat128 g0 = (v_bf16_ld_tnsr_b((int5){4608 + ((h + 0) << 7), t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[36 + h + 0]; \
            const bfloat128 g1 = (v_bf16_ld_tnsr_b((int5){4608 + ((h + 1) << 7), t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[36 + h + 1]; \
            const bfloat128 g2 = (v_bf16_ld_tnsr_b((int5){4608 + ((h + 2) << 7), t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[36 + h + 2]; \
            const bfloat128 g3 = (v_bf16_ld_tnsr_b((int5){4608 + ((h + 3) << 7), t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[36 + h + 3]; \
            bfloat128 gs0, gs1, gs2, gs3; \
            M15_BF16_SIG4_LUT(g0, g1, g2, g3, tab0, tab1, gs0, gs1, gs2, gs3); \
            v_bf16_st_tnsr((int5){(h + 0) << 7, t, 0, 0, 0}, g_sig, gs0); \
            v_bf16_st_tnsr((int5){(h + 1) << 7, t, 0, 0, 0}, g_sig, gs1); \
            v_bf16_st_tnsr((int5){(h + 2) << 7, t, 0, 0, 0}, g_sig, gs2); \
            v_bf16_st_tnsr((int5){(h + 3) << 7, t, 0, 0, 0}, g_sig, gs3); \
        } \
        if (dst_p < 0 || dst_p >= cap) continue; \
        const bfloat128 four_b = v_convert_f32_to_bf16_all_b((float64_pair_t){4.0f, 4.0f}); \
        for (int kh = 0; kh < 2; ++kh) { \
            const bfloat128 kb = (v_bf16_ld_tnsr_b((int5){4096 + (kh << 7), t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[32 + kh]; \
            const bfloat128 vb = ((v_bf16_ld_tnsr_b((int5){4352 + (kh << 7), t, 0, 0, 0}, qkvg, SW_L0CS) * xsb) * m15_qf_wsc[34 + kh]) * four_b; \
            float128 ka = {0}; ka = v_bf16_mac_acc32_b(kb, kb, ka, 0); \
            const float64 kinv = m5_rsqrt64(m5_r_sum64(ka.v1 + ka.v2) * (1.0f / 128.0f) + eps) * 16.0f; \
            float64_pair_t kf = v_convert_bf16_to_f32_all_b(kb); kf.v1 *= kinv; kf.v2 *= kinv; \
            if (USE_ROPE) { \
                const float64 p1 = v_f32_mov_dual_group_all_b(kf.v1, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v1); \
                const float64 p2 = v_f32_mov_dual_group_all_b(kf.v2, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v2); \
                kf.v1 = v_f32_mac_b(p1, sin_e, kf.v1 * cos_e); \
                kf.v2 = v_f32_mac_b(p2, sin_o, kf.v2 * cos_o); \
            } \
            v_f8_st_tnsr_partial((int5){0, dst_p, kh, 0, 0}, k_cache, \
                                 v_convert_bf16_to_f8_all_b((bfloat128_pair_t){v_convert_f32_to_bf16_all_b(kf), zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
            v_f8_st_tnsr_partial((int5){0, dst_p, kh, 0, 0}, v_cache, \
                                 v_convert_bf16_to_f8_all_b((bfloat128_pair_t){vb, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); \
        } \
    } \
} while (0)

void main(tensor qkvg, tensor x_sc, tensor w_sc, tensor cs_t, tensor pos0_d,
          tensor q_out, tensor g_sig, tensor k_cache, tensor v_cache,
          int eps_bits, int q_scale_bits, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const float eps     = as_float(eps_bits);
    const float q_scale = as_float(q_scale_bits);
    const int use_rope  = flags & 1;
    const int is_ring   = (flags >> 1) & 1;
    const int sdpa_q    = (flags >> 2) & 1;
    const int cap       = get_dim_size(k_cache, 1);
    const int pos0      = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos0_d));
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4m = *((const uchar256*)&c4u);
    const uchar256 c2m = *((const uchar256*)&c2u);
    const uchar256 c1m = *((const uchar256*)&c1u);
    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);
    for (int i = 0; i < 68; ++i) m15_qf_wsc[i] = m15_qf_ld_wsc(w_sc, i << 7);

    if (sdpa_q) {
        if (use_rope) M15_QF_HEAD4(1, 1);
        else          M15_QF_HEAD4(0, 1);
    } else {
        if (use_rope) M15_QF_HEAD4(1, 0);
        else          M15_QF_HEAD4(0, 0);
    }
}
