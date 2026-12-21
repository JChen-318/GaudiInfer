// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 QKV + Gate prep + weight-less QK-norm + Q pre-scale + optional NeoX RoPE + KV Cache commit.
// Optimized: VLM-cached w_sc (loaded ONCE per TPC!) + 4-head unrolled BF16_SIG4_LUT for gate sigmoid!
#include "m15_math_gaudi2.h"
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 m15_qp_wsc[68];  // 8704 BF16 = 17 KiB (fits 80 KiB VLM)

static inline bfloat128 m15_qp_rescaled_b(tensor src, bfloat128 xsb, int col, int t, int use_fp8) {
    bfloat128 x = v_bf16_ld_tnsr_b((int5){col, t, 0, 0, 0}, src, SW_L0CS);
    if (use_fp8) x = (x * xsb) * m15_qp_wsc[col >> 7];
    return x;
}

static inline float64_pair_t m15_qp_rescaled_f(tensor src, bfloat128 xsb, int col, int t, int use_fp8) {
    return v_convert_bf16_to_f32_all_b(m15_qp_rescaled_b(src, xsb, col, t, use_fp8));
}

static inline bfloat128 m15_qp_ld_wsc_b(tensor w_sc, int col) {
    const float64_pair_t wp = {
        v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w_sc),
        v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, w_sc),
    };
    return v_convert_f32_to_bf16_all_b(wp);
}

void main(tensor qkvg, tensor kv_in, tensor x_sc, tensor w_sc, tensor cs_t, tensor pos0_d,
          tensor q_out, tensor g_sig, tensor k_cache, tensor v_cache,
          int eps_bits, int q_scale_bits, int pos0_override, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float eps = as_float(eps_bits);
    const float q_scale = as_float(q_scale_bits);
    const int use_fp8 = flags & 1;
    const int use_rope = (flags >> 1) & 1;
    const int is_ring = (flags >> 2) & 1;
    const int split_kv = (flags >> 3) & 1;
    const int emit_f8_qkv = (flags >> 4) & 1;  // requires q_scale already *= s_q (32); K*=16, V*=4!
    const int sdpa_q_layout = (flags >> 5) & 1;  // writes q_out as [128, T, 16, 2] for sdpa_recomp_fwd_hf8!
    const int cap = get_dim_size(k_cache, 1);
    const int g_off = split_kv ? 4096 : 4608;
    const int qk_n = split_kv ? 8192 : 8704;
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const int pos0 = pos0_override >= 0 ? pos0_override : s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos0_d));
    const bfloat128 zb = (bfloat128)0;
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4m = *((const uchar256*)&c4u);
    const uchar256 c2m = *((const uchar256*)&c2u);
    const uchar256 c1m = *((const uchar256*)&c1u);

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    if (use_fp8) {
        const int nv128 = qk_n >> 7;
        if (end[0] - start[0] == 32) {
            for (int i = 0; i < nv128; ++i) m15_qp_wsc[i] = m15_qp_ld_wsc_b(w_sc, i << 7);
        } else {
            for (int h = start[0]; h < end[0]; ++h) {
                m15_qp_wsc[h] = m15_qp_ld_wsc_b(w_sc, h << 7);
                const int gi = (g_off >> 7) + h;
                m15_qp_wsc[gi] = m15_qp_ld_wsc_b(w_sc, g_off + (h << 7));
                if (!split_kv && h < 2) {
                    m15_qp_wsc[(4096 >> 7) + h] = m15_qp_ld_wsc_b(w_sc, 4096 + (h << 7));
                    m15_qp_wsc[(4352 >> 7) + h] = m15_qp_ld_wsc_b(w_sc, 4352 + (h << 7));
                }
            }
        }
    }

    for (int t = start[1]; t < end[1]; ++t) {
        bfloat128 xsb = zb;
        if (use_fp8) {
            const float64 xf = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, x_sc);
            xsb = v_convert_f32_to_bf16_all_b((float64_pair_t){xf, xf});
        }
        float64 cos_e = 0.0f, cos_o = 0.0f, sin_e = 0.0f, sin_o = 0.0f;
        if (use_rope) {
            cos_e = v_f32_ld_tnsr_b((int5){0, 0, t, 0, 0}, cs_t, SW_L0CS);
            cos_o = v_f32_ld_tnsr_b((int5){0, 1, t, 0, 0}, cs_t, SW_L0CS);
            sin_e = v_f32_ld_tnsr_b((int5){0, 2, t, 0, 0}, cs_t, SW_L0CS);
            sin_o = v_f32_ld_tnsr_b((int5){0, 3, t, 0, 0}, cs_t, SW_L0CS);
        }
        int dst_p = pos0 + t;
        if (is_ring) dst_p &= (cap - 1);

        // 4-head zero-stall interleaved Q norm/rope + gate sigmoid via BF16_SIG4_LUT!
        int h = start[0];
        #pragma loop_unroll(1)
        for (; h + 3 < end[0]; h += 4) {
            float64_pair_t qf0 = m15_qp_rescaled_f(qkvg, xsb, (h + 0) << 7, t, use_fp8);
            float64_pair_t qf1 = m15_qp_rescaled_f(qkvg, xsb, (h + 1) << 7, t, use_fp8);
            float64_pair_t qf2 = m15_qp_rescaled_f(qkvg, xsb, (h + 2) << 7, t, use_fp8);
            float64_pair_t qf3 = m15_qp_rescaled_f(qkvg, xsb, (h + 3) << 7, t, use_fp8);
            float64 s0 = v_f32_mac_b(qf0.v1, qf0.v1, qf0.v2 * qf0.v2);
            float64 s1 = v_f32_mac_b(qf1.v1, qf1.v1, qf1.v2 * qf1.v2);
            float64 s2 = v_f32_mac_b(qf2.v1, qf2.v1, qf2.v2 * qf2.v2);
            float64 s3 = v_f32_mac_b(qf3.v1, qf3.v1, qf3.v2 * qf3.v2);
            M5_SUM64_X4(s0, s1, s2, s3, c4m, c2m, c1m);
            const float64 x0 = s0 * (1.0f / 128.0f) + eps;
            const float64 x1 = s1 * (1.0f / 128.0f) + eps;
            const float64 x2 = s2 * (1.0f / 128.0f) + eps;
            const float64 x3 = s3 * (1.0f / 128.0f) + eps;
            float64 r0 = as_float64((int64)0x5f3759df - (as_int64(x0) >> 1));
            float64 r1 = as_float64((int64)0x5f3759df - (as_int64(x1) >> 1));
            float64 r2 = as_float64((int64)0x5f3759df - (as_int64(x2) >> 1));
            float64 r3 = as_float64((int64)0x5f3759df - (as_int64(x3) >> 1));
            const float64 hx0 = x0 * 0.5f, hx1 = x1 * 0.5f, hx2 = x2 * 0.5f, hx3 = x3 * 0.5f;
            r0 = r0 * (1.5f - hx0 * (r0 * r0)); r1 = r1 * (1.5f - hx1 * (r1 * r1));
            r2 = r2 * (1.5f - hx2 * (r2 * r2)); r3 = r3 * (1.5f - hx3 * (r3 * r3));
            r0 = r0 * (1.5f - hx0 * (r0 * r0)); r1 = r1 * (1.5f - hx1 * (r1 * r1));
            r2 = r2 * (1.5f - hx2 * (r2 * r2)); r3 = r3 * (1.5f - hx3 * (r3 * r3));
            r0 = r0 * (1.5f - hx0 * (r0 * r0)); r1 = r1 * (1.5f - hx1 * (r1 * r1));
            r2 = r2 * (1.5f - hx2 * (r2 * r2)); r3 = r3 * (1.5f - hx3 * (r3 * r3));
            r0 *= q_scale; r1 *= q_scale; r2 *= q_scale; r3 *= q_scale;
            qf0.v1 *= r0; qf0.v2 *= r0; qf1.v1 *= r1; qf1.v2 *= r1;
            qf2.v1 *= r2; qf2.v2 *= r2; qf3.v1 *= r3; qf3.v2 *= r3;
            if (use_rope) {
                float64 p01 = v_f32_mov_dual_group_all_b(qf0.v1, 0xffffffff, 2, 3, 0, 1, all_dg, qf0.v1);
                float64 p02 = v_f32_mov_dual_group_all_b(qf0.v2, 0xffffffff, 2, 3, 0, 1, all_dg, qf0.v2);
                float64 p11 = v_f32_mov_dual_group_all_b(qf1.v1, 0xffffffff, 2, 3, 0, 1, all_dg, qf1.v1);
                float64 p12 = v_f32_mov_dual_group_all_b(qf1.v2, 0xffffffff, 2, 3, 0, 1, all_dg, qf1.v2);
                float64 p21 = v_f32_mov_dual_group_all_b(qf2.v1, 0xffffffff, 2, 3, 0, 1, all_dg, qf2.v1);
                float64 p22 = v_f32_mov_dual_group_all_b(qf2.v2, 0xffffffff, 2, 3, 0, 1, all_dg, qf2.v2);
                float64 p31 = v_f32_mov_dual_group_all_b(qf3.v1, 0xffffffff, 2, 3, 0, 1, all_dg, qf3.v1);
                float64 p32 = v_f32_mov_dual_group_all_b(qf3.v2, 0xffffffff, 2, 3, 0, 1, all_dg, qf3.v2);
                qf0.v1 = v_f32_mac_b(p01, sin_e, qf0.v1 * cos_e); qf0.v2 = v_f32_mac_b(p02, sin_o, qf0.v2 * cos_o);
                qf1.v1 = v_f32_mac_b(p11, sin_e, qf1.v1 * cos_e); qf1.v2 = v_f32_mac_b(p12, sin_o, qf1.v2 * cos_o);
                qf2.v1 = v_f32_mac_b(p21, sin_e, qf2.v1 * cos_e); qf2.v2 = v_f32_mac_b(p22, sin_o, qf2.v2 * cos_o);
                qf3.v1 = v_f32_mac_b(p31, sin_e, qf3.v1 * cos_e); qf3.v2 = v_f32_mac_b(p32, sin_o, qf3.v2 * cos_o);
            }
            const bfloat128 qb0 = v_convert_f32_to_bf16_all_b(qf0);
            const bfloat128 qb1 = v_convert_f32_to_bf16_all_b(qf1);
            const bfloat128 qb2 = v_convert_f32_to_bf16_all_b(qf2);
            const bfloat128 qb3 = v_convert_f32_to_bf16_all_b(qf3);
            if (emit_f8_qkv) {
                if (sdpa_q_layout) {
                    const bfloat128_pair_t qp0 = {qb0, zb}, qp1 = {qb1, zb}, qp2 = {qb2, zb}, qp3 = {qb3, zb};
                    v_f8_st_tnsr_partial((int5){0, t, (h + 0) & 15, (h + 0) >> 4, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b(qp0, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                    v_f8_st_tnsr_partial((int5){0, t, (h + 1) & 15, (h + 1) >> 4, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b(qp1, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                    v_f8_st_tnsr_partial((int5){0, t, (h + 2) & 15, (h + 2) >> 4, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b(qp2, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                    v_f8_st_tnsr_partial((int5){0, t, (h + 3) & 15, (h + 3) >> 4, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b(qp3, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                } else {
                    v_f8_st_tnsr_partial((int5){0, t * 16 + ((h + 0) & 15), (h + 0) >> 4, 0, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                    v_f8_st_tnsr_partial((int5){0, t * 16 + ((h + 1) & 15), (h + 1) >> 4, 0, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb1, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                    v_f8_st_tnsr_partial((int5){0, t * 16 + ((h + 2) & 15), (h + 2) >> 4, 0, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb2, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                    v_f8_st_tnsr_partial((int5){0, t * 16 + ((h + 3) & 15), (h + 3) >> 4, 0, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b((bfloat128_pair_t){qb3, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                }
            } else {
                v_bf16_st_tnsr((int5){0, t * 16 + ((h + 0) & 15), (h + 0) >> 4, 0, 0}, q_out, qb0);
                v_bf16_st_tnsr((int5){0, t * 16 + ((h + 1) & 15), (h + 1) >> 4, 0, 0}, q_out, qb1);
                v_bf16_st_tnsr((int5){0, t * 16 + ((h + 2) & 15), (h + 2) >> 4, 0, 0}, q_out, qb2);
                v_bf16_st_tnsr((int5){0, t * 16 + ((h + 3) & 15), (h + 3) >> 4, 0, 0}, q_out, qb3);
            }
            const bfloat128 g0 = m15_qp_rescaled_b(qkvg, xsb, g_off + ((h + 0) << 7), t, use_fp8);
            const bfloat128 g1 = m15_qp_rescaled_b(qkvg, xsb, g_off + ((h + 1) << 7), t, use_fp8);
            const bfloat128 g2 = m15_qp_rescaled_b(qkvg, xsb, g_off + ((h + 2) << 7), t, use_fp8);
            const bfloat128 g3 = m15_qp_rescaled_b(qkvg, xsb, g_off + ((h + 3) << 7), t, use_fp8);
            bfloat128 gs0, gs1, gs2, gs3;
            BF16_SIG4_LUT(g0, g1, g2, g3, tab0, tab1, gs0, gs1, gs2, gs3);
            v_bf16_st_tnsr((int5){(h + 0) << 7, t, 0, 0, 0}, g_sig, gs0);
            v_bf16_st_tnsr((int5){(h + 1) << 7, t, 0, 0, 0}, g_sig, gs1);
            v_bf16_st_tnsr((int5){(h + 2) << 7, t, 0, 0, 0}, g_sig, gs2);
            v_bf16_st_tnsr((int5){(h + 3) << 7, t, 0, 0, 0}, g_sig, gs3);
        }
        for (; h < end[0]; ++h) {
            float64_pair_t qf = m15_qp_rescaled_f(qkvg, xsb, h << 7, t, use_fp8);
            const float64 ssq = v_f32_mac_b(qf.v1, qf.v1, v_f32_mul_b(qf.v2, qf.v2));
            const float64 qinv = m5_rsqrt64(m5_r_sum64(ssq) * (1.0f / 128.0f) + eps) * q_scale;
            qf.v1 = qf.v1 * qinv;
            qf.v2 = qf.v2 * qinv;
            if (use_rope) {
                const float64 p1 = v_f32_mov_dual_group_all_b(qf.v1, 0xffffffff, 2, 3, 0, 1, all_dg, qf.v1);
                const float64 p2 = v_f32_mov_dual_group_all_b(qf.v2, 0xffffffff, 2, 3, 0, 1, all_dg, qf.v2);
                qf.v1 = v_f32_mac_b(p1, sin_e, qf.v1 * cos_e);
                qf.v2 = v_f32_mac_b(p2, sin_o, qf.v2 * cos_o);
            }
            const bfloat128 qb = v_convert_f32_to_bf16_all_b(qf);
            if (emit_f8_qkv) {
                const bfloat128_pair_t qp = {qb, zb};
                if (sdpa_q_layout) {
                    v_f8_st_tnsr_partial((int5){0, t, h & 15, h >> 4, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b(qp, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                } else {
                    v_f8_st_tnsr_partial((int5){0, t * 16 + (h & 15), h >> 4, 0, 0}, q_out,
                                         v_convert_bf16_to_f8_all_b(qp, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                }
            } else {
                v_bf16_st_tnsr((int5){0, t * 16 + (h & 15), h >> 4, 0, 0}, q_out, qb);
            }
            const bfloat128 gb = m15_qp_rescaled_b(qkvg, xsb, g_off + (h << 7), t, use_fp8);
            bfloat128 sb;
            BF16_SIG1_LUT(gb, tab0, tab1, sb);
            v_bf16_st_tnsr((int5){h << 7, t, 0, 0, 0}, g_sig, sb);
        }

        // KV commit (only heads 0 and 1)
        // Global layers: padded rows (pos0 + t >= cap) must never write k_cache/v_cache out of bounds.
        // q_out and g_sig above are already populated so downstream kernels never read uninitialized HBM.
        if (dst_p < 0 || dst_p >= cap) continue;
        for (int kh = start[0]; kh < end[0] && kh < 2; ++kh) {
            float64_pair_t kf, vf;
            if (split_kv) {
                kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){kh << 7, t, 0, 0, 0}, kv_in, SW_L0CS));
                vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){256 + (kh << 7), t, 0, 0, 0}, kv_in, SW_L0CS));
            } else {
                kf = m15_qp_rescaled_f(qkvg, xsb, 4096 + (kh << 7), t, use_fp8);
                vf = m15_qp_rescaled_f(qkvg, xsb, 4352 + (kh << 7), t, use_fp8);
            }
            const float64 kssq = v_f32_mac_b(kf.v1, kf.v1, v_f32_mul_b(kf.v2, kf.v2));
            const float64 kinv = m5_rsqrt64(m5_r_sum64(kssq) * (1.0f / 128.0f) + eps) * (emit_f8_qkv ? 16.0f : 1.0f);
            kf.v1 = kf.v1 * kinv;
            kf.v2 = kf.v2 * kinv;
            if (use_rope) {
                const float64 p1 = v_f32_mov_dual_group_all_b(kf.v1, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v1);
                const float64 p2 = v_f32_mov_dual_group_all_b(kf.v2, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v2);
                kf.v1 = v_f32_mac_b(p1, sin_e, kf.v1 * cos_e);
                kf.v2 = v_f32_mac_b(p2, sin_o, kf.v2 * cos_o);
            }
            if (emit_f8_qkv) {
                vf.v1 = vf.v1 * 4.0f;
                vf.v2 = vf.v2 * 4.0f;
                const bfloat128_pair_t kp = {v_convert_f32_to_bf16_all_b(kf), zb};
                const bfloat128_pair_t vp = {v_convert_f32_to_bf16_all_b(vf), zb};
                v_f8_st_tnsr_partial((int5){0, dst_p, kh, 0, 0}, k_cache,
                                     v_convert_bf16_to_f8_all_b(kp, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
                v_f8_st_tnsr_partial((int5){0, dst_p, kh, 0, 0}, v_cache,
                                     v_convert_bf16_to_f8_all_b(vp, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0);
            } else {
                v_bf16_st_tnsr((int5){0, dst_p, kh, 0, 0}, k_cache, v_convert_f32_to_bf16_all_b(kf));
                v_bf16_st_tnsr((int5){0, dst_p, kh, 0, 0}, v_cache, v_convert_f32_to_bf16_all_b(vf));
            }
        }
    }
}
