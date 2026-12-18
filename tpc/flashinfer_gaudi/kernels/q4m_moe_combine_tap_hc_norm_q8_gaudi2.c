// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Fused MoE Combine + Shared Expert + MLP HC Inject + Bit-Exact DFlash2 Tap Mean +
// Next-Layer HC Group RMSNorm + Per-Row FP8 Quant!
// Eliminates all 5 q4e_hc_mean_bf16 launches on tap layers with ZERO extra HBM/SRAM reads of h_out!
// Tensors (dim 0 fastest):
//   0: ys      bf16 [2048, 8, T]
//   1: rw      f32  [8, T]
//   2: sh_dn   bf16 [2048, T]
//   3: sh_gate bf16 [1, T]
//   4: h       bf16 [8192, T]
//   5: inj_raw bf16 [128, T]
//   6: norm_w  bf16 [8192]
//   7: h_out   bf16 [8192, T]
//   8: hn_out  bf16 [8192, T]
//   9: hn_f8   f8   [8192, T]
//  10: hn_sc   f32  [64, T]
//  11: tap_out bf16 [5*2048, T]
// Index space: [T]. Params: eps (f32), tap_idx (i32 in 0..4).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

__local__ bfloat128 mcnqt_ymoe[20];
__local__ bfloat128 mcnqt_xv[20];
__local__ bfloat128 mcnqt_hn[80];
__local__ float64   mcnqt_t01_lo[20];
__local__ float64   mcnqt_t01_hi[20];
__local__ float64   mcnqt_t2_lo[20];
__local__ float64   mcnqt_t2_hi[20];

static inline float64 mcnqt_bf16r(float64 v) {
    float64_pair_t p = {v, v};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline float64 mcnqt_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

#define MCNQT_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                            \
        const minifloat256 sp0_ = v_convert_bf16_to_f8_b((A0), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp1_ = v_convert_bf16_to_f8_b((B0), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp2_ = v_convert_bf16_to_f8_b((A1), 0, SW_CLIP_FP, (minifloat256)0);    \
        const minifloat256 sp3_ = v_convert_bf16_to_f8_b((B1), 0, SW_CLIP_FP, (minifloat256)0);    \
        minifloat256 p0_ = v_f8_pack_b(sp0_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p1_ = v_f8_pack_b(sp1_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p2_ = v_f8_pack_b(sp2_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        minifloat256 p3_ = v_f8_pack_b(sp3_, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);           \
        p0_ = v_f8_pack_b(sp0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                    \
        p1_ = v_f8_pack_b(sp1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                    \
        p2_ = v_f8_pack_b(sp2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                    \
        p3_ = v_f8_pack_b(sp3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                    \
        p0_ = v_f8_mov_dual_group_pack_b(p0_, SW_PACK21, (minifloat256)0);                         \
        p1_ = v_f8_mov_dual_group_pack_b(p1_, SW_PACK21, (minifloat256)0);                         \
        p2_ = v_f8_mov_dual_group_pack_b(p2_, SW_PACK21, (minifloat256)0);                         \
        p3_ = v_f8_mov_dual_group_pack_b(p3_, SW_PACK21, (minifloat256)0);                         \
        p0_ = v_f8_mov_dual_group_b(p1_, 0xffffffff, 0, 2, MkWr(1, 1), p0_);                       \
        p2_ = v_f8_mov_dual_group_b(p3_, 0xffffffff, 0, 2, MkWr(1, 1), p2_);                       \
        (OUT0) = v_f8_mov_dual_group_b(p1_, 0xffffffff, 1, 3, MkWr(1, 1), p0_);                    \
        (OUT1) = v_f8_mov_dual_group_b(p3_, 0xffffffff, 1, 3, MkWr(1, 1), p2_);                    \
    } while (0)

void main(tensor ys, tensor rw, tensor sh_dn, tensor sh_gate, tensor h, tensor inj_raw,
          tensor norm_w, tensor h_out, tensor hn_out, tensor hn_f8, tensor hn_sc,
          tensor tap_out, float eps, int tap_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(ys, 0);
    const int NV     = H >> 7;
    const int NP4    = NV << 1;
    const int J      = get_dim_size(ys, 1);
    const float inv_gs = (H == 2048) ? (1.0f / 2048.0f) : (1.0f / 2560.0f);
    const int tap_base = tap_idx * H;

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    float rw_s[16];
    bfloat128 inj_b[4];

    for (int t = start[0]; t < end[0]; ++t) {
        for (int j = 0; j < J; ++j) {
            int5 rc = {j, t, 0, 0, 0};
            rw_s[j] = s_f32_ld_g((__global__ float*)gen_addr(rc, rw));
        }
        const int64 ilanes = (int64)read_lane_id_4b_b();
        int5 sgc = {0, t, 0, 0, 0};
        float64 sig_in = (float64)(float)s_bf16_ld_g((__global__ bf16*)gen_addr(sgc, sh_gate));
        #pragma loop_unroll(1)
        for (int g = 0; g < 4; ++g) {
            int5 ic = {g, t, 0, 0, 0};
            const float raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw));
            sig_in = v_f32_sel_eq_i32_b(ilanes, g + 1, (float64)(raw * 0.25f), sig_in);
        }
        const float64 sig_all = ink_sigmoid(sig_in);
        const float64 sgv = mcnqt_bf16r(v_broadcast_element_f32(sig_all, 0));
        const float64 inj_2 = 2.0f * sig_all;
        #pragma loop_unroll(1)
        for (int g = 0; g < 4; ++g) {
            const float64 iv = v_broadcast_element_f32(inj_2, g + 1);
            float64_pair_t ip = {iv, iv};
            inj_b[g] = v_convert_f32_to_bf16_all_b(ip);
        }

        // 1. Compute y_moe[0..H-1] once into VLM
        #pragma loop_unroll(1)
        for (int c = 0; c < NV; c += 2) {
            const int col0 = c << 7, col1 = col0 + 128;
            float64 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            #pragma loop_unroll(1)
            for (int j = 0; j < J; ++j) {
                int5 yc0 = {col0, j, t, 0, 0}, yc1 = {col1, j, t, 0, 0};
                const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc0, ys, SW_L0CS));
                const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc1, ys, SW_L0CS));
                const float64 wj = (float64)rw_s[j];
                a0 = v_f32_mac_b(yf0.v1, wj, a0);
                b0 = v_f32_mac_b(yf1.v1, wj, b0);
                a1 = v_f32_mac_b(yf0.v2, wj, a1);
                b1 = v_f32_mac_b(yf1.v2, wj, b1);
            }
            int5 sc0 = {col0, t, 0, 0, 0}, sc1 = {col1, t, 0, 0, 0};
            const float64_pair_t shf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc0, sh_dn, SW_L0CS));
            const float64_pair_t shf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc1, sh_dn, SW_L0CS));
            float64_pair_t shp0 = {shf0.v1 * sgv, shf0.v2 * sgv};
            float64_pair_t shp1 = {shf1.v1 * sgv, shf1.v2 * sgv};
            const float64_pair_t shb0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(shp0));
            const float64_pair_t shb1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(shp1));
            float64_pair_t ytot0 = {a0 + shb0.v1, a1 + shb0.v2};
            float64_pair_t ytot1 = {b0 + shb1.v1, b1 + shb1.v2};
            mcnqt_ymoe[c]     = v_convert_f32_to_bf16_all_b(ytot0);
            mcnqt_ymoe[c + 1] = v_convert_f32_to_bf16_all_b(ytot1);
        }

        // 2. For each of 4 HC streams: inject + h_out + bit-exact tap mean + RMSNorm + hn_out + cache in VLM + max
        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int g = 0; g < 4; ++g) {
            const int base = g * H;
            const int gnv = g * NV;
            const bfloat128 wb = inj_b[g];
            float128 s0 = {0}, s1 = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; v += 2) {
                const int col0 = base + (v << 7), col1 = col0 + 128;
                int5 hc0 = {col0, t, 0, 0, 0}, hc1 = {col1, t, 0, 0, 0};
                const bfloat128 h0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS);
                const bfloat128 h1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
                const bfloat128 o0 = v_bf16_add_b(h0, v_bf16_mul_b(mcnqt_ymoe[v],     wb));
                const bfloat128 o1 = v_bf16_add_b(h1, v_bf16_mul_b(mcnqt_ymoe[v + 1], wb));
                mcnqt_xv[v] = o0; mcnqt_xv[v + 1] = o1;
                v_bf16_st_tnsr(hc0, h_out, o0);
                v_bf16_st_tnsr(hc1, h_out, o1);
                s0 = v_bf16_mac_acc32_b(o0, o0, s0, 0);
                s1 = v_bf16_mac_acc32_b(o1, o1, s1, 0);
            }
            const float64 tot = (s0.v1 + s0.v2) + (s1.v1 + s1.v2);
            const float64 inv = positive_rsqrt(row_sum(tot) * inv_gs + eps);
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; v += 2) {
                const int col0 = base + (v << 7), col1 = col0 + 128;
                int5 wc0 = {col0, 0, 0, 0, 0}, wc1 = {col1, 0, 0, 0, 0};
                const float64_pair_t wf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, norm_w));
                const float64_pair_t wf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, norm_w));
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(mcnqt_xv[v]);
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(mcnqt_xv[v + 1]);
                if (g == 0) {
                    mcnqt_t01_lo[v]     = xf0.v1; mcnqt_t01_hi[v]     = xf0.v2;
                    mcnqt_t01_lo[v + 1] = xf1.v1; mcnqt_t01_hi[v + 1] = xf1.v2;
                } else if (g == 1) {
                    mcnqt_t01_lo[v]     = mcnqt_t01_lo[v]     + xf0.v1;
                    mcnqt_t01_hi[v]     = mcnqt_t01_hi[v]     + xf0.v2;
                    mcnqt_t01_lo[v + 1] = mcnqt_t01_lo[v + 1] + xf1.v1;
                    mcnqt_t01_hi[v + 1] = mcnqt_t01_hi[v + 1] + xf1.v2;
                } else if (g == 2) {
                    mcnqt_t2_lo[v]      = xf0.v1; mcnqt_t2_hi[v]      = xf0.v2;
                    mcnqt_t2_lo[v + 1]  = xf1.v1; mcnqt_t2_hi[v + 1]  = xf1.v2;
                } else {
                    float64_pair_t a0 = {
                        (mcnqt_t01_lo[v]     + (mcnqt_t2_lo[v]     + xf0.v1)) * 0.25f,
                        (mcnqt_t01_hi[v]     + (mcnqt_t2_hi[v]     + xf0.v2)) * 0.25f
                    };
                    float64_pair_t a1 = {
                        (mcnqt_t01_lo[v + 1] + (mcnqt_t2_lo[v + 1] + xf1.v1)) * 0.25f,
                        (mcnqt_t01_hi[v + 1] + (mcnqt_t2_hi[v + 1] + xf1.v2)) * 0.25f
                    };
                    int5 tc0 = {tap_base + (v << 7), t, 0, 0, 0};
                    int5 tc1 = {tap_base + ((v + 1) << 7), t, 0, 0, 0};
                    v_bf16_st_tnsr(tc0, tap_out, v_convert_f32_to_bf16_all_b(a0));
                    v_bf16_st_tnsr(tc1, tap_out, v_convert_f32_to_bf16_all_b(a1));
                }
                float64_pair_t n0 = {(xf0.v1 * inv) * (1.0f + wf0.v1), (xf0.v2 * inv) * (1.0f + wf0.v2)};
                float64_pair_t n1 = {(xf1.v1 * inv) * (1.0f + wf1.v1), (xf1.v2 * inv) * (1.0f + wf1.v2)};
                const bfloat128 nb0 = v_convert_f32_to_bf16_all_b(n0);
                const bfloat128 nb1 = v_convert_f32_to_bf16_all_b(n1);
                int5 nc0 = {col0, t, 0, 0, 0}, nc1 = {col1, t, 0, 0, 0};
                v_bf16_st_tnsr(nc0, hn_out, nb0);
                v_bf16_st_tnsr(nc1, hn_out, nb1);
                mcnqt_hn[gnv + v]     = nb0;
                mcnqt_hn[gnv + v + 1] = nb1;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(nb0));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(nb1));
            }
        }

        // 3. Per-row FP8 quant of hn [8192, t] directly from VLM
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = mcnqt_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 invq = as_float64((int64)0x7ef311c3 - as_int64(scv));
        invq = invq * (2.0f - scv * invq);
        invq = invq * (2.0f - scv * invq);
        invq = invq * (2.0f - scv * invq);
        const float64_pair_t iqp = {invq, invq};
        const bfloat128 iqb = v_convert_f32_to_bf16_all_b(iqp);
        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, hn_sc, scv);
        #pragma loop_unroll(1)
        for (int p = 0; p < NP4; p += 2) {
            minifloat256 q0, q1;
            MCNQT_PAIR256_2(mcnqt_hn[p * 2] * iqb,       mcnqt_hn[p * 2 + 1] * iqb,
                            mcnqt_hn[(p + 1) * 2] * iqb, mcnqt_hn[(p + 1) * 2 + 1] * iqb, q0, q1);
            int5 qa = {p << 8, t, 0, 0, 0}, qb = {(p + 1) << 8, t, 0, 0, 0};
            v_f8_st_tnsr(qa, hn_f8, q0);
            v_f8_st_tnsr(qb, hn_f8, q1);
        }
    }
}
