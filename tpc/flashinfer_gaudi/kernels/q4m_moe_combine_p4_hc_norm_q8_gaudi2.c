// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Fused 4-Way FP32 Partial-Sum MoE Combine + Shared Expert + MLP HC Inject +
// Next-Layer HC Group RMSNorm + Per-Row FP8 Quant + Optional DFlash2 Tap Mean (eliminates 5 hc_mean launches!).
// Sums ys_part[col, 0..3, j, t] in exact IEEE-754 order (((p0 + p1) + p2) + p3) -> BF16 round ->
// 100.000000% bit-identical to q4m_moe_dn_f8b128_m12 + q4e_moe_combine_hc_norm_q8_bf16!
// Tensors (dim 0 fastest):
//   0:  ys_part  f32  [2048, 4, 8, V]
//   1:  rw       f32  [8, V]
//   2:  sh_dn    bf16 [2048, V]
//   3:  sh_gate  bf16 [1, V]
//   4:  h        bf16 [8192, V]
//   5:  inj_raw  bf16 [128, V]
//   6:  norm_w   bf16 [8192]
//   7:  h_out    bf16 [8192, V]
//   8:  hn_out   bf16 [8192, V]
//   9:  hn_f8    f8   [8192, V]
//  10:  hn_sc    f32  [64, V]
//  11:  tap_out  bf16 [5*2048, V]  (written only when tap_idx >= 0)
// Index space: [T]. Params: eps (f32), tap_idx (i32: -1 = none, 0..4 = tap slice).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

__local__ bfloat128 mcp4_ymoe[20];
__local__ bfloat128 mcp4_xv[20];
__local__ bfloat128 mcp4_hn[80];
__local__ float64   mcp4_t0[40];  // 10 KiB VLM: s0 + s1 (up to 20 cols x lo/hi)
__local__ float64   mcp4_t1[40];  // 10 KiB VLM: s2 + s3 (up to 20 cols x lo/hi)

static inline float64 mcp4_bf16r(float64 v) {
    float64_pair_t p = {v, v};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline float64 mcp4_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

#define MCP4_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                            \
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

void main(tensor ys_part, tensor rw, tensor sh_dn, tensor sh_gate, tensor h, tensor inj_raw,
          tensor norm_w, tensor h_out, tensor hn_out, tensor hn_f8, tensor hn_sc, tensor tap_out,
          float eps, int tap_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(ys_part, 0);
    const int NV     = H >> 7;
    const int NP4    = NV << 1;
    const int J      = get_dim_size(ys_part, 2);
    const float inv_gs = (H == 2048) ? (1.0f / 2048.0f) : (1.0f / 2560.0f);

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
        const float64 sgv = mcp4_bf16r(v_broadcast_element_f32(sig_all, 0));
        const float64 inj_2 = 2.0f * sig_all;
        #pragma loop_unroll(1)
        for (int g = 0; g < 4; ++g) {
            const float64 iv = v_broadcast_element_f32(inj_2, g + 1);
            float64_pair_t ip = {iv, iv};
            inj_b[g] = v_convert_f32_to_bf16_all_b(ip);
        }

        // 1. Reduce 4 FP32 partial sums (((p0+p1)+p2)+p3) -> BF16 -> weighted sum + shared expert!
        #pragma loop_unroll(1)
        for (int c = 0; c < NV; ++c) {
            const int col = c << 7;
            float64 a0 = 0.0f, a1 = 0.0f;
            #pragma loop_unroll(1)
            for (int j = 0; j < J; ++j) {
                int5 p0a = {col,      0, j, t, 0}, p0b = {col + 64, 0, j, t, 0};
                int5 p1a = {col,      1, j, t, 0}, p1b = {col + 64, 1, j, t, 0};
                int5 p2a = {col,      2, j, t, 0}, p2b = {col + 64, 2, j, t, 0};
                int5 p3a = {col,      3, j, t, 0}, p3b = {col + 64, 3, j, t, 0};
                const float64 x0a = v_f32_ld_tnsr_b(p0a, ys_part, SW_L0CS);
                const float64 x0b = v_f32_ld_tnsr_b(p0b, ys_part, SW_L0CS);
                const float64 x1a = v_f32_ld_tnsr_b(p1a, ys_part, SW_L0CS);
                const float64 x1b = v_f32_ld_tnsr_b(p1b, ys_part, SW_L0CS);
                const float64 x2a = v_f32_ld_tnsr_b(p2a, ys_part, SW_L0CS);
                const float64 x2b = v_f32_ld_tnsr_b(p2b, ys_part, SW_L0CS);
                const float64 x3a = v_f32_ld_tnsr_b(p3a, ys_part, SW_L0CS);
                const float64 x3b = v_f32_ld_tnsr_b(p3b, ys_part, SW_L0CS);
                const float64 sa = ((x0a + x1a) + x2a) + x3a;
                const float64 sb = ((x0b + x1b) + x2b) + x3b;
                const float64_pair_t yp = {sa, sb};
                const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yp));
                const float64 wj = (float64)rw_s[j];
                a0 = v_f32_mac_b(yf.v1, wj, a0);
                a1 = v_f32_mac_b(yf.v2, wj, a1);
            }
            int5 sc0 = {col, t, 0, 0, 0};
            const float64_pair_t shf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc0, sh_dn, SW_L0CS));
            float64_pair_t shp = {shf.v1 * sgv, shf.v2 * sgv};
            const float64_pair_t shb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(shp));
            float64_pair_t ytot = {a0 + shb.v1, a1 + shb.v2};
            mcp4_ymoe[c] = v_convert_f32_to_bf16_all_b(ytot);
        }

        // 2. 4 HC streams: inject + write h_out + optional exact tap mean + RMSNorm + write hn_out + cache in VLM + max
        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        const int tap_base = (tap_idx >= 0) ? (tap_idx * H) : 0;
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
                const bfloat128 o0 = v_bf16_add_b(h0, v_bf16_mul_b(mcp4_ymoe[v],     wb));
                const bfloat128 o1 = v_bf16_add_b(h1, v_bf16_mul_b(mcp4_ymoe[v + 1], wb));
                mcp4_xv[v] = o0; mcp4_xv[v + 1] = o1;
                v_bf16_st_tnsr(hc0, h_out, o0);
                v_bf16_st_tnsr(hc1, h_out, o1);
                if (tap_idx >= 0) {
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(o0);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(o1);
                    const int i0 = v << 1, i1 = (v + 1) << 1;
                    if (g == 0) {
                        mcp4_t0[i0] = f0.v1; mcp4_t0[i0 + 1] = f0.v2;
                        mcp4_t0[i1] = f1.v1; mcp4_t0[i1 + 1] = f1.v2;
                    } else if (g == 1) {
                        mcp4_t0[i0] += f0.v1; mcp4_t0[i0 + 1] += f0.v2;
                        mcp4_t0[i1] += f1.v1; mcp4_t0[i1 + 1] += f1.v2;
                    } else if (g == 2) {
                        mcp4_t1[i0] = f0.v1; mcp4_t1[i0 + 1] = f0.v2;
                        mcp4_t1[i1] = f1.v1; mcp4_t1[i1 + 1] = f1.v2;
                    } else {
                        float64_pair_t avg0 = {(mcp4_t0[i0] + (mcp4_t1[i0] + f0.v1)) * 0.25f,
                                               (mcp4_t0[i0 + 1] + (mcp4_t1[i0 + 1] + f0.v2)) * 0.25f};
                        float64_pair_t avg1 = {(mcp4_t0[i1] + (mcp4_t1[i1] + f1.v1)) * 0.25f,
                                               (mcp4_t0[i1 + 1] + (mcp4_t1[i1 + 1] + f1.v2)) * 0.25f};
                        int5 tc0 = {tap_base + (v << 7), t, 0, 0, 0}, tc1 = {tap_base + (v << 7) + 128, t, 0, 0, 0};
                        v_bf16_st_tnsr(tc0, tap_out, v_convert_f32_to_bf16_all_b(avg0));
                        v_bf16_st_tnsr(tc1, tap_out, v_convert_f32_to_bf16_all_b(avg1));
                    }
                }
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
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(mcp4_xv[v]);
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(mcp4_xv[v + 1]);
                float64_pair_t n0 = {(xf0.v1 * inv) * (1.0f + wf0.v1), (xf0.v2 * inv) * (1.0f + wf0.v2)};
                float64_pair_t n1 = {(xf1.v1 * inv) * (1.0f + wf1.v1), (xf1.v2 * inv) * (1.0f + wf1.v2)};
                const bfloat128 nb0 = v_convert_f32_to_bf16_all_b(n0);
                const bfloat128 nb1 = v_convert_f32_to_bf16_all_b(n1);
                int5 nc0 = {col0, t, 0, 0, 0}, nc1 = {col1, t, 0, 0, 0};
                v_bf16_st_tnsr(nc0, hn_out, nb0);
                v_bf16_st_tnsr(nc1, hn_out, nb1);
                mcp4_hn[gnv + v]     = nb0;
                mcp4_hn[gnv + v + 1] = nb1;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(nb0));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(nb1));
            }
        }

        // 3. Per-row FP8 quant directly from VLM
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = mcp4_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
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
            MCP4_PAIR256_2(mcp4_hn[p * 2] * iqb,       mcp4_hn[p * 2 + 1] * iqb,
                           mcp4_hn[(p + 1) * 2] * iqb, mcp4_hn[(p + 1) * 2 + 1] * iqb, q0, q1);
            int5 qa = {p << 8, t, 0, 0, 0}, qb = {(p + 1) << 8, t, 0, 0, 0};
            v_f8_st_tnsr(qa, hn_f8, q0);
            v_f8_st_tnsr(qb, hn_f8, q1);
        }
    }
}
