// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused FP8 MME Epilogue Rescale + HC Residual Injection + Group RMSNorm + Per-Row FP8 Quant!
// Reads y_raw [2560, t] ONCE per token into 5 KiB VLM (4x fewer y_raw + w_sint loads!), injects all 4 HC streams,
// writes h_out, hn_out, AND quantizes hn [10240, t] -> hn_f8 + hn_sc directly from VLM (ZERO extra launches!).
// Tensors (dim 0 fastest):
//   h       bf16 [10240, T]
//   y_raw   bf16 [2560, T]
//   x_sc    f32  [64, T]       (may alias hn_sc; read once before overwrite!)
//   w_sint  f32  [2560]
//   inj_raw bf16 [4, T]
//   norm_w  bf16 [10240]
//   h_out   bf16 [10240, T]
//   hn_out  bf16 [10240, T]
//   hn_f8   f8   [10240, T]
//   hn_sc   f32  [64, T]
// Index space: [T]. Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

__local__ bfloat128 hcinq_y[20];
__local__ bfloat128 hcinq_xv[20];
__local__ bfloat128 hcinq_hn[80];

static inline float64 hcinq_sig_f32(float64 x) {
    const float64 xc = v_f32_max_b(-v_f32_abs_b(x), -87.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 e = p * as_float64((n + 127) << 23);
    const float64 d = 1.0f + e;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    return v_f32_sel_less_f32_b(x, 0.0f, e * r, r);
}

static inline float64 hcinq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

#define HCINQ_PAIR256_2(A0, B0, A1, B1, OUT0, OUT1) do {                                           \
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

void main(tensor h, tensor y_raw, tensor x_sc, tensor w_sint, tensor inj_raw, tensor norm_w,
          tensor h_out, tensor hn_out, tensor hn_f8, tensor hn_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H  = get_dim_size(y_raw, 0);
    const int NV = H >> 7;
    const int NP4 = NV << 1;
    const float inv_gs = (H == 2048) ? (1.0f / 2048.0f) : (1.0f / 2560.0f);

    const int64 ilanes = (int64)read_lane_id_4b_b();
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    bfloat128 inj_b[4];

    for (int t = start[0]; t < end[0]; ++t) {
        int5 xsc_c = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xsc_c, x_sc));
        // Vectorize all 4 HC inject sigmoids into ONE single vector call!
        float64 r_vec = 0.0f;
        for (int g = 0; g < 4; ++g) {
            int5 ic = {g, t, 0, 0, 0};
            const float rv = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f;
            r_vec = v_f32_sel_eq_i32_b(ilanes & 7, g, (float64)rv, r_vec);
        }
        const float64 s2_vec = 2.0f * hcinq_sig_f32(r_vec);
        for (int g = 0; g < 4; ++g) {
            const float64 sg = v_f32_shuffle_b(s2_vec, (uchar256)(unsigned char)(0x80 | g), 0, s2_vec);
            float64_pair_t wp = {sg, sg};
            inj_b[g] = v_convert_f32_to_bf16_all_b(wp);
        }

        // 1. Rescale y_raw[0..H-1, t] ONCE into VLM (SWP loads)!
        {
            int5 yc0 = {0, t, 0, 0, 0}, yc1 = {128, t, 0, 0, 0};
            int5 s0a = {0, 0, 0, 0, 0}, s0b = {64, 0, 0, 0, 0}, s1a = {128, 0, 0, 0, 0}, s1b = {192, 0, 0, 0, 0};
            bfloat128 yb0 = v_bf16_ld_tnsr_b(yc0, y_raw, SW_L0CS), yb1 = v_bf16_ld_tnsr_b(yc1, y_raw, SW_L0CS);
            float64 ws0a = v_f32_ld_tnsr_b(s0a, w_sint, SW_L0CS), ws0b = v_f32_ld_tnsr_b(s0b, w_sint, SW_L0CS);
            float64 ws1a = v_f32_ld_tnsr_b(s1a, w_sint, SW_L0CS), ws1b = v_f32_ld_tnsr_b(s1b, w_sint, SW_L0CS);
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; v += 2) {
                const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(yb0);
                const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(yb1);
                const float64_pair_t of0 = {yf0.v1 * (ws0a * xs), yf0.v2 * (ws0b * xs)};
                const float64_pair_t of1 = {yf1.v1 * (ws1a * xs), yf1.v2 * (ws1b * xs)};
                if (v + 2 < NV) {
                    const int nc0 = (v + 2) << 7, nc1 = nc0 + 128;
                    yc0[0] = nc0; yc1[0] = nc1;
                    s0a[0] = nc0; s0b[0] = nc0 + 64; s1a[0] = nc1; s1b[0] = nc1 + 64;
                    yb0 = v_bf16_ld_tnsr_b(yc0, y_raw, SW_L0CS); yb1 = v_bf16_ld_tnsr_b(yc1, y_raw, SW_L0CS);
                    ws0a = v_f32_ld_tnsr_b(s0a, w_sint, SW_L0CS); ws0b = v_f32_ld_tnsr_b(s0b, w_sint, SW_L0CS);
                    ws1a = v_f32_ld_tnsr_b(s1a, w_sint, SW_L0CS); ws1b = v_f32_ld_tnsr_b(s1b, w_sint, SW_L0CS);
                }
                hcinq_y[v]     = v_convert_f32_to_bf16_all_b(of0);
                hcinq_y[v + 1] = v_convert_f32_to_bf16_all_b(of1);
            }
        }

        // 2. Inject all 4 HC streams + RMSNorm + cache hn in VLM + track max!
        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        #pragma loop_unroll(1)
        for (int g = 0; g < 4; ++g) {
            const int base = g * H;
            const int gnv  = g * NV;
            const bfloat128 wb = inj_b[g];
            float128 s0 = {0}, s1 = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; v += 2) {
                const int col0 = base + (v << 7), col1 = col0 + 128;
                int5 hc0 = {col0, t, 0, 0, 0}, hc1 = {col1, t, 0, 0, 0};
                const bfloat128 h0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS);
                const bfloat128 h1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
                const bfloat128 o0 = v_bf16_add_b(h0, v_bf16_mul_b(hcinq_y[v],     wb));
                const bfloat128 o1 = v_bf16_add_b(h1, v_bf16_mul_b(hcinq_y[v + 1], wb));
                hcinq_xv[v] = o0; hcinq_xv[v + 1] = o1;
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
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(hcinq_xv[v]);
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(hcinq_xv[v + 1]);
                float64_pair_t n0 = {(xf0.v1 * inv) * (1.0f + wf0.v1), (xf0.v2 * inv) * (1.0f + wf0.v2)};
                float64_pair_t n1 = {(xf1.v1 * inv) * (1.0f + wf1.v1), (xf1.v2 * inv) * (1.0f + wf1.v2)};
                const bfloat128 nb0 = v_convert_f32_to_bf16_all_b(n0);
                const bfloat128 nb1 = v_convert_f32_to_bf16_all_b(n1);
                int5 nc0 = {col0, t, 0, 0, 0}, nc1 = {col1, t, 0, 0, 0};
                v_bf16_st_tnsr(nc0, hn_out, nb0);
                v_bf16_st_tnsr(nc1, hn_out, nb1);
                hcinq_hn[gnv + v]     = nb0;
                hcinq_hn[gnv + v + 1] = nb1;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(nb0));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(nb1));
            }
        }

        // 3. Per-row FP8 quant of hn [10240, t] directly from VLM -> ZERO extra launch!
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = hcinq_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 scv = (mx64 + 1e-8f) * (1.0f / 240.0f);
        float64 invq = as_float64((int64)0x7ef311c3 - as_int64(scv));
        invq = invq * (2.0f - scv * invq);
        invq = invq * (2.0f - scv * invq);
        invq = invq * (2.0f - scv * invq);
        const float64_pair_t iqp = {invq, invq};
        const bfloat128 iqb = v_convert_f32_to_bf16_all_b(iqp);
        v_f32_st_tnsr(xsc_c, hn_sc, scv);
        #pragma loop_unroll(1)
        for (int p = 0; p < NP4; p += 2) {
            minifloat256 q0, q1;
            HCINQ_PAIR256_2(hcinq_hn[p * 2] * iqb,       hcinq_hn[p * 2 + 1] * iqb,
                            hcinq_hn[(p + 1) * 2] * iqb, hcinq_hn[(p + 1) * 2 + 1] * iqb, q0, q1);
            int5 qa = {p << 8, t, 0, 0, 0}, qb = {(p + 1) << 8, t, 0, 0, 0};
            v_f8_st_tnsr(qa, hn_f8, q0);
            v_f8_st_tnsr(qb, hn_f8, q1);
        }
    }
}
