// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused Hyper-Connection Residual Injection + Group RMSNorm (zero-spill, bit-exact to hc_inject + hc_norm!).
// Eliminates 48 TPC launches + 48 SOB barriers + 48 h_mid HBM/SRAM round-trips!
//   inj[g, t] = bf16(2.0f * sigmoid(inj_raw[g, t] * 0.25f))
//   h_out[g*2560 + c, t] = bf16(h[g*2560 + c, t] + bf16(y[c, t] * inj[g, t]))
//   hn_out[g*2560 + c, t] = bf16((f32(h_out) * rsqrt(mean(h_out^2) + eps)) * (1.0f + f32(norm_w)))
// Tensors (dim 0 fastest):
//   h       bf16 [10240, T]
//   y       bf16 [2560, T]
//   inj_raw bf16 [4, T]
//   norm_w  bf16 [10240]
//   h_out   bf16 [10240, T]
//   hn_out  bf16 [10240, T]
// Index space: flat [4 * T, 1] (DirectRuntime) OR 2D [1, T] (Synapse prefill: reads y ONCE + preloads norm_w in VLM). Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

__local__ bfloat128 hcin_xv[20];
__local__ bfloat128 hcin_yv[20];
__local__ bfloat128 hcin_nw[80];
__local__ bfloat128 hcin_wb[4];

#define HCIN_SIG4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
        const float64 xc0_ = v_f32_max_b(-v_f32_abs_b(X0), -87.0f);                                \
        const float64 xc1_ = v_f32_max_b(-v_f32_abs_b(X1), -87.0f);                                \
        const float64 xc2_ = v_f32_max_b(-v_f32_abs_b(X2), -87.0f);                                \
        const float64 xc3_ = v_f32_max_b(-v_f32_abs_b(X3), -87.0f);                                \
        const float64 t0_ = xc0_ * 1.4426950408889634f, t1_ = xc1_ * 1.4426950408889634f;          \
        const float64 t2_ = xc2_ * 1.4426950408889634f, t3_ = xc3_ * 1.4426950408889634f;          \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
        float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f;\
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);    \
        p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);    \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);    \
        p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);    \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);             \
        p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);             \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23), e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 e2_ = p2_ * as_float64((n2_ + 127) << 23), e3_ = p3_ * as_float64((n3_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_, d2_ = 1.0f + e2_, d3_ = 1.0f + e3_;      \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                               \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                               \
        float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                               \
        float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                               \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_);                            \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_);                            \
        r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_);                            \
        r2_ = r2_ * (2.0f - d2_ * r2_); r3_ = r3_ * (2.0f - d3_ * r3_);                            \
        (O0) = v_f32_sel_less_f32_b((X0), 0.0f, e0_ * r0_, r0_);                                   \
        (O1) = v_f32_sel_less_f32_b((X1), 0.0f, e1_ * r1_, r1_);                                   \
        (O2) = v_f32_sel_less_f32_b((X2), 0.0f, e2_ * r2_, r2_);                                   \
        (O3) = v_f32_sel_less_f32_b((X3), 0.0f, e3_ * r3_, r3_);                                   \
    } while (0)

static inline float64 hcin_sig_f32(float64 x) {
    const float64 xc = v_f32_max_b(-v_f32_abs_b(x), -87.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0555041087f;
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 e = p * as_float64((n + 127) << 23);
    const float64 d = 1.0f + e;
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(d));
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    return v_f32_sel_less_f32_b(x, 0.0f, e * r, r);
}

void main(tensor h, tensor y, tensor inj_raw, tensor norm_w, tensor h_out, tensor hn_out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(y, 0);        // 2048 or 2560
    const int NV     = H >> 7;                    // 16 or 20
    const int NV4    = NV << 2;                   // 64 or 80
    const float inv_gs = (H == 2048) ? (1.0f / 2048.0f) : (1.0f / 2560.0f);

    if (start[1] == 0 && end[1] == 1) {
        // Flat 1D grid [4*T, 1] (DirectRuntime T=1/8/16 and Synapse T=1)
        #pragma loop_unroll(1)
        for (int idx = start[0]; idx < end[0]; ++idx) {
            const int t    = idx >> 2;
            const int g    = idx & 3;
            const int base = g * H;

            int5 ic = {g, t, 0, 0, 0};
            const float64 r_raw = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
            const float64 s = hcin_sig_f32(r_raw);
            float64_pair_t wp = {2.0f * s, 2.0f * s};
            const bfloat128 wb = v_convert_f32_to_bf16_all_b(wp);

            float128 s0 = {0}, s1 = {0};
            int5 yc0 = {0, t, 0, 0, 0}, yc1 = {128, t, 0, 0, 0};
            int5 hc0 = {base, t, 0, 0, 0}, hc1 = {base + 128, t, 0, 0, 0};
            bfloat128 y0 = v_bf16_ld_tnsr_b(yc0, y, SW_L0CS), y1 = v_bf16_ld_tnsr_b(yc1, y, SW_L0CS);
            bfloat128 h0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS), h1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);

            #pragma loop_unroll(1)
            for (int v = 0; v < NV; v += 4) {
                const int c0 = v << 7;
                yc0[0] = c0 + 256; yc1[0] = c0 + 384;
                hc0[0] = base + c0 + 256; hc1[0] = base + c0 + 384;
                const bfloat128 y2 = v_bf16_ld_tnsr_b(yc0, y, SW_L0CS), y3 = v_bf16_ld_tnsr_b(yc1, y, SW_L0CS);
                const bfloat128 h2 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS), h3 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);

                const bfloat128 o0 = v_bf16_add_b(h0, v_bf16_mul_b(y0, wb));
                const bfloat128 o1 = v_bf16_add_b(h1, v_bf16_mul_b(y1, wb));
                hcin_xv[v] = o0; hcin_xv[v + 1] = o1;
                int5 oc0 = {base + c0, t, 0, 0, 0}, oc1 = {base + c0 + 128, t, 0, 0, 0};
                v_bf16_st_tnsr(oc0, h_out, o0);
                v_bf16_st_tnsr(oc1, h_out, o1);
                s0 = v_bf16_mac_acc32_b(o0, o0, s0, 0);
                s1 = v_bf16_mac_acc32_b(o1, o1, s1, 0);

                if (v + 4 < NV) {
                    yc0[0] = c0 + 512; yc1[0] = c0 + 640;
                    hc0[0] = base + c0 + 512; hc1[0] = base + c0 + 640;
                    y0 = v_bf16_ld_tnsr_b(yc0, y, SW_L0CS); y1 = v_bf16_ld_tnsr_b(yc1, y, SW_L0CS);
                    h0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS); h1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
                }
                const bfloat128 o2 = v_bf16_add_b(h2, v_bf16_mul_b(y2, wb));
                const bfloat128 o3 = v_bf16_add_b(h3, v_bf16_mul_b(y3, wb));
                hcin_xv[v + 2] = o2; hcin_xv[v + 3] = o3;
                oc0[0] = base + c0 + 256; oc1[0] = base + c0 + 384;
                v_bf16_st_tnsr(oc0, h_out, o2);
                v_bf16_st_tnsr(oc1, h_out, o3);
                s0 = v_bf16_mac_acc32_b(o2, o2, s0, 0);
                s1 = v_bf16_mac_acc32_b(o3, o3, s1, 0);
            }

            const float64 tot = (s0.v1 + s0.v2) + (s1.v1 + s1.v2);
            const float64 inv = positive_rsqrt(row_sum(tot) * inv_gs + eps);

            #pragma loop_unroll(1)
            for (int i = 0; i < NV; i += 2) {
                const int col0 = base + (i << 7), col1 = col0 + 128;
                int5 wc0 = {col0, 0, 0, 0, 0}, wc1 = {col1, 0, 0, 0, 0};
                const float64_pair_t wf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, norm_w));
                const float64_pair_t wf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, norm_w));
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(hcin_xv[i]);
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(hcin_xv[i + 1]);
                float64_pair_t n0 = {(xf0.v1 * inv) * (1.0f + wf0.v1), (xf0.v2 * inv) * (1.0f + wf0.v2)};
                float64_pair_t n1 = {(xf1.v1 * inv) * (1.0f + wf1.v1), (xf1.v2 * inv) * (1.0f + wf1.v2)};
                int5 nc0 = {col0, t, 0, 0, 0}, nc1 = {col1, t, 0, 0, 0};
                v_bf16_st_tnsr(nc0, hn_out, v_convert_f32_to_bf16_all_b(n0));
                v_bf16_st_tnsr(nc1, hn_out, v_convert_f32_to_bf16_all_b(n1));
            }
        }
        return;
    }

    // 2D grid [1, T] (Synapse prefill): preload ALL 4 groups of norm_w ONCE into 20 KiB VLM,
    // read y ONCE per token into 5 KiB VLM, zero-spill 4-way Pass 1 + zero-spill 2-wide Pass 2!
    for (int i = 0; i < NV4; i += 4) {
        int5 w0 = {i << 7, 0, 0, 0, 0}, w1 = {(i + 1) << 7, 0, 0, 0, 0};
        int5 w2 = {(i + 2) << 7, 0, 0, 0, 0}, w3 = {(i + 3) << 7, 0, 0, 0, 0};
        hcin_nw[i]     = v_bf16_ld_tnsr_b(w0, norm_w);
        hcin_nw[i + 1] = v_bf16_ld_tnsr_b(w1, norm_w);
        hcin_nw[i + 2] = v_bf16_ld_tnsr_b(w2, norm_w);
        hcin_nw[i + 3] = v_bf16_ld_tnsr_b(w3, norm_w);
    }

    #pragma loop_unroll(1)
    for (int t = start[1]; t < end[1]; ++t) {
        #pragma loop_unroll(1)
        for (int v = 0; v < NV; v += 4) {
            const int c0 = v << 7;
            int5 yc0 = {c0, t, 0, 0, 0}, yc1 = {c0 + 128, t, 0, 0, 0};
            int5 yc2 = {c0 + 256, t, 0, 0, 0}, yc3 = {c0 + 384, t, 0, 0, 0};
            hcin_yv[v]     = v_bf16_ld_tnsr_b(yc0, y, SW_L0CS);
            hcin_yv[v + 1] = v_bf16_ld_tnsr_b(yc1, y, SW_L0CS);
            hcin_yv[v + 2] = v_bf16_ld_tnsr_b(yc2, y, SW_L0CS);
            hcin_yv[v + 3] = v_bf16_ld_tnsr_b(yc3, y, SW_L0CS);
        }

        int5 ic = {0, t, 0, 0, 0};
        const float64 ir0 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        ic[0] = 1; const float64 ir1 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        ic[0] = 2; const float64 ir2 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        ic[0] = 3; const float64 ir3 = (float64)((float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw)) * 0.25f);
        float64 sg0, sg1, sg2, sg3;
        HCIN_SIG4_F32(ir0, ir1, ir2, ir3, sg0, sg1, sg2, sg3);
        float64_pair_t wp;
        wp.v1 = 2.0f * sg0; wp.v2 = wp.v1; hcin_wb[0] = v_convert_f32_to_bf16_all_b(wp);
        wp.v1 = 2.0f * sg1; wp.v2 = wp.v1; hcin_wb[1] = v_convert_f32_to_bf16_all_b(wp);
        wp.v1 = 2.0f * sg2; wp.v2 = wp.v1; hcin_wb[2] = v_convert_f32_to_bf16_all_b(wp);
        wp.v1 = 2.0f * sg3; wp.v2 = wp.v1; hcin_wb[3] = v_convert_f32_to_bf16_all_b(wp);

        #pragma loop_unroll(1)
        for (int g = 0; g < 4; ++g) {
            const int base = g * H;
            const int woff = g * NV;
            const bfloat128 wb = hcin_wb[g];

            float128 s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
            int5 hc0 = {base, t, 0, 0, 0}, hc1 = {base + 128, t, 0, 0, 0};
            int5 hc2 = {base + 256, t, 0, 0, 0}, hc3 = {base + 384, t, 0, 0, 0};
            bfloat128 h0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS), h1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
            bfloat128 h2 = v_bf16_ld_tnsr_b(hc2, h, SW_L0CS), h3 = v_bf16_ld_tnsr_b(hc3, h, SW_L0CS);

            #pragma loop_unroll(1)
            for (int v = 0; v < NV - 4; v += 4) {
                const int nb = base + ((v + 4) << 7);
                hc0[0] = nb; hc1[0] = nb + 128; hc2[0] = nb + 256; hc3[0] = nb + 384;
                const bfloat128 nh0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS), nh1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
                const bfloat128 nh2 = v_bf16_ld_tnsr_b(hc2, h, SW_L0CS), nh3 = v_bf16_ld_tnsr_b(hc3, h, SW_L0CS);

                const bfloat128 o0 = v_bf16_add_b(h0, v_bf16_mul_b(hcin_yv[v],     wb));
                const bfloat128 o1 = v_bf16_add_b(h1, v_bf16_mul_b(hcin_yv[v + 1], wb));
                const bfloat128 o2 = v_bf16_add_b(h2, v_bf16_mul_b(hcin_yv[v + 2], wb));
                const bfloat128 o3 = v_bf16_add_b(h3, v_bf16_mul_b(hcin_yv[v + 3], wb));
                hcin_xv[v] = o0; hcin_xv[v + 1] = o1; hcin_xv[v + 2] = o2; hcin_xv[v + 3] = o3;
                const int ob = base + (v << 7);
                int5 oc0 = {ob, t, 0, 0, 0}, oc1 = {ob + 128, t, 0, 0, 0};
                int5 oc2 = {ob + 256, t, 0, 0, 0}, oc3 = {ob + 384, t, 0, 0, 0};
                v_bf16_st_tnsr(oc0, h_out, o0); v_bf16_st_tnsr(oc1, h_out, o1);
                v_bf16_st_tnsr(oc2, h_out, o2); v_bf16_st_tnsr(oc3, h_out, o3);
                s0 = v_bf16_mac_acc32_b(o0, o0, s0, 0); s1 = v_bf16_mac_acc32_b(o1, o1, s1, 0);
                s2 = v_bf16_mac_acc32_b(o2, o2, s2, 0); s3 = v_bf16_mac_acc32_b(o3, o3, s3, 0);
                h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
            }
            {
                const int vl = NV - 4;
                const bfloat128 o0 = v_bf16_add_b(h0, v_bf16_mul_b(hcin_yv[vl],     wb));
                const bfloat128 o1 = v_bf16_add_b(h1, v_bf16_mul_b(hcin_yv[vl + 1], wb));
                const bfloat128 o2 = v_bf16_add_b(h2, v_bf16_mul_b(hcin_yv[vl + 2], wb));
                const bfloat128 o3 = v_bf16_add_b(h3, v_bf16_mul_b(hcin_yv[vl + 3], wb));
                hcin_xv[vl] = o0; hcin_xv[vl + 1] = o1; hcin_xv[vl + 2] = o2; hcin_xv[vl + 3] = o3;
                const int ob = base + (vl << 7);
                int5 oc0 = {ob, t, 0, 0, 0}, oc1 = {ob + 128, t, 0, 0, 0};
                int5 oc2 = {ob + 256, t, 0, 0, 0}, oc3 = {ob + 384, t, 0, 0, 0};
                v_bf16_st_tnsr(oc0, h_out, o0); v_bf16_st_tnsr(oc1, h_out, o1);
                v_bf16_st_tnsr(oc2, h_out, o2); v_bf16_st_tnsr(oc3, h_out, o3);
                s0 = v_bf16_mac_acc32_b(o0, o0, s0, 0); s1 = v_bf16_mac_acc32_b(o1, o1, s1, 0);
                s2 = v_bf16_mac_acc32_b(o2, o2, s2, 0); s3 = v_bf16_mac_acc32_b(o3, o3, s3, 0);
            }

            const float64 tot = ((s0.v1 + s0.v2) + (s1.v1 + s1.v2)) + ((s2.v1 + s2.v2) + (s3.v1 + s3.v2));
            const float64 inv = positive_rsqrt(row_sum(tot) * inv_gs + eps);

            // 4-way interleaved Pass 2 (hcin_wb in VLM frees 4 VRF regs, 40 VRF regs total -> 0 spills!)
            #pragma loop_unroll(1)
            for (int i = 0; i < NV; i += 4) {
                const float128 xf0 = v_convert_bf16_to_f32_all_b(hcin_xv[i]);
                const float128 xf1 = v_convert_bf16_to_f32_all_b(hcin_xv[i + 1]);
                const float128 xf2 = v_convert_bf16_to_f32_all_b(hcin_xv[i + 2]);
                const float128 xf3 = v_convert_bf16_to_f32_all_b(hcin_xv[i + 3]);
                const float128 wf0 = v_convert_bf16_to_f32_all_b(hcin_nw[woff + i]);
                const float128 wf1 = v_convert_bf16_to_f32_all_b(hcin_nw[woff + i + 1]);
                const float128 wf2 = v_convert_bf16_to_f32_all_b(hcin_nw[woff + i + 2]);
                const float128 wf3 = v_convert_bf16_to_f32_all_b(hcin_nw[woff + i + 3]);
                float64_pair_t n0 = {(xf0.v1 * inv) * (1.0f + wf0.v1), (xf0.v2 * inv) * (1.0f + wf0.v2)};
                float64_pair_t n1 = {(xf1.v1 * inv) * (1.0f + wf1.v1), (xf1.v2 * inv) * (1.0f + wf1.v2)};
                float64_pair_t n2 = {(xf2.v1 * inv) * (1.0f + wf2.v1), (xf2.v2 * inv) * (1.0f + wf2.v2)};
                float64_pair_t n3 = {(xf3.v1 * inv) * (1.0f + wf3.v1), (xf3.v2 * inv) * (1.0f + wf3.v2)};
                const int ob = base + (i << 7);
                int5 nc0 = {ob, t, 0, 0, 0}, nc1 = {ob + 128, t, 0, 0, 0};
                int5 nc2 = {ob + 256, t, 0, 0, 0}, nc3 = {ob + 384, t, 0, 0, 0};
                v_bf16_st_tnsr(nc0, hn_out, v_convert_f32_to_bf16_all_b(n0));
                v_bf16_st_tnsr(nc1, hn_out, v_convert_f32_to_bf16_all_b(n1));
                v_bf16_st_tnsr(nc2, hn_out, v_convert_f32_to_bf16_all_b(n2));
                v_bf16_st_tnsr(nc3, hn_out, v_convert_f32_to_bf16_all_b(n3));
            }
        }
    }
}
