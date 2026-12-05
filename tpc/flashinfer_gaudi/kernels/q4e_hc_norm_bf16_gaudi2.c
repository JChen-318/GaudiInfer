// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp group RMSNorm (G groups of GS elements; default 4 x 2560 = 10240) with BF16 (1 + weight) in F32.
// LUT-free (Direct & Synapse safe). Matches Qwen4ExpTextRMSNorm bit-for-bit:
//   out = bf16((x_f32 * rsqrt(mean(x_f32^2) + eps)) * (1.0f + w_f32))
// Preloads (1 + w) ONCE per group into VLM + zero-spill 4-way SWP in pass 1 + zero-spill 2-wide pass 2!
// Tensors (dim 0 fastest): x bf16 [G*GS, T], w bf16 [G*GS], out bf16 [G*GS, T].
// Index space: [G, T] or flat [G*T, 1]. Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

#define MAX_NVEC 20
__local__ bfloat128 xv[MAX_NVEC];
__local__ float128  wv[MAX_NVEC];

void main(tensor x, tensor w, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int total = get_dim_size(x, 0);
    const int G = (total == 10240 || total == 8192) ? 4 : 1;
    const int GS = total / G;
    const int nvec = GS >> 7;
    const float inv_gs = ink_srecip((float)GS);

    const int T = get_dim_size(x, 1);
    const bool flat = (T > 1 && start[1] == 0 && end[1] == 1 && (end[0] > G || start[0] > 0));
    if (flat) {
        for (int idx = start[0]; idx < end[0]; ++idx) {
            const int t = idx / G;
            const int g = idx - t * G;
            const int base = g * GS;
            float128 s0 = {0}, s1 = {0};
            int5 xc = {base, t, 0, 0, 0};
            int v = 0;
            for (; v + 1 < nvec; v += 2) {
                xc[0] = base + (v << 7);
                const bfloat128 a = v_bf16_ld_tnsr_b(xc, x);
                xc[0] = base + ((v + 1) << 7);
                const bfloat128 b = v_bf16_ld_tnsr_b(xc, x);
                xv[v] = a; xv[v + 1] = b;
                s0 = v_bf16_mac_acc32_b(a, a, s0, 0);
                s1 = v_bf16_mac_acc32_b(b, b, s1, 0);
            }
            if (v < nvec) {
                xc[0] = base + (v << 7);
                const bfloat128 a = v_bf16_ld_tnsr_b(xc, x);
                xv[v] = a;
                s0 = v_bf16_mac_acc32_b(a, a, s0, 0);
            }
            const float64 r = positive_rsqrt(row_sum((s0.v1 + s0.v2) + (s1.v1 + s1.v2)) * inv_gs + eps);
            int i = 0;
            for (; i + 1 < nvec; i += 2) {
                const int col0 = base + (i << 7), col1 = col0 + 128;
                int5 wc0 = {col0, 0, 0, 0, 0}, wc1 = {col1, 0, 0, 0, 0};
                const float64_pair_t wf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, w));
                const float64_pair_t wf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, w));
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(xv[i]);
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(xv[i + 1]);
                float64_pair_t y0, y1;
                y0.v1 = (xf0.v1 * r) * (1.0f + wf0.v1); y0.v2 = (xf0.v2 * r) * (1.0f + wf0.v2);
                y1.v1 = (xf1.v1 * r) * (1.0f + wf1.v1); y1.v2 = (xf1.v2 * r) * (1.0f + wf1.v2);
                int5 oc0 = {col0, t, 0, 0, 0}, oc1 = {col1, t, 0, 0, 0};
                v_bf16_st_tnsr(oc0, out, v_convert_f32_to_bf16_all_b(y0));
                v_bf16_st_tnsr(oc1, out, v_convert_f32_to_bf16_all_b(y1));
            }
            if (i < nvec) {
                const int col = base + (i << 7);
                int5 wc = {col, 0, 0, 0, 0};
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xv[i]);
                float64_pair_t y;
                y.v1 = (xf.v1 * r) * (1.0f + wf.v1); y.v2 = (xf.v2 * r) * (1.0f + wf.v2);
                int5 oc = {col, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(y));
            }
        }
        return;
    }

    // Outer loop over group g: preload (1.0f + w) ONCE into VLM across all tokens [start[1], end[1])!
    for (int g = start[0]; g < end[0]; ++g) {
        const int base = g * GS;
        for (int i = 0; i < nvec; ++i) {
            int5 wc = {base + (i << 7), 0, 0, 0, 0};
            float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w));
            wf.v1 += 1.0f;
            wf.v2 += 1.0f;
            wv[i] = wf;
        }
        if (nvec == 20 || nvec == 16) {
            // Unrolled 4-way SWP pass 1 + 4-way interleaved pass 2 for GS=2560 (nvec=20) or GS=2048 (nvec=16)!
            #pragma loop_unroll(1)
            for (int t = start[1]; t < end[1]; ++t) {
                float128 s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
                int5 c0 = {base, t, 0, 0, 0}, c1 = {base + 128, t, 0, 0, 0};
                int5 c2 = {base + 256, t, 0, 0, 0}, c3 = {base + 384, t, 0, 0, 0};
                bfloat128 a0 = v_bf16_ld_tnsr_b(c0, x, SW_L0CS), a1 = v_bf16_ld_tnsr_b(c1, x, SW_L0CS);
                bfloat128 a2 = v_bf16_ld_tnsr_b(c2, x, SW_L0CS), a3 = v_bf16_ld_tnsr_b(c3, x, SW_L0CS);
                #pragma loop_unroll(1)
                for (int v = 0; v < nvec - 4; v += 4) {
                    const int nb = base + ((v + 4) << 7);
                    c0[0] = nb; c1[0] = nb + 128; c2[0] = nb + 256; c3[0] = nb + 384;
                    const bfloat128 n0 = v_bf16_ld_tnsr_b(c0, x, SW_L0CS), n1 = v_bf16_ld_tnsr_b(c1, x, SW_L0CS);
                    const bfloat128 n2 = v_bf16_ld_tnsr_b(c2, x, SW_L0CS), n3 = v_bf16_ld_tnsr_b(c3, x, SW_L0CS);
                    xv[v] = a0; xv[v + 1] = a1; xv[v + 2] = a2; xv[v + 3] = a3;
                    s0 = v_bf16_mac_acc32_b(a0, a0, s0, 0);
                    s1 = v_bf16_mac_acc32_b(a1, a1, s1, 0);
                    s2 = v_bf16_mac_acc32_b(a2, a2, s2, 0);
                    s3 = v_bf16_mac_acc32_b(a3, a3, s3, 0);
                    a0 = n0; a1 = n1; a2 = n2; a3 = n3;
                }
                xv[nvec - 4] = a0; xv[nvec - 3] = a1; xv[nvec - 2] = a2; xv[nvec - 1] = a3;
                s0 = v_bf16_mac_acc32_b(a0, a0, s0, 0);
                s1 = v_bf16_mac_acc32_b(a1, a1, s1, 0);
                s2 = v_bf16_mac_acc32_b(a2, a2, s2, 0);
                s3 = v_bf16_mac_acc32_b(a3, a3, s3, 0);

                const float64 tot = ((s0.v1 + s0.v2) + (s1.v1 + s1.v2)) + ((s2.v1 + s2.v2) + (s3.v1 + s3.v2));
                const float64 r = positive_rsqrt(row_sum(tot) * inv_gs + eps);

                #pragma loop_unroll(1)
                for (int i = 0; i < nvec; i += 4) {
                    const float128 xf0 = v_convert_bf16_to_f32_all_b(xv[i]);
                    const float128 xf1 = v_convert_bf16_to_f32_all_b(xv[i + 1]);
                    const float128 xf2 = v_convert_bf16_to_f32_all_b(xv[i + 2]);
                    const float128 xf3 = v_convert_bf16_to_f32_all_b(xv[i + 3]);
                    const float128 wf0 = wv[i], wf1 = wv[i + 1], wf2 = wv[i + 2], wf3 = wv[i + 3];
                    float64_pair_t y0, y1, y2, y3;
                    y0.v1 = (xf0.v1 * r) * wf0.v1; y0.v2 = (xf0.v2 * r) * wf0.v2;
                    y1.v1 = (xf1.v1 * r) * wf1.v1; y1.v2 = (xf1.v2 * r) * wf1.v2;
                    y2.v1 = (xf2.v1 * r) * wf2.v1; y2.v2 = (xf2.v2 * r) * wf2.v2;
                    y3.v1 = (xf3.v1 * r) * wf3.v1; y3.v2 = (xf3.v2 * r) * wf3.v2;
                    const int ob = base + (i << 7);
                    int5 o0 = {ob, t, 0, 0, 0}, o1 = {ob + 128, t, 0, 0, 0};
                    int5 o2 = {ob + 256, t, 0, 0, 0}, o3 = {ob + 384, t, 0, 0, 0};
                    v_bf16_st_tnsr(o0, out, v_convert_f32_to_bf16_all_b(y0));
                    v_bf16_st_tnsr(o1, out, v_convert_f32_to_bf16_all_b(y1));
                    v_bf16_st_tnsr(o2, out, v_convert_f32_to_bf16_all_b(y2));
                    v_bf16_st_tnsr(o3, out, v_convert_f32_to_bf16_all_b(y3));
                }
            }
        } else {
            for (int t = start[1]; t < end[1]; ++t) {
                float128 s0 = {0};
                for (int v = 0; v < nvec; ++v) {
                    int5 xc = {base + (v << 7), t, 0, 0, 0};
                    const bfloat128 a = v_bf16_ld_tnsr_b(xc, x);
                    xv[v] = a;
                    s0 = v_bf16_mac_acc32_b(a, a, s0, 0);
                }
                const float64 r = positive_rsqrt(row_sum(s0.v1 + s0.v2) * inv_gs + eps);
                for (int i = 0; i < nvec; ++i) {
                    const float128 xf = v_convert_bf16_to_f32_all_b(xv[i]);
                    const float128 wf = wv[i];
                    float64_pair_t y;
                    y.v1 = (xf.v1 * r) * wf.v1; y.v2 = (xf.v2 * r) * wf.v2;
                    int5 oc = {base + (i << 7), t, 0, 0, 0};
                    v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(y));
                }
            }
        }
    }
}
