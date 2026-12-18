// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused Dual Wide-Residual Read + RMSNorm + FP8 Quant + F32 Router Cast!
// Replaces 3 sequential kernels (wide_read_norm_f8[attn], wide_read_norm_f8[sc], bf16_to_f32[xsc])
// and eliminates 1 SOB barrier on all 28 MoE blocks! Runs attn & sc in PARALLEL across 2*T TPCs.
// Tensors (dim 0 fastest):
//   streams   bf16 [3*H=9216, T]
//   attn_rl   f32  [3]
//   attn_nw   bf16 [H=3072]
//   sc_rl     f32  [3]
//   sc_nw     bf16 [H=3072]
//   x_bf      bf16 [H, T]
//   x_f8      f8   [H, T]
//   x_sc      f32  [1, T]
//   xsc_bf    bf16 [H, T]
//   xsc_f8    f8   [H, T]
//   xsc_sc    f32  [1, T]
//   xsc_f32   f32  [H, T]
// Scalar param (SRF 0): eps (float).
// Index space: [2 * T] (even wi = attn branch, odd wi = sc + f32 branch).
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_wrd_buf[24];

static inline void m5_wrd_one(tensor streams, tensor rl, tensor nw,
                              tensor out_bf, tensor out_f8, tensor out_sc,
                              tensor out_f32, int emit_f32, int t, float eps)
{
    const int H = 3072, NB = 24, NP = 12;
    int5 lc = {0, 0, 0, 0, 0};
    const float f0 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, rl)))); lc[0] = 1;
    const float f1 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, rl)))); lc[0] = 2;
    const float f2 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, rl))));
    const float64 vf0 = (float64)f0, vf1 = (float64)f1, vf2 = (float64)f2;
    const float inv_h = 1.0f / 3072.0f;

    float64 sq = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const int d = b << 7;
        int5 c0 = {d, t, 0, 0, 0}, c1 = {d + H, t, 0, 0, 0}, c2 = {d + 2 * H, t, 0, 0, 0};
        const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, streams, SW_L0CS));
        const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, streams, SW_L0CS));
        const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, streams, SW_L0CS));
        float64_pair_t mp;
        mp.v1 = v_f32_mac_b(x2.v1, vf2, v_f32_mac_b(x1.v1, vf1, x0.v1 * vf0));
        mp.v2 = v_f32_mac_b(x2.v2, vf2, v_f32_mac_b(x1.v2, vf1, x0.v2 * vf0));
        const bfloat128 mb = v_convert_f32_to_bf16_all_b(mp);
        m5_wrd_buf[b] = mb;
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);
        sq = v_f32_mac_b(mf.v1, mf.v1, sq);
        sq = v_f32_mac_b(mf.v2, mf.v2, sq);
    }
    const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);

    bfloat128 mx = (bfloat128)(bf16)0.0f;
    for (int b = 0; b < NB; ++b) {
        const int d = b << 7;
        int5 wc = {d, 0, 0, 0, 0};
        const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, nw, SW_L0CS));
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(m5_wrd_buf[b]);
        float64_pair_t op;
        op.v1 = (mf.v1 * inv_rms) * wf.v1;
        op.v2 = (mf.v2 * inv_rms) * wf.v2;
        const bfloat128 yb = v_convert_f32_to_bf16_all_b(op);
        m5_wrd_buf[b] = yb;
        mx = v_bf16_max_b(mx, v_bf16_abs_b(yb));
        int5 oc = {d, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, out_bf, yb);
        if (emit_f32) {
            const float64_pair_t lin = m5_bf16_to_f32_linear(yb);
            v_f32_st_tnsr(oc, out_f32, lin.v1);
            oc[0] = d + 64;
            v_f32_st_tnsr(oc, out_f32, lin.v2);
        }
    }

    const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
    const float64 mx64 = m5_r_max64(v_f32_max_b(mxf.v1, mxf.v2));
    const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
    const float64 inv_v = m5_recip64(sc_v);
    const float64_pair_t invp = {inv_v, inv_v};
    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

    int5 scc = {0, t, 0, 0, 0};
    v_f32_st_tnsr(scc, out_sc, sc_v);

    for (int p = 0; p < NP; ++p) {
        int5 oc = {p << 8, t, 0, 0, 0};
        v_f8_st_tnsr(oc, out_f8, m5_pack_f8_pair256(m5_wrd_buf[p * 2] * inv_b, m5_wrd_buf[p * 2 + 1] * inv_b));
    }
}

void main(tensor streams, tensor attn_rl, tensor attn_nw, tensor sc_rl, tensor sc_nw,
          tensor x_bf, tensor x_f8, tensor x_sc,
          tensor xsc_bf, tensor xsc_f8, tensor xsc_sc, tensor xsc_f32, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi >> 1;
        if ((wi & 1) == 0) {
            m5_wrd_one(streams, attn_rl, attn_nw, x_bf, x_f8, x_sc, xsc_f32, 0, t, eps);
        } else {
            m5_wrd_one(streams, sc_rl, sc_nw, xsc_bf, xsc_f8, xsc_sc, xsc_f32, 1, t, eps);
        }
    }
}
