// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Fused Wide-Residual Read + RMSNorm + Dynamic FP8 E4M3 Quantization (LUT-free, VLM-cached).
// Precomputed butterfly masks + SW_L0CS on streaming input (norm_w stays L0-cached across all T tokens!).
// Emits BOTH out_bf16 (for F32 router / BF16 wdb / indexer LayerNorm) AND (out_f8, out_sc) for FP8 MME GEMMs!
// Tensors (dim 0 fastest):
//   streams    bf16 [3*H=9216, T]
//   read_logit f32  [3]
//   norm_w     bf16 [H=3072]       (H % 256 == 0, H <= 4096)
//   out_bf16   bf16 [H=3072, T]
//   out_f8     f8   [H=3072, T]
//   out_sc     f32  [1, T]
// Scalar param (SRF 0): eps (float).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_wrnf8_buf[32];

void main(tensor streams, tensor read_logit, tensor norm_w, tensor out_bf16, tensor out_f8, tensor out_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(out_bf16, 0);
    const int NB = H >> 7;   // 3072 / 128 = 24
    const int NP = H >> 8;   // 3072 / 256 = 12

    int5 lc = {0, 0, 0, 0, 0};
    const float f0 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    lc[0] = 1;
    const float f1 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    lc[0] = 2;
    const float f2 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    const float64 vf0 = (float64)f0, vf1 = (float64)f1, vf2 = (float64)f2;
    const float inv_h = ink_srecip((float)H);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 sq = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 c0 = {d,         t, 0, 0, 0};
            int5 c1c = {d + H,     t, 0, 0, 0};
            int5 c2c = {d + 2 * H, t, 0, 0, 0};
            const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0,  streams, SW_L0CS));
            const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, streams, SW_L0CS));
            const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2c, streams, SW_L0CS));
            float64_pair_t mp;
            mp.v1 = v_f32_mac_b(x2.v1, vf2, v_f32_mac_b(x1.v1, vf1, x0.v1 * vf0));
            mp.v2 = v_f32_mac_b(x2.v2, vf2, v_f32_mac_b(x1.v2, vf1, x0.v2 * vf0));
            const bfloat128 mb = v_convert_f32_to_bf16_all_b(mp);
            m5_wrnf8_buf[b] = mb;
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);
            sq = v_f32_mac_b(mf.v1, mf.v1, sq);
            sq = v_f32_mac_b(mf.v2, mf.v2, sq);
        }
        sq += v_f32_mov_dual_group_all_b(sq, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
        sq += v_f32_mov_dual_group_all_b(sq, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
        sq += v_f32_mov_group_b(sq, 0xffffffff, 63, 0);
        sq += v_f32_shuffle_b(sq, c4, 0, sq);
        sq += v_f32_shuffle_b(sq, c2, 0, sq);
        sq += v_f32_shuffle_b(sq, c1, 0, sq);
        const float64 inv_rms = m5_rsqrt64(sq * inv_h + eps);

        bfloat128 mx = (bfloat128)(bf16)0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(m5_wrnf8_buf[b]);
            float64_pair_t op;
            op.v1 = (mf.v1 * inv_rms) * wf.v1;
            op.v2 = (mf.v2 * inv_rms) * wf.v2;
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(op);
            m5_wrnf8_buf[b] = yb;
            mx = v_bf16_max_b(mx, v_bf16_abs_b(yb));
            int5 oc = {d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out_bf16, yb);
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
        float64 mx64 = v_f32_max_b(mxf.v1, mxf.v2);
        mx64 = v_f32_max_b(mx64, v_f32_mov_dual_group_all_b(mx64, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
        mx64 = v_f32_max_b(mx64, v_f32_mov_dual_group_all_b(mx64, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
        mx64 = v_f32_max_b(mx64, v_f32_mov_group_b(mx64, 0xffffffff, 63, 0));
        mx64 = v_f32_max_b(mx64, v_f32_shuffle_b(mx64, c4, 0, mx64));
        mx64 = v_f32_max_b(mx64, v_f32_shuffle_b(mx64, c2, 0, mx64));
        mx64 = v_f32_max_b(mx64, v_f32_shuffle_b(mx64, c1, 0, mx64));

        const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_v = m5_recip64(sc_v);
        const float64_pair_t invp = {inv_v, inv_v};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, out_sc, sc_v);

        for (int p = 0; p < NP; ++p) {
            int5 oc = {p << 8, t, 0, 0, 0};
            v_f8_st_tnsr(oc, out_f8, m5_pack_f8_pair256(m5_wrnf8_buf[p * 2] * inv_b, m5_wrnf8_buf[p * 2 + 1] * inv_b));
        }
    }
}
