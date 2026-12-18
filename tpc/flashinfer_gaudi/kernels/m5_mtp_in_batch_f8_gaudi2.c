// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Batched Multi-Slot MTP Input Projection Prep (LUT-free, VLM-cached):
//   cat(RMSNorm(embed[tok], norm_e), RMSNorm(h_in[h_row], norm_h)) -> dynamic FP8 E4M3 [2*H=6144, T_pad] + scale [1, T_pad].
// When use_slot_idx != 0 (depth 0), h_row = slot_meta[0, t] (reading directly from last_h_final_pool_ with zero copy!).
// When use_slot_idx == 0 (depth >= 1), h_row = t (reading from contiguous mtp_h_buf_).
// Tensors (dim 0 fastest):
//   embed     bf16 [H=3072, V=262144]
//   toks      i32  [T_pad]
//   h_in      bf16 [H=3072, N_h]
//   norm_e    bf16 [H=3072]
//   norm_h    bf16 [H=3072]
//   slot_meta i32  [4, T_pad]
//   eh_f8     f8   [6144, T_pad]
//   eh_sc     f32  [1, T_pad]
// Scalar params: SRF 0 = eps (float, 1e-5f), SRF 1 = use_slot_idx (int: 0 or 1).
// Index space: [T_pad].
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_mtpib_e[24];
__local__ bfloat128 m5_mtpib_h[24];

void main(tensor embed, tensor toks, tensor h_in, tensor norm_e, tensor norm_h,
          tensor slot_meta, tensor eh_f8, tensor eh_sc, float eps, int use_slot_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(h_in, 0);
    const int NB = H >> 7;  // 24
    const int NP = H >> 8;  // 12
    const float inv_h = ink_srecip((float)H);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 tc = {t, 0, 0, 0, 0};
        int tok = s_i32_ld_g((__global__ int*)gen_addr(tc, toks));
        if (tok < 0) tok = 0;

        int h_row = t;
        if (use_slot_idx) {
            int5 mc = {0, t, 0, 0, 0};
            h_row = s_i32_ld_g((__global__ int*)gen_addr(mc, slot_meta));
            if (h_row < 0) h_row = 0;
        }

        float64 sq_e = 0.0f, sq_h = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 ec = {d, tok,   0, 0, 0};
            int5 hc = {d, h_row, 0, 0, 0};
            const bfloat128 eb = v_bf16_ld_tnsr_b(ec, embed, SW_L0CS);
            const bfloat128 hb = v_bf16_ld_tnsr_b(hc, h_in,  SW_L0CS);
            m5_mtpib_e[b] = eb;
            m5_mtpib_h[b] = hb;
            const float64_pair_t ef = v_convert_bf16_to_f32_all_b(eb);
            const float64_pair_t hf = v_convert_bf16_to_f32_all_b(hb);
            sq_e = v_f32_mac_b(ef.v1, ef.v1, sq_e);
            sq_e = v_f32_mac_b(ef.v2, ef.v2, sq_e);
            sq_h = v_f32_mac_b(hf.v1, hf.v1, sq_h);
            sq_h = v_f32_mac_b(hf.v2, hf.v2, sq_h);
        }
        const float64 inv_e = m5_rsqrt64(m5_r_sum64(sq_e) * inv_h + eps);
        const float64 inv_r = m5_rsqrt64(m5_r_sum64(sq_h) * inv_h + eps);

        bfloat128 mx = (bfloat128)(bf16)0.0f;
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 wc = {d, 0, 0, 0, 0};
            const float64_pair_t we = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_e, SW_L0CS));
            const float64_pair_t wh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_h, SW_L0CS));
            const float64_pair_t ef = v_convert_bf16_to_f32_all_b(m5_mtpib_e[b]);
            const float64_pair_t hf = v_convert_bf16_to_f32_all_b(m5_mtpib_h[b]);
            float64_pair_t oe, oh;
            oe.v1 = (ef.v1 * inv_e) * we.v1; oe.v2 = (ef.v2 * inv_e) * we.v2;
            oh.v1 = (hf.v1 * inv_r) * wh.v1; oh.v2 = (hf.v2 * inv_r) * wh.v2;
            const bfloat128 oeb = v_convert_f32_to_bf16_all_b(oe);
            const bfloat128 ohb = v_convert_f32_to_bf16_all_b(oh);
            m5_mtpib_e[b] = oeb;
            m5_mtpib_h[b] = ohb;
            mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_abs_b(oeb), v_bf16_abs_b(ohb)));
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
        const float64 mx64 = m5_r_max64(v_f32_max_b(mxf.v1, mxf.v2));
        const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_v = m5_recip64(sc_v);
        const float64_pair_t invp = {inv_v, inv_v};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

        int5 scc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(scc, eh_sc, sc_v);

        for (int p = 0; p < NP; ++p) {
            int5 oc0 = {p << 8,     t, 0, 0, 0};
            int5 oc1 = {H + (p << 8), t, 0, 0, 0};
            v_f8_st_tnsr(oc0, eh_f8, m5_pack_f8_pair256(m5_mtpib_e[p * 2] * inv_b, m5_mtpib_e[p * 2 + 1] * inv_b));
            v_f8_st_tnsr(oc1, eh_f8, m5_pack_f8_pair256(m5_mtpib_h[p * 2] * inv_b, m5_mtpib_h[p * 2 + 1] * inv_b));
        }
    }
}
