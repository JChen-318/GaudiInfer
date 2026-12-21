// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Multimodal Embedding gather + weight-less RMSNorm (+ L0 CenteredRMSNorm + FP8 row quant).
// Per-token masked overwrite:
//   ext_row_map[t] < 0  -> text token: gather embed[ids[t]] + weight-less RMSNorm (bit-identical to m15_embed_norm_q8)
//   ext_row_map[t] >= 0 -> vision/video token: load already-normed BF16 ext_embeds[ext_row_map[t]] directly as h
// Both paths then share the exact same L0 CenteredRMSNorm (1 + nw) and optional BF16 / FP8 row-quant epilogue.
// Tensors (dim 0 fastest):
//   ids          i32  [T]
//   embed        bf16 [H=6656, V=202048]
//   nw           bf16 [H=6656]
//   ext_embeds   bf16 [H=6656, R]
//   ext_row_map  i32  [T]       (-1 = text token, >= 0 = row index into ext_embeds)
//   h_out        bf16 [H=6656, T]
//   x_bf16       bf16 [H=6656, T] (only written if flags & 2)
//   x_f8         f8   [H=6656, T] (only written if flags & 1)
//   x_sc         f32  [64, T]     (1 exclusive 256B cache line per token; only written if flags & 1)
// Scalars: eps_bits (int), flags (int: bit0=emit_q8, bit1=emit_bf16).
// Index space: [T].
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_emb_mm_buf[52];  // 52 * 256 B = 13,312 B (fits SmallVLM)

void main(tensor ids, tensor embed, tensor nw, tensor ext_embeds, tensor ext_row_map,
          tensor h_out, tensor x_bf16, tensor x_f8, tensor x_sc,
          int eps_bits, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(embed, 0);
    const int n128 = H >> 7;  // 52 for H=6656
    const float eps = as_float(eps_bits);
    const int emit_q8 = flags & 1;
    const int emit_bf16 = (flags >> 1) & 1;
    const int need_next = emit_q8 | emit_bf16;

    for (int t = start[0]; t < end[0]; ++t) {
        int5 mc = {t, 0, 0, 0, 0};
        const int ext_row = s_i32_ld_g((__global__ int*)gen_addr(mc, ext_row_map), SW_L0CD);

        float64 ssq2 = 0.0f;
        if (ext_row >= 0) {
            for (int g = 0; g < n128; ++g) {
                int5 xc = {g << 7, ext_row, 0, 0, 0};
                const bfloat128 hb = v_bf16_ld_tnsr_b(xc, ext_embeds, SW_L0CS);
                int5 hc = {g << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(hc, h_out, hb);
                if (need_next) {
                    m15_emb_mm_buf[g] = hb;
                    const float64_pair_t hf = v_convert_bf16_to_f32_all_b(hb);
                    ssq2 = v_f32_mac_b(hf.v1, hf.v1, ssq2);
                    ssq2 = v_f32_mac_b(hf.v2, hf.v2, ssq2);
                }
            }
        } else {
            const int tok = s_i32_ld_g((__global__ int*)gen_addr(mc, ids), SW_L0CD);
            float64 ssq = 0.0f;
            for (int g = 0; g < n128; ++g) {
                int5 ec = {g << 7, tok, 0, 0, 0};
                const bfloat128 vb = v_bf16_ld_tnsr_b(ec, embed, SW_L0CS);
                m15_emb_mm_buf[g] = vb;
                const float64_pair_t f = v_convert_bf16_to_f32_all_b(vb);
                ssq = v_f32_mac_b(f.v1, f.v1, ssq);
                ssq = v_f32_mac_b(f.v2, f.v2, ssq);
            }
            const float64 inv_rms = m5_rsqrt64(m5_r_sum64(ssq) * ink_srecip((float)H) + eps);

            for (int g = 0; g < n128; ++g) {
                const float64_pair_t f = v_convert_bf16_to_f32_all_b(m15_emb_mm_buf[g]);
                float64_pair_t hn;
                hn.v1 = f.v1 * inv_rms;
                hn.v2 = f.v2 * inv_rms;
                const bfloat128 hb = v_convert_f32_to_bf16_all_b(hn);
                int5 hc = {g << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(hc, h_out, hb);
                if (need_next) {
                    m15_emb_mm_buf[g] = hb;
                    const float64_pair_t hf = v_convert_bf16_to_f32_all_b(hb);
                    ssq2 = v_f32_mac_b(hf.v1, hf.v1, ssq2);
                    ssq2 = v_f32_mac_b(hf.v2, hf.v2, ssq2);
                }
            }
        }
        if (!need_next) continue;

        const float64 inv2 = m5_rsqrt64(m5_r_sum64(ssq2) * ink_srecip((float)H) + eps);
        float64 amax = 0.0f;
        for (int g = 0; g < n128; ++g) {
            int5 nc = {g << 7, 0, 0, 0, 0};
            const float64_pair_t hf = v_convert_bf16_to_f32_all_b(m15_emb_mm_buf[g]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(nc, nw, SW_L0CS));
            float64_pair_t y;
            y.v1 = hf.v1 * inv2 * ((float64)1.0f + wf.v1);
            y.v2 = hf.v2 * inv2 * ((float64)1.0f + wf.v2);
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(y);
            if (emit_bf16) {
                int5 oc = {g << 7, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, x_bf16, yb);
            }
            if (emit_q8) {
                m15_emb_mm_buf[g] = yb;
                const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
                amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(yf.v1), v_f32_abs_b(yf.v2)));
            }
        }
        if (emit_q8) {
            const float64 sc_v = (m5_r_max64(amax) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_s = m5_recip64(sc_v);
            int5 scc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(scc, x_sc, sc_v);
            for (int g = 0; g < n128; g += 2) {
                const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(m15_emb_mm_buf[g]);
                const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(m15_emb_mm_buf[g + 1]);
                float64_pair_t q0, q1;
                q0.v1 = y0.v1 * inv_s; q0.v2 = y0.v2 * inv_s;
                q1.v1 = y1.v1 * inv_s; q1.v2 = y1.v2 * inv_s;
                int5 qc = {g << 7, t, 0, 0, 0};
                v_f8_st_tnsr(qc, x_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(q0),
                                                          v_convert_f32_to_bf16_all_b(q1)));
            }
        }
    }
}
