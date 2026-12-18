// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Per-Head Dynamic BF16 -> FP8 E4M3 Quantizer for DSA Indexer Query iq [128, 4, T].
// Processes 2 heads (256 elements) per work item for full 256-byte aligned FP8 vector stores!
// Tensors (dim 0 fastest):
//   iq_bf  bf16 [512, T]     (4 heads x 128 dim)
//   iq_f8  f8   [512, T]
//   iq_sc  f32  [4, T]       (per-head positive F32 scale > 0)
// Index space: [2 * T]. Params: none.
#include "m5_math_gaudi2.h"

void main(tensor iq_bf, tensor iq_f8, tensor iq_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t    = wi >> 1;
        const int pair = wi & 1;
        const int h0   = pair << 1;
        const int d0   = pair << 8;

        int5 c0 = {d0,       t, 0, 0, 0};
        int5 c1 = {d0 + 128, t, 0, 0, 0};
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, iq_bf, SW_L0CS));
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, iq_bf, SW_L0CS));

        const float64 mx0 = m5_r_max64(v_f32_max_b(v_f32_abs_b(f0.v1), v_f32_abs_b(f0.v2)));
        const float64 mx1 = m5_r_max64(v_f32_max_b(v_f32_abs_b(f1.v1), v_f32_abs_b(f1.v2)));
        const float64 sc0 = (mx0 + 1.0e-8f) * (1.0f / 240.0f);
        const float64 sc1 = (mx1 + 1.0e-8f) * (1.0f / 240.0f);
        const float64 is0 = m5_recip64(sc0);
        const float64 is1 = m5_recip64(sc1);

        float64_pair_t q0 = {f0.v1 * is0, f0.v2 * is0};
        float64_pair_t q1 = {f1.v1 * is1, f1.v2 * is1};
        v_f8_st_tnsr(c0, iq_f8, m5_pack_f8_pair256(v_convert_f32_to_bf16_all_b(q0),
                                                   v_convert_f32_to_bf16_all_b(q1)));

        int5 s0 = {h0,     t, 0, 0, 0};
        int5 s1 = {h0 + 1, t, 0, 0, 0};
        v_f32_st_tnsr_partial(s0, iq_sc, sc0, 0, 0);
        v_f32_st_tnsr_partial(s1, iq_sc, sc1, 0, 0);
    }
}
