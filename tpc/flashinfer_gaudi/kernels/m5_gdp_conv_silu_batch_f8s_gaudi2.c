// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Multi-Slot Batched Fused FP8 Rescale + GDP Conv1d (k=4) + SiLU.
// Processes B active slots (each with K_slot in {1, 4} tokens) in ONE launch, reusing conv_w & w_sc_int
// in registers across all B slots! Supports heterogeneous per-slot state_side & optional T=4 snapshots.
// Tensors (dim 0 fastest):
//   qkvg_raw  bf16 [18432, T_pad]
//   x_sc      f32  [1, T_pad]
//   w_sc_int  f32  [18432]
//   conv_pool bf16 [16896, 3, 2, max_slots]  (layer gi's conv states across all slots & both sides)
//   conv_w    bf16 [16896, 4]
//   slot_meta i32  [4, B]                    ([0]=slot_id, [1]=in_side, [2]=out_side, [3]=valid_k)
//   qkv_out   bf16 [16896, T_pad]
//   conv_snap bf16 [16896, 3, 4, B]          (written when save_snaps != 0)
// Scalar params: SRF 0 = B (int), SRF 1 = K_slot (int: 1 or 4), SRF 2 = save_snaps (int: 0 or 1).
// Index space: [132].
#include "m5_math_gaudi2.h"

void main(tensor qkvg_raw, tensor x_sc, tensor w_sc_int, tensor conv_pool, tensor conv_w,
          tensor slot_meta, tensor qkv_out, tensor conv_snap,
          int B, int K_slot, int save_snaps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();

    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int c = blk << 7;
        int5 wsc0 = {c,      0, 0, 0, 0};
        int5 wsc1 = {c + 64, 0, 0, 0, 0};
        const float64 ws0 = v_f32_ld_tnsr_b(wsc0, w_sc_int, SW_L0CS);
        const float64 ws1 = v_f32_ld_tnsr_b(wsc1, w_sc_int, SW_L0CS);

        int5 wc = {c, 0, 0, 0, 0};
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS)); wc[1] = 1;
        const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS)); wc[1] = 2;
        const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS)); wc[1] = 3;
        const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, conv_w, SW_L0CS));

        #pragma loop_unroll(1)
        for (int b = 0; b < B; ++b) {
            int5 mc = {0, b, 0, 0, 0};
            const int sid  = s_i32_ld_g((__global__ int*)gen_addr(mc, slot_meta)); mc[0] = 1;
            const int in_s = s_i32_ld_g((__global__ int*)gen_addr(mc, slot_meta)); mc[0] = 2;
            const int ou_s = s_i32_ld_g((__global__ int*)gen_addr(mc, slot_meta));
            if (sid < 0) continue;

            int5 sc = {c, 0, in_s, sid, 0};
            bfloat128 b0 = v_bf16_ld_tnsr_b(sc, conv_pool, SW_L0CS); sc[1] = 1;
            bfloat128 b1 = v_bf16_ld_tnsr_b(sc, conv_pool, SW_L0CS); sc[1] = 2;
            bfloat128 b2 = v_bf16_ld_tnsr_b(sc, conv_pool, SW_L0CS);

            float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
            float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
            float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2);

            const int t_base = b * K_slot;
            for (int t = 0; t < K_slot; ++t) {
                const int tg = t_base + t;
                int5 xc = {0, tg, 0, 0, 0};
                const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
                int5 ic = {c, tg, 0, 0, 0};
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, qkvg_raw, SW_L0CS));
                float64_pair_t rp;
                rp.v1 = (rf.v1 * xs) * ws0;
                rp.v2 = (rf.v2 * xs) * ws1;
                const bfloat128 b3 = v_convert_f32_to_bf16_all_b(rp);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(b3);

                float64 y1 = f0.v1 * w0.v1;
                float64 y2 = f0.v2 * w0.v2;
                y1 = v_f32_mac_b(f1.v1, w1.v1, y1);
                y2 = v_f32_mac_b(f1.v2, w1.v2, y2);
                y1 = v_f32_mac_b(f2.v1, w2.v1, y1);
                y2 = v_f32_mac_b(f2.v2, w2.v2, y2);
                y1 = v_f32_mac_b(f3.v1, w3.v1, y1);
                y2 = v_f32_mac_b(f3.v2, w3.v2, y2);

                float64_pair_t op;
                op.v1 = y1 * ink_sigmoid(y1);
                op.v2 = y2 * ink_sigmoid(y2);
                v_bf16_st_tnsr(ic, qkv_out, v_convert_f32_to_bf16_all_b(op));

                b0 = b1; b1 = b2; b2 = b3;
                f0 = f1; f1 = f2; f2 = f3;

                if (save_snaps) {
                    int5 oc = {c, 0, t, b, 0};
                    v_bf16_st_tnsr(oc, conv_snap, b0); oc[1] = 1;
                    v_bf16_st_tnsr(oc, conv_snap, b1); oc[1] = 2;
                    v_bf16_st_tnsr(oc, conv_snap, b2);
                }
            }
            if (!save_snaps) {
                int5 oc = {c, 0, ou_s, sid, 0};
                v_bf16_st_tnsr(oc, conv_pool, b0); oc[1] = 1;
                v_bf16_st_tnsr(oc, conv_pool, b1); oc[1] = 2;
                v_bf16_st_tnsr(oc, conv_pool, b2);
            }
        }
    }
}
