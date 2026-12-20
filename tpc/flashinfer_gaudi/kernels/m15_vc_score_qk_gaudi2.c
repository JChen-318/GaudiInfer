// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 VeriCompact Pass 1: score candidate b=32 block-mean keys with last-accepted Q (3 NoPE global layers).
// 100% vectorized 64-block coalesced stores (zero scalar extract_lane, zero HBM/cache races!).
// Tensors (dim 0 fastest):
//   q_buf  f8   [128, 256, 2, 3]
//   km_buf bf16 [128, max_blks, 2, 3]
//   sc_out f32  [max_blks, 16, 2, 3]
// Index space: [n_bchunks, 6] (each chunk covers 64 blocks).
// Params: last_acc, start_blk, end_blk, sm_scale_bits.
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_vq_qv[16];  // 4 KiB
__local__ float64   m15_vq_rv[16];  // 4 KiB

void main(tensor q_buf, tensor km_buf, tensor sc_out,
          int last_acc, int start_blk, int end_blk, int sm_scale_bits)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const float64 sm_scale = (float64)as_float(sm_scale_bits);
    const int64 lanes = (int64)read_lane_id_4b_b();
    const int q_base = last_acc << 4;
    const int v_beg = start_blk >> 6;
    const int v_end = (end_blk + 63) >> 6;

    for (int lk = start[1]; lk < end[1]; ++lk) {
        const int si = lk >> 1;
        const int kv = lk & 1;

        for (int g = 0; g < 16; g += 2) {
            int5 qc = {0, q_base + g, kv, si, 0};
            const bfloat128_pair_t bp = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(qc, q_buf, SW_L0CS));
            m15_vq_qv[g + 0] = bp.v1;
            m15_vq_qv[g + 1] = bp.v2;
        }

        for (int ch = start[0]; ch < end[0]; ++ch) {
            const int vi = v_beg + ch;
            if (vi >= v_end) continue;
            const int b0 = vi << 6;
            const int b_lo = (b0 < start_blk) ? (start_blk - b0) : 0;
            int b_hi = end_blk - b0;
            if (b_hi > 64) b_hi = 64;

            for (int g = 0; g < 16; ++g) m15_vq_rv[g] = (float64)(-1.0e30f);

            for (int off = b_lo; off < b_hi; ++off) {
                int5 kc = {0, b0 + off, kv, si, 0};
                const bfloat128 kv_b = v_bf16_ld_tnsr_b(kc, km_buf, SW_L0CS);
                #pragma loop_unroll(4)
                for (int g = 0; g < 16; ++g) {
                    float128 acc = {0};
                    acc = v_bf16_mac_acc32_b(m15_vq_qv[g], kv_b, acc, 0);
                    const float64 d = m5_r_sum64(acc.v1 + acc.v2) * sm_scale;
                    m15_vq_rv[g] = v_f32_sel_eq_i32_b(lanes, (int64)off, d, m15_vq_rv[g]);
                }
            }
            for (int g = 0; g < 16; ++g) {
                int5 oc = {b0, g, kv, si, 0};
                v_f32_st_tnsr(oc, sc_out, m15_vq_rv[g]);
            }
        }
    }
}
