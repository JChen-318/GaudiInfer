// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 block QKV prep (B in {4, 8}, NH=32, KV=8, G=4, D=128, LUT-free, Direct safe):
// Reads fused qkv [6144, B] BF16 (Q[4096] | K[1024] | V[1024]), applies 1-centered RMSNorm + full-128 NeoX RoPE
// to Q and K, writes:
//   q_out bf16 [128, B*4, 8]   (layout [KV=8, B=8, G=4, D=128] so MME QK runs [B*4, 128] @ [S_ctx, 128]^T per KV!)
//   k_blk bf16 [128, B, 8]
//   v_blk bf16 [128, B, 8]
// Index space: [8, B] (kv in 0..7, b in 0..B-1 -> up to 64 items across 24 TPCs!). Params: eps (f32).
#include "norm_math_gaudi2.h"

void main(tensor qkv, tensor q_norm, tensor k_norm, tensor cs_blk,
          tensor q_out, tensor k_blk, tensor v_blk, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KV = get_dim_size(k_blk, 2);        // 8 or 2
    const int B  = get_dim_size(k_blk, 1);
    const int R  = get_dim_size(q_out, 1);        // B * G
    const int G  = R / B;                         // 4 or 8
    const int q_end = (KV * G) << 7;              // 4096 or 2048
    const int v_off = q_end + (KV << 7);          // 5120 or 2304
    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    int5 zc = {0, 0, 0, 0, 0};
    const bfloat128 qw = v_bf16_ld_tnsr_b(zc, q_norm);
    const bfloat128 kw = v_bf16_ld_tnsr_b(zc, k_norm);

    for (int b = start[1]; b < end[1]; ++b) {
        int5 rc = {0, 0, b, 0, 0};
        const float64 cos_e = v_f32_ld_tnsr_b(rc, cs_blk);
        rc[1] = 1; const float64 cos_o = v_f32_ld_tnsr_b(rc, cs_blk);
        rc[1] = 2; const float64 sin_e = v_f32_ld_tnsr_b(rc, cs_blk);
        rc[1] = 3; const float64 sin_o = v_f32_ld_tnsr_b(rc, cs_blk);

        for (int kv = start[0]; kv < end[0]; ++kv) {
            for (int g = 0; g < G; ++g) {
                const int h = kv * G + g;
                int5 qc = {h << 7, b, 0, 0, 0};
                float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qkv));
                const float64 sq = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
                const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps);
                qf.v1 = qf.v1 * inv;
                qf.v2 = qf.v2 * inv;
                const bfloat128 qn = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(qf), qw);
                qf = v_convert_bf16_to_f32_all_b(qn);
                const float64 p1 = v_f32_mov_dual_group_all_b(qf.v1, 0xffffffff, 2, 3, 0, 1, all_dg, qf.v1);
                const float64 p2 = v_f32_mov_dual_group_all_b(qf.v2, 0xffffffff, 2, 3, 0, 1, all_dg, qf.v2);
                float64_pair_t rq;
                rq.v1 = v_f32_mac_b(p1, sin_e, qf.v1 * cos_e);
                rq.v2 = v_f32_mac_b(p2, sin_o, qf.v2 * cos_o);
                int5 oc = {0, b * G + g, kv, 0, 0};
                v_bf16_st_tnsr(oc, q_out, v_convert_f32_to_bf16_all_b(rq));
            }
            // K head
            {
                int5 kc = {q_end + (kv << 7), b, 0, 0, 0};
                float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, qkv));
                const float64 sq = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
                const float64 inv = positive_rsqrt(row_sum(sq) * (1.0f / 128.0f) + eps);
                kf.v1 = kf.v1 * inv;
                kf.v2 = kf.v2 * inv;
                const bfloat128 kn = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(kf), kw);
                kf = v_convert_bf16_to_f32_all_b(kn);
                const float64 p1 = v_f32_mov_dual_group_all_b(kf.v1, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v1);
                const float64 p2 = v_f32_mov_dual_group_all_b(kf.v2, 0xffffffff, 2, 3, 0, 1, all_dg, kf.v2);
                float64_pair_t rk;
                rk.v1 = v_f32_mac_b(p1, sin_e, kf.v1 * cos_e);
                rk.v2 = v_f32_mac_b(p2, sin_o, kf.v2 * cos_o);
                int5 oc = {0, b, kv, 0, 0};
                v_bf16_st_tnsr(oc, k_blk, v_convert_f32_to_bf16_all_b(rk));
            }
            // V head
            {
                int5 vc = {v_off + (kv << 7), b, 0, 0, 0};
                int5 oc = {0, b, kv, 0, 0};
                v_bf16_st_tnsr(oc, v_blk, v_bf16_ld_tnsr_b(vc, qkv));
            }
        }
    }
}
