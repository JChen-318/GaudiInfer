// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Native 1-Layer MTP Pre-FC Normalization + Per-Row FP8 Quantization (EXACT GemmaRMSNorm 1+w!):
//   e_norm = GemmaRMSNorm_1p_2048(embed[ids[t]], w_emb, eps) -> quantize -> e_f8 [2048, T], e_sc [64, T]
//   h_norm = GemmaRMSNorm_1p_FULL8192(hid[:, t], w_hid, eps) -> reshape [2048, 4] -> quantize each 2048 row ->
//            h_f8 [2048, 4*T], h_sc [64, 4*T]
// Matches sglang/Qwen4ExpForCausalLMMTP bit-for-bit (CRITICAL: pre_fc_norm_hidden is FULL-8192 RMSNorm, NOT 4x2048!).
// Tensors (dim 0 fastest):
//   embed  bf16 [2048, V]
//   ids    i32  [T]
//   hid    bf16 [8192, T]
//   w_emb  bf16 [2048]
//   w_hid  bf16 [8192]
//   e_f8   f8   [2048, T]
//   e_sc   f32  [64, T]
//   h_f8   f8   [2048, 4*T]
//   h_sc   f32  [64, 4*T]
// Index space: [T]. Params: eps (f32).
#include "norm_math_gaudi2.h"

__local__ bfloat128 mtp_ev[16];
__local__ bfloat128 mtp_hv[64];

static inline float64 mtp_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 mtp_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

void main(tensor embed, tensor ids, tensor hid, tensor w_emb, tensor w_hid,
          tensor e_f8, tensor e_sc, tensor h_f8, tensor h_sc, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    const int has_hidx = (get_dim_size(ids, 1) >= 2);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        // 1. Embed lookup + 2048 GemmaRMSNorm(1+w) + per-row FP8 quant -> e_f8[:, t], e_sc[:, t]
        int5 ic = {t, 0, 0, 0, 0};
        const int tok = s_i32_ld_g((__global__ int*)gen_addr(ic, ids));
        float128 es0 = {0}, es1 = {0};
        for (int v = 0; v < 16; v += 2) {
            int5 ec0 = {v << 7, tok, 0, 0, 0}, ec1 = {(v + 1) << 7, tok, 0, 0, 0};
            const bfloat128 a0 = v_bf16_ld_tnsr_b(ec0, embed, SW_L0CS);
            const bfloat128 a1 = v_bf16_ld_tnsr_b(ec1, embed, SW_L0CS);
            mtp_ev[v] = a0; mtp_ev[v + 1] = a1;
            es0 = v_bf16_mac_acc32_b(a0, a0, es0, 0);
            es1 = v_bf16_mac_acc32_b(a1, a1, es1, 0);
        }
        const float64 einv = positive_rsqrt(row_sum((es0.v1 + es0.v2) + (es1.v1 + es1.v2)) * (1.0f / 2048.0f) + eps);
        bfloat128 emx = (bfloat128)0;
        for (int v = 0; v < 16; ++v) {
            int5 wc = {v << 7, 0, 0, 0, 0};
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w_emb));
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(mtp_ev[v]);
            const float64_pair_t nf = {(xf.v1 * einv) * (1.0f + wf.v1), (xf.v2 * einv) * (1.0f + wf.v2)};
            const bfloat128 nb = v_convert_f32_to_bf16_all_b(nf);
            mtp_ev[v] = nb;
            emx = v_bf16_max_b(emx, v_bf16_abs_b(nb));
        }
        {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(emx);
            const float64 m64 = mtp_max64(v_f32_max_b(mf.v1, mf.v2), c4, c2, c1);
            const float64 scv = (m64 + 1e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
            inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv);
            const float64_pair_t ip = {inv, inv};
            const bfloat128 ib = v_convert_f32_to_bf16_all_b(ip);
            int5 sc_c = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc_c, e_sc, scv);
            for (int p = 0; p < 8; ++p) {
                int5 oc = {p << 8, t, 0, 0, 0};
                v_f8_st_tnsr(oc, e_f8, mtp_pair256(mtp_ev[p * 2] * ib, mtp_ev[p * 2 + 1] * ib));
            }
        }

        // 2. FULL-8192 GemmaRMSNorm(1+w) on hid[:, hrow] + per-2048-stream FP8 quant -> h_f8[:, 4*t+g], h_sc[:, 4*t+g]
        int hrow = t;
        if (has_hidx) {
            int5 hic = {t, 1, 0, 0, 0};
            hrow = s_i32_ld_g((__global__ int*)gen_addr(hic, ids));
        }
        float128 hs0 = {0}, hs1 = {0};
        for (int v = 0; v < 64; v += 2) {
            int5 hc0 = {v << 7, hrow, 0, 0, 0}, hc1 = {(v + 1) << 7, hrow, 0, 0, 0};
            const bfloat128 a0 = v_bf16_ld_tnsr_b(hc0, hid, SW_L0CS);
            const bfloat128 a1 = v_bf16_ld_tnsr_b(hc1, hid, SW_L0CS);
            mtp_hv[v] = a0; mtp_hv[v + 1] = a1;
            hs0 = v_bf16_mac_acc32_b(a0, a0, hs0, 0);
            hs1 = v_bf16_mac_acc32_b(a1, a1, hs1, 0);
        }
        const float64 hinv = positive_rsqrt(row_sum((hs0.v1 + hs0.v2) + (hs1.v1 + hs1.v2)) * (1.0f / 8192.0f) + eps);
        for (int g = 0; g < 4; ++g) {
            const int v0 = g << 4;
            bfloat128 hmx = (bfloat128)0;
            for (int v = 0; v < 16; ++v) {
                const int idx = v0 + v;
                int5 wc = {idx << 7, 0, 0, 0, 0};
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, w_hid));
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(mtp_hv[idx]);
                const float64_pair_t nf = {(xf.v1 * hinv) * (1.0f + wf.v1), (xf.v2 * hinv) * (1.0f + wf.v2)};
                const bfloat128 nb = v_convert_f32_to_bf16_all_b(nf);
                mtp_ev[v] = nb;
                hmx = v_bf16_max_b(hmx, v_bf16_abs_b(nb));
            }
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(hmx);
            const float64 m64 = mtp_max64(v_f32_max_b(mf.v1, mf.v2), c4, c2, c1);
            const float64 scv = (m64 + 1e-8f) * (1.0f / 240.0f);
            float64 inv = as_float64((int64)0x7ef311c3 - as_int64(scv));
            inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv); inv = inv * (2.0f - scv * inv);
            const float64_pair_t ip = {inv, inv};
            const bfloat128 ib = v_convert_f32_to_bf16_all_b(ip);
            const int row = (t << 2) + g;
            int5 sc_c = {0, row, 0, 0, 0};
            v_f32_st_tnsr(sc_c, h_sc, scv);
            for (int p = 0; p < 8; ++p) {
                int5 oc = {p << 8, row, 0, 0, 0};
                v_f8_st_tnsr(oc, h_f8, mtp_pair256(mtp_ev[p * 2] * ib, mtp_ev[p * 2 + 1] * ib));
            }
        }
    }
}
