// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Native 1L MTP Post-FC Rescale + Broadcast Add + mtp.L0.ahc Group RMSNorm + Per-Row FP8 Quant!
//   e[c, t]   = bf16(e_raw[c, t] * we_sint[c] * e_sc[t])
//   h[c, 4t+g]= bf16(h_raw[c, 4t+g] * wh_sint[c] * h_sc[4t+g])
//   h_out[g*2048+c, t]  = bf16(e[c, t] + h[c, 4t+g])
//   hn_out[g*2048+c, t] = GemmaRMSNorm_1p_2048(h_out[g*2048.., t], ahc_nw[g*2048..], eps)
//   hn_f8, hn_sc        = per-row FP8 quant of hn_out[0..8191, t]
// Tensors (dim 0 fastest):
//   e_raw   bf16 [2048, T]
//   e_sc    f32  [64, T]
//   we_sint f32  [2048]
//   h_raw   bf16 [2048, 4*T]
//   h_sc    f32  [64, 4*T]
//   wh_sint f32  [2048]
//   ahc_nw  bf16 [8192]
//   h_out   bf16 [8192, T]
//   hn_out  bf16 [8192, T]
//   hn_f8   f8   [8192, T]
//   hn_sc   f32  [64, T]
// Index space: [T]. Params: eps (f32).
#include "norm_math_gaudi2.h"

__local__ bfloat128 mtpp_e[16];
__local__ bfloat128 mtpp_xv[16];
__local__ bfloat128 mtpp_hn[64];

static inline float64 mtpp_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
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

static inline minifloat256 mtpp_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor e_raw, tensor e_sc, tensor we_sint, tensor h_raw, tensor h_sc, tensor wh_sint,
          tensor ahc_nw, tensor h_out, tensor hn_out, tensor hn_f8, tensor hn_sc, float eps)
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

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        int5 esc_c = {0, t, 0, 0, 0};
        const float64 es = (float64)s_f32_ld_g((__global__ float*)gen_addr(esc_c, e_sc));
        for (int v = 0; v < 16; ++v) {
            const int col = v << 7;
            int5 ec = {col, t, 0, 0, 0}, s0 = {col, 0, 0, 0, 0}, s1 = {col + 64, 0, 0, 0, 0};
            const float64_pair_t ef = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ec, e_raw, SW_L0CS));
            const float64_pair_t of = {ef.v1 * (v_f32_ld_tnsr_b(s0, we_sint) * es),
                                       ef.v2 * (v_f32_ld_tnsr_b(s1, we_sint) * es)};
            mtpp_e[v] = v_convert_f32_to_bf16_all_b(of);
        }

        bfloat128 mx0 = (bfloat128)0, mx1 = (bfloat128)0;
        for (int g = 0; g < 4; ++g) {
            const int row  = (t << 2) + g;
            const int base = g << 11;  // g * 2048
            const int g16  = g << 4;
            int5 hsc_c = {0, row, 0, 0, 0};
            const float64 hs = (float64)s_f32_ld_g((__global__ float*)gen_addr(hsc_c, h_sc));
            float128 ss0 = {0}, ss1 = {0};
            for (int v = 0; v < 16; v += 2) {
                const int c0 = v << 7, c1c = c0 + 128;
                int5 hc0 = {c0, row, 0, 0, 0}, hc1 = {c1c, row, 0, 0, 0};
                int5 s0a = {c0, 0, 0, 0, 0},   s0b = {c0 + 64, 0, 0, 0, 0};
                int5 s1a = {c1c, 0, 0, 0, 0},  s1b = {c1c + 64, 0, 0, 0, 0};
                const float64_pair_t hf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h_raw, SW_L0CS));
                const float64_pair_t hf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h_raw, SW_L0CS));
                const float64_pair_t q0 = {hf0.v1 * (v_f32_ld_tnsr_b(s0a, wh_sint) * hs),
                                           hf0.v2 * (v_f32_ld_tnsr_b(s0b, wh_sint) * hs)};
                const float64_pair_t q1 = {hf1.v1 * (v_f32_ld_tnsr_b(s1a, wh_sint) * hs),
                                           hf1.v2 * (v_f32_ld_tnsr_b(s1b, wh_sint) * hs)};
                const bfloat128 o0 = v_bf16_add_b(mtpp_e[v],     v_convert_f32_to_bf16_all_b(q0));
                const bfloat128 o1 = v_bf16_add_b(mtpp_e[v + 1], v_convert_f32_to_bf16_all_b(q1));
                mtpp_xv[v] = o0; mtpp_xv[v + 1] = o1;
                int5 oc0 = {base + c0, t, 0, 0, 0}, oc1 = {base + c1c, t, 0, 0, 0};
                v_bf16_st_tnsr(oc0, h_out, o0);
                v_bf16_st_tnsr(oc1, h_out, o1);
                ss0 = v_bf16_mac_acc32_b(o0, o0, ss0, 0);
                ss1 = v_bf16_mac_acc32_b(o1, o1, ss1, 0);
            }
            const float64 inv = positive_rsqrt(row_sum((ss0.v1 + ss0.v2) + (ss1.v1 + ss1.v2)) * (1.0f / 2048.0f) + eps);
            for (int v = 0; v < 16; v += 2) {
                const int col0 = base + (v << 7), col1 = col0 + 128;
                int5 wc0 = {col0, 0, 0, 0, 0}, wc1 = {col1, 0, 0, 0, 0};
                const float64_pair_t wf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, ahc_nw));
                const float64_pair_t wf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, ahc_nw));
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(mtpp_xv[v]);
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(mtpp_xv[v + 1]);
                const float64_pair_t n0 = {(xf0.v1 * inv) * (1.0f + wf0.v1), (xf0.v2 * inv) * (1.0f + wf0.v2)};
                const float64_pair_t n1 = {(xf1.v1 * inv) * (1.0f + wf1.v1), (xf1.v2 * inv) * (1.0f + wf1.v2)};
                const bfloat128 nb0 = v_convert_f32_to_bf16_all_b(n0);
                const bfloat128 nb1 = v_convert_f32_to_bf16_all_b(n1);
                int5 nc0 = {col0, t, 0, 0, 0}, nc1 = {col1, t, 0, 0, 0};
                v_bf16_st_tnsr(nc0, hn_out, nb0);
                v_bf16_st_tnsr(nc1, hn_out, nb1);
                mtpp_hn[g16 + v] = nb0; mtpp_hn[g16 + v + 1] = nb1;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(nb0));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(nb1));
            }
        }

        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 m64 = mtpp_max64(v_f32_max_b(mf.v1, mf.v2), c4, c2, c1);
        const float64 scv = (m64 + 1e-8f) * (1.0f / 240.0f);
        float64 invq = as_float64((int64)0x7ef311c3 - as_int64(scv));
        invq = invq * (2.0f - scv * invq); invq = invq * (2.0f - scv * invq); invq = invq * (2.0f - scv * invq);
        const float64_pair_t ip = {invq, invq};
        const bfloat128 ib = v_convert_f32_to_bf16_all_b(ip);
        v_f32_st_tnsr(esc_c, hn_sc, scv);
        for (int p = 0; p < 32; ++p) {
            int5 oc = {p << 8, t, 0, 0, 0};
            v_f8_st_tnsr(oc, hn_f8, mtpp_pair256(mtpp_hn[p * 2] * ib, mtpp_hn[p * 2 + 1] * ib));
        }
    }
}
