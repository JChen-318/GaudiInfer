// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Fused MoE Combine + Shared Expert + MLP HC Inject + Next-Layer HC Group RMSNorm (V2: 2x Unrolled + 16-TPC Split2!).
// Eliminates 48 q4e_hc_norm launches + 48 SOB barriers + 48 h_out SRAM round-trips across all 48 layers + final_hc!
//   - split2 == 0 (T=16, 16 TPCs): each TPC handles 1 token x all 4 HC streams (g=0..3)
//   - split2 == 1 (T=8,  16 TPCs): idx = 0..15 -> t = idx >> 1, half = idx & 1, g = half*2..half*2+1 (2x parallelism on V8!)
//   - 2-chunk unrolled Step 1 + 2-Newton fast_rsqrt + precomputed shuffle sum64_fast
// Tensors (dim 0 fastest):
//   ys      bf16 [H=2560, J=10, T]
//   rw      f32  [J=10, T]
//   sh_dn   bf16 [H=2560, T]
//   sh_gate bf16 [1, T]
//   h       bf16 [10240, T]
//   inj_raw bf16 [4, T]
//   norm_w  bf16 [10240]
//   h_out   bf16 [10240, T]
//   hn_out  bf16 [10240, T]
// Index space: [T] when split2==0, [2*T] when split2==1. Params: eps (f32), split2 (i32).
#include "ink_math_gaudi2.h"

__local__ bfloat128 mcn_ymoe[20];
__local__ bfloat128 mcn_xv[20];

static inline float64 mcn_bf16r(float64 v) {
    float64_pair_t p = {v, v};
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline float64 mcn_rsqrt_2n(float64 x) {
    float64 y = as_float64((int64)0x5f3759df - (as_int64(x) >> 1));
    const float64 h = 0.5f * x;
    y = y * (1.5f - h * y * y);
    y = y * (1.5f - h * y * y);
    return y;
}

static inline float64 mcn_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

void main(tensor ys, tensor rw, tensor sh_dn, tensor sh_gate, tensor h, tensor inj_raw,
          tensor norm_w, tensor h_out, tensor hn_out, float eps, int split2)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(ys, 0);
    const int J = get_dim_size(ys, 1);
    const float inv_gs = 1.0f / 2560.0f;

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    float rw_s[16];
    bfloat128 inj_b[4];

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t = split2 ? (idx >> 1) : idx;
        const int g0 = split2 ? ((idx & 1) << 1) : 0;
        const int g1 = split2 ? (g0 + 2) : 4;

        for (int j = 0; j < J; ++j) {
            int5 rc = {j, t, 0, 0, 0};
            rw_s[j] = s_f32_ld_g((__global__ float*)gen_addr(rc, rw));
        }
        int5 sgc = {0, t, 0, 0, 0};
        const float sh_g_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(sgc, sh_gate));
        const float64 sgv = mcn_bf16r(ink_sigmoid((float64)sh_g_raw));
        for (int g = g0; g < g1; ++g) {
            int5 ic = {g, t, 0, 0, 0};
            const float raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(ic, inj_raw));
            const float64 iv = 2.0f * ink_sigmoid((float64)(raw * 0.25f));
            float64_pair_t ip = {iv, iv};
            inj_b[g] = v_convert_f32_to_bf16_all_b(ip);
        }

        // 1. Compute y_moe[0..2559] into 5 KiB VLM (2-chunk interleaved + software-pipelined J=10!)
        #pragma loop_unroll(1)
        for (int c = 0; c < 20; c += 2) {
            const int col0 = c << 7, col1 = col0 + 128;
            float64 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            if (J == 10) {
                int5 yc0 = {col0, 0, t, 0, 0}, yc1 = {col1, 0, t, 0, 0};
                bfloat128 y0 = v_bf16_ld_tnsr_b(yc0, ys, SW_L0CS);
                bfloat128 y1 = v_bf16_ld_tnsr_b(yc1, ys, SW_L0CS);
#define MCN_ACC(JJ, NEXT_J, DO_LD) do { \
    const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(y0); \
    const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(y1); \
    if (DO_LD) { yc0[1] = (NEXT_J); yc1[1] = (NEXT_J); y0 = v_bf16_ld_tnsr_b(yc0, ys, SW_L0CS); y1 = v_bf16_ld_tnsr_b(yc1, ys, SW_L0CS); } \
    const float64 wj = (float64)rw_s[(JJ)]; \
    a0 = v_f32_mac_b(yf0.v1, wj, a0); a1 = v_f32_mac_b(yf0.v2, wj, a1); \
    b0 = v_f32_mac_b(yf1.v1, wj, b0); b1 = v_f32_mac_b(yf1.v2, wj, b1); \
} while (0)
                MCN_ACC(0, 1, 1); MCN_ACC(1, 2, 1); MCN_ACC(2, 3, 1); MCN_ACC(3, 4, 1); MCN_ACC(4, 5, 1);
                MCN_ACC(5, 6, 1); MCN_ACC(6, 7, 1); MCN_ACC(7, 8, 1); MCN_ACC(8, 9, 1); MCN_ACC(9, 0, 0);
#undef MCN_ACC
            } else {
                #pragma loop_unroll(1)
                for (int j = 0; j < J; ++j) {
                    int5 yc0 = {col0, j, t, 0, 0}, yc1 = {col1, j, t, 0, 0};
                    const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc0, ys, SW_L0CS));
                    const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc1, ys, SW_L0CS));
                    const float64 wj = (float64)rw_s[j];
                    a0 = v_f32_mac_b(yf0.v1, wj, a0); a1 = v_f32_mac_b(yf0.v2, wj, a1);
                    b0 = v_f32_mac_b(yf1.v1, wj, b0); b1 = v_f32_mac_b(yf1.v2, wj, b1);
                }
            }
            int5 sc0 = {col0, t, 0, 0, 0}, sc1 = {col1, t, 0, 0, 0};
            const float64_pair_t shf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc0, sh_dn, SW_L0CS));
            const float64_pair_t shf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc1, sh_dn, SW_L0CS));
            float64_pair_t shp0 = {shf0.v1 * sgv, shf0.v2 * sgv};
            float64_pair_t shp1 = {shf1.v1 * sgv, shf1.v2 * sgv};
            const float64_pair_t shb0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(shp0));
            const float64_pair_t shb1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(shp1));
            float64_pair_t ytot0 = {a0 + shb0.v1, a1 + shb0.v2};
            float64_pair_t ytot1 = {b0 + shb1.v1, b1 + shb1.v2};
            mcn_ymoe[c]     = v_convert_f32_to_bf16_all_b(ytot0);
            mcn_ymoe[c + 1] = v_convert_f32_to_bf16_all_b(ytot1);
        }

        // 2. For assigned HC streams: inject + write h_out + RMSNorm + write hn_out!
        #pragma loop_unroll(1)
        for (int g = g0; g < g1; ++g) {
            const int base = g * H;
            const bfloat128 wb = inj_b[g];
            float128 s0 = {0}, s1 = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < 20; v += 2) {
                const int col0 = base + (v << 7), col1 = col0 + 128;
                int5 hc0 = {col0, t, 0, 0, 0}, hc1 = {col1, t, 0, 0, 0};
                const bfloat128 h0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS);
                const bfloat128 h1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
                const bfloat128 o0 = v_bf16_add_b(h0, v_bf16_mul_b(mcn_ymoe[v],     wb));
                const bfloat128 o1 = v_bf16_add_b(h1, v_bf16_mul_b(mcn_ymoe[v + 1], wb));
                mcn_xv[v] = o0; mcn_xv[v + 1] = o1;
                v_bf16_st_tnsr(hc0, h_out, o0);
                v_bf16_st_tnsr(hc1, h_out, o1);
                s0 = v_bf16_mac_acc32_b(o0, o0, s0, 0);
                s1 = v_bf16_mac_acc32_b(o1, o1, s1, 0);
            }
            const float64 tot = (s0.v1 + s0.v2) + (s1.v1 + s1.v2);
            const float64 inv = mcn_rsqrt_2n(mcn_sum64(tot, c4, c2, c1) * inv_gs + eps);
            #pragma loop_unroll(1)
            for (int v = 0; v < 20; v += 2) {
                const int col0 = base + (v << 7), col1 = col0 + 128;
                int5 wc0 = {col0, 0, 0, 0, 0}, wc1 = {col1, 0, 0, 0, 0};
                const float64_pair_t wf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc0, norm_w));
                const float64_pair_t wf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc1, norm_w));
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(mcn_xv[v]);
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(mcn_xv[v + 1]);
                float64_pair_t n0 = {(xf0.v1 * inv) * (1.0f + wf0.v1), (xf0.v2 * inv) * (1.0f + wf0.v2)};
                float64_pair_t n1 = {(xf1.v1 * inv) * (1.0f + wf1.v1), (xf1.v2 * inv) * (1.0f + wf1.v2)};
                int5 nc0 = {col0, t, 0, 0, 0}, nc1 = {col1, t, 0, 0, 0};
                v_bf16_st_tnsr(nc0, hn_out, v_convert_f32_to_bf16_all_b(n0));
                v_bf16_st_tnsr(nc1, hn_out, v_convert_f32_to_bf16_all_b(n1));
            }
        }
    }
}
