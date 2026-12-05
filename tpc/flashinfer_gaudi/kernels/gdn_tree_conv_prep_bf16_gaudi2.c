// SPDX-License-Identifier: Apache-2.0
// g2e: Fused 1-launch arbitrary-tree 4-tap causal Conv1d + SiLU + L2-norm(Q * DK^-0.5, K) + V extraction
// for Qwen3.8-27B GatedDeltaNet Tree-WY verification (read-only on seq = [conv_in; qkv_r]).
//
// Tensors (dim 0 fastest):
//   0 seq      BF16 [C, N + 3]      (concatenated [conv_in(0..2); qkv_r(3..N+2)], N <= 32)
//   1 conv_w   BF16 [C, 4]          (transposed conv weights: tap 0..3)
//   2 meta     I32  [N, 7]          (rows 1,2,3 = conv_w0, conv_w1, conv_w2 into seq)
//   3 x_out    F32  [128, 2*N, HK]  (rows 0..N-1 = L2-norm K, rows N..2N-1 = L2-norm Q * 1/sqrt(128))
//   4 v_out    F32  [128, HV, N]    (post-SiLU V)
// Index space: [HK] (each work item kh processes Q[kh], K[kh], and V[kh*rep .. kh*rep+rep-1] in parallel across TPCs).

#include "norm_math_gaudi2.h"

#define MAX_N 32

__local__ int meta_i0[MAX_N];
__local__ int meta_i1[MAX_N];
__local__ int meta_i2[MAX_N];

static inline float64_pair_t bf16_to_f32_linear(bfloat128 input)
{
    bfloat128_pair_t unpacked;
    unpacked.v1 = v_bf16_unpack_b(
        input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), unpacked.v1);
    unpacked.v2 = v_bf16_unpack_b(
        input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), unpacked.v2);
    const bfloat128 first_groups = unpacked.v1;
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 1, 2, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), unpacked.v1);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 2, 0, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(first_groups, 0xFFFFFFFF, 3, 2, MkWr(1, 1), unpacked.v2);
    const float64_pair_t first = v_convert_bf16_to_f32_all_b(unpacked.v1);
    const float64_pair_t second = v_convert_bf16_to_f32_all_b(unpacked.v2);
    float64_pair_t result;
    result.v1 = first.v1;
    result.v2 = second.v1;
    return result;
}

static inline float64_pair_t load_tap(int c, int idx, tensor seq)
{
    int5 sc = {c, idx < 0 ? 0 : idx, 0, 0, 0};
    return bf16_to_f32_linear(v_bf16_ld_tnsr_b(sc, seq));
}

static inline void run_head(int c, int N, int mode, int out_h,
                            tensor seq, tensor conv_w,
                            tensor x_out, tensor v_out)
{
    const float q_scale = 0.08838834764831845f;  // 128 ** -0.5
    int5 wc = {c, 0, 0, 0, 0};
    const float64_pair_t w0 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, conv_w));
    wc[1] = 1;
    const float64_pair_t w1 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, conv_w));
    wc[1] = 2;
    const float64_pair_t w2 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, conv_w));
    wc[1] = 3;
    const float64_pair_t w3 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, conv_w));

    for (int n = 0; n < N; ++n) {
        const float64_pair_t s0 = load_tap(c, meta_i0[n], seq);
        const float64_pair_t s1 = load_tap(c, meta_i1[n], seq);
        const float64_pair_t s2 = load_tap(c, meta_i2[n], seq);
        const float64_pair_t s3 = load_tap(c, n + 3, seq);

        float64 o1 = s0.v1 * w0.v1;
        o1 = v_f32_mac_b(s1.v1, w1.v1, o1);
        o1 = v_f32_mac_b(s2.v1, w2.v1, o1);
        o1 = v_f32_mac_b(s3.v1, w3.v1, o1);

        float64 o2 = s0.v2 * w0.v2;
        o2 = v_f32_mac_b(s1.v2, w1.v2, o2);
        o2 = v_f32_mac_b(s2.v2, w2.v2, o2);
        o2 = v_f32_mac_b(s3.v2, w3.v2, o2);

        o1 = o1 * v_sigmoid_f32(o1);
        o2 = o2 * v_sigmoid_f32(o2);

        if (mode < 2) {
            const float64 sq = v_f32_mac_b(o1, o1, o2 * o2);
            const float64 s = row_sum(sq);
            float64 inv = positive_rsqrt(s + 1e-6f);
            if (mode == 0) {
                inv = inv * q_scale;
                int5 oc = {0, N + n, out_h, 0, 0};
                v_f32_st_tnsr(oc, x_out, o1 * inv);
                oc[0] = 64;
                v_f32_st_tnsr(oc, x_out, o2 * inv);
            } else {
                int5 oc = {0, n, out_h, 0, 0};
                v_f32_st_tnsr(oc, x_out, o1 * inv);
                oc[0] = 64;
                v_f32_st_tnsr(oc, x_out, o2 * inv);
            }
        } else {
            int5 oc = {0, out_h, n, 0, 0};
            v_f32_st_tnsr(oc, v_out, o1);
            oc[0] = 64;
            v_f32_st_tnsr(oc, v_out, o2);
        }
    }
}

void main(tensor seq, tensor conv_w, tensor meta, tensor x_out, tensor v_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(seq, 1) - 3;
    const int HK = get_dim_size(x_out, 2);
    const int HV = get_dim_size(v_out, 1);
    const int rep = HV / HK;

    for (int n = 0; n < N; ++n) {
        int5 mc0 = {n, 1, 0, 0, 0};
        int5 mc1 = {n, 2, 0, 0, 0};
        int5 mc2 = {n, 3, 0, 0, 0};
        meta_i0[n] = s_i32_ld_g((__global__ int*)gen_addr(mc0, meta));
        meta_i1[n] = s_i32_ld_g((__global__ int*)gen_addr(mc1, meta));
        meta_i2[n] = s_i32_ld_g((__global__ int*)gen_addr(mc2, meta));
    }

    for (int kh = start[0]; kh < end[0]; ++kh) {
        run_head(kh * 128, N, 0, kh, seq, conv_w, x_out, v_out);
        run_head((HK + kh) * 128, N, 1, kh, seq, conv_w, x_out, v_out);
        for (int r = 0; r < rep; ++r) {
            const int vh = kh * rep + r;
            run_head((2 * HK + vh) * 128, N, 2, vh, seq, conv_w, x_out, v_out);
        }
    }
}
