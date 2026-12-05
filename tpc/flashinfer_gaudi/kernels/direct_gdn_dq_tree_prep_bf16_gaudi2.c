// SPDX-License-Identifier: Apache-2.0
// g2e direct MME+SRAM kernel: 4-way VPU-interleaved fused dequant(qkv) + st_seq stash + arbitrary-tree 4-tap Conv1d
// + SiLU + L2-norm(Q * 1/sqrt(128), K) + V extraction for DSpeed (B=1, N=32, C=10240, HK=16, HV=48, DK=DV=128).
// Runs in parallel with MME(z) + MME(ba) (QK tiles 0..31 wake MME(gram)+MME(bwr) early; V tiles 32..79 overlap!).
// 100% LUT-free (64 KiB VLM) -> caches all 35 linear F32 seq rows (17.5 KiB) in VLM -> ZERO HBM re-reads for tree taps!
// Processes 2 tree nodes per step with 4-way interleaved SILU4_F32 (eliminates 4-cycle VPU RAW stalls!).
//
// Tensors (dim 0 fastest):
//   0 qkv_raw  BF16 [10240, 32]      unscaled MME(qkv) output in SRAM
//   1 sa       F32  [1, 32]          activation FP8 scale in SRAM
//   2 swb      F32  [10240]          pre-interleaved weight scales [even 64, odd 64] per 128 cols in HBM
//   3 conv_w   BF16 [10240, 4]       transposed conv weights (taps 0..3) in HBM
//   4 conv_in  BF16 [10240, 3]       incoming 3-row conv history in HBM
//   5 meta     I32  [32, 7]          tree metadata (rows 1,2,3 = conv_w0, conv_w1, conv_w2 into seq[0..34])
//   6 X_sram   F32  [128, 64, 16]    SRAM X = [L2(K)[0..31]; L2(Q)*DK^-0.5[32..63]]
//   7 V_sram   F32  [128, 48, 32]    SRAM post-SiLU V (matches gdn_tree_wyod vals)
//   8 st_x     F32  [128, 64, 16]    HBM stashed X (matches gdn_tree_commit x_in)
//   9 st_seq   BF16 [10240, 35]      HBM stashed [conv_in(0..2); dq(qkv)(3..34)] (matches direct_conv_commit)
// Index space: dim 0 = tile in [0..80) (0..15: Q, 16..31: K, 32..79: V).

#include "norm_math_gaudi2.h"

#define QK 2048
#define MAX_N 32

__local__ int meta_i0[MAX_N];
__local__ int meta_i1[MAX_N];
__local__ int meta_i2[MAX_N];
__local__ float64 seq_lo[MAX_N + 3];
__local__ float64 seq_hi[MAX_N + 3];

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

#define SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                            \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                           \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                           \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                           \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                           \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                 \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                 \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                 \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                 \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                       \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                       \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                       \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                       \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                     \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                     \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                     \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                     \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f, p2_ = 0.0096181291f, p3_ = 0.0096181291f;   \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);       \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);       \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);       \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);       \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);       \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);       \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;               \
    const float64 d0_ = 1.0f + p0_ * (*((float64*)&b0_));                                         \
    const float64 d1_ = 1.0f + p1_ * (*((float64*)&b1_));                                         \
    const float64 d2_ = 1.0f + p2_ * (*((float64*)&b2_));                                         \
    const float64 d3_ = 1.0f + p3_ * (*((float64*)&b3_));                                         \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                  \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                  \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                  \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                  \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                               \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                               \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                               \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                               \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                               \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                               \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                   \
} while (0)

void main(tensor qkv_raw, tensor sa, tensor swb, tensor conv_w, tensor conv_in, tensor meta,
          tensor X_sram, tensor V_sram, tensor st_x, tensor st_seq)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(qkv_raw, 1);  // 32 (even)
    const float q_scale = 0.08838834764831845f;  // 128 ** -0.5

    for (int n = 0; n < N; ++n) {
        int5 mc0 = {n, 1, 0, 0, 0};
        int5 mc1 = {n, 2, 0, 0, 0};
        int5 mc2 = {n, 3, 0, 0, 0};
        int i0 = s_i32_ld_g((__global__ int*)gen_addr(mc0, meta));
        int i1 = s_i32_ld_g((__global__ int*)gen_addr(mc1, meta));
        int i2 = s_i32_ld_g((__global__ int*)gen_addr(mc2, meta));
        meta_i0[n] = i0 < 0 ? 0 : i0;
        meta_i1[n] = i1 < 0 ? 0 : i1;
        meta_i2[n] = i2 < 0 ? 0 : i2;
    }

    for (int tile = start[0]; tile < end[0]; ++tile) {
        const int c = tile * 128;

        int5 wc = {c, 0, 0, 0, 0};
        const float64 sw1 = v_f32_ld_tnsr_b(wc, swb);
        wc[0] = c + 64;
        const float64 sw2 = v_f32_ld_tnsr_b(wc, swb);
        wc[0] = c;
        const float64_pair_t w0 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 1;
        const float64_pair_t w1 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 2;
        const float64_pair_t w2 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, conv_w));
        wc[1] = 3;
        const float64_pair_t w3 = bf16_to_f32_linear(v_bf16_ld_tnsr_b(wc, conv_w));

        for (int k = 0; k < 3; ++k) {
            int5 hc = {c, k, 0, 0, 0};
            const bfloat128 hv = v_bf16_ld_tnsr_b(hc, conv_in);
            v_bf16_st_tnsr(hc, st_seq, hv);
            const float64_pair_t hf = bf16_to_f32_linear(hv);
            seq_lo[k] = hf.v1;
            seq_hi[k] = hf.v2;
        }

        int5 rc0 = {c, 0, 0, 0, 0}, rc1 = {c, 1, 0, 0, 0};
        int5 ac0 = {0, 0, 0, 0, 0}, ac1 = {0, 1, 0, 0, 0};
        for (int n = 0; n < N; n += 2) {
            rc0[1] = n; rc1[1] = n + 1;
            ac0[1] = n; ac1[1] = n + 1;
            float64_pair_t dq0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc0, qkv_raw));
            float64_pair_t dq1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc1, qkv_raw));
            const float64 a0 = v_broadcast_element_f32(v_f32_ld_tnsr_b(ac0, sa), 0);
            const float64 a1 = v_broadcast_element_f32(v_f32_ld_tnsr_b(ac1, sa), 0);
            dq0.v1 = dq0.v1 * (sw1 * a0); dq0.v2 = dq0.v2 * (sw2 * a0);
            dq1.v1 = dq1.v1 * (sw1 * a1); dq1.v2 = dq1.v2 * (sw2 * a1);
            const bfloat128 bf0 = v_convert_f32_to_bf16_all_b(dq0);
            const bfloat128 bf1 = v_convert_f32_to_bf16_all_b(dq1);
            int5 sq0 = {c, n + 3, 0, 0, 0}, sq1 = {c, n + 4, 0, 0, 0};
            v_bf16_st_tnsr(sq0, st_seq, bf0);
            v_bf16_st_tnsr(sq1, st_seq, bf1);
            const float64_pair_t df0 = bf16_to_f32_linear(bf0);
            const float64_pair_t df1 = bf16_to_f32_linear(bf1);
            seq_lo[n + 3] = df0.v1; seq_hi[n + 3] = df0.v2;
            seq_lo[n + 4] = df1.v1; seq_hi[n + 4] = df1.v2;
        }

        const int is_qk = (c < 2 * QK);
        const int is_k = (c >= QK);
        const int head = (c - (is_k ? QK : 0)) >> 7;
        const int row_base = is_k ? 0 : N;
        const int vh = tile - 32;

        for (int n = 0; n < N; n += 2) {
            const int a0 = meta_i0[n],     a1 = meta_i1[n],     a2 = meta_i2[n],     a3 = n + 3;
            const int b0 = meta_i0[n + 1], b1 = meta_i1[n + 1], b2 = meta_i2[n + 1], b3 = n + 4;

            float64 z0 = seq_lo[a0] * w0.v1, z1 = seq_hi[a0] * w0.v2;
            float64 z2 = seq_lo[b0] * w0.v1, z3 = seq_hi[b0] * w0.v2;
            z0 = v_f32_mac_b(seq_lo[a1], w1.v1, z0); z1 = v_f32_mac_b(seq_hi[a1], w1.v2, z1);
            z2 = v_f32_mac_b(seq_lo[b1], w1.v1, z2); z3 = v_f32_mac_b(seq_hi[b1], w1.v2, z3);
            z0 = v_f32_mac_b(seq_lo[a2], w2.v1, z0); z1 = v_f32_mac_b(seq_hi[a2], w2.v2, z1);
            z2 = v_f32_mac_b(seq_lo[b2], w2.v1, z2); z3 = v_f32_mac_b(seq_hi[b2], w2.v2, z3);
            z0 = v_f32_mac_b(seq_lo[a3], w3.v1, z0); z1 = v_f32_mac_b(seq_hi[a3], w3.v2, z1);
            z2 = v_f32_mac_b(seq_lo[b3], w3.v1, z2); z3 = v_f32_mac_b(seq_hi[b3], w3.v2, z3);

            float64 o0, o1, o2, o3;
            SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3);

            if (is_qk) {
                const float64 sqa = v_f32_mac_b(o0, o0, o1 * o1);
                const float64 sqb = v_f32_mac_b(o2, o2, o3 * o3);
                float64 inva = positive_rsqrt(row_sum(sqa) + 1.0e-6f);
                float64 invb = positive_rsqrt(row_sum(sqb) + 1.0e-6f);
                if (!is_k) {
                    inva = inva * q_scale;
                    invb = invb * q_scale;
                }
                o0 = o0 * inva; o1 = o1 * inva;
                o2 = o2 * invb; o3 = o3 * invb;
                int5 xca = {0, row_base + n,     head, 0, 0};
                int5 xcb = {0, row_base + n + 1, head, 0, 0};
                v_f32_st_tnsr(xca, X_sram, o0); v_f32_st_tnsr(xca, st_x, o0);
                v_f32_st_tnsr(xcb, X_sram, o2); v_f32_st_tnsr(xcb, st_x, o2);
                xca[0] = 64; xcb[0] = 64;
                v_f32_st_tnsr(xca, X_sram, o1); v_f32_st_tnsr(xca, st_x, o1);
                v_f32_st_tnsr(xcb, X_sram, o3); v_f32_st_tnsr(xcb, st_x, o3);
            } else {
                int5 vca = {0, vh, n,     0, 0};
                int5 vcb = {0, vh, n + 1, 0, 0};
                v_f32_st_tnsr(vca, V_sram, o0);
                v_f32_st_tnsr(vcb, V_sram, o2);
                vca[0] = 64; vcb[0] = 64;
                v_f32_st_tnsr(vca, V_sram, o1);
                v_f32_st_tnsr(vcb, V_sram, o3);
            }
        }
    }
}
