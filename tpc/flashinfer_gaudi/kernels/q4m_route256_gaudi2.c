// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Parallel Top-8-of-256 MoE Router + Exact Softmax Renorm (LUT-free, Direct safe!).
// Runs T TPCs in parallel (1 token/TPC; for T=1 idx[0..7] feeds directly as u_exp with ZERO planner launch!).
// Tensors (dim 0 fastest):
//   logits  bf16 [>=256, T]
//   w_sint  f32  [>=256]      (only read when use_f8s != 0)
//   x_sc    f32  [64, T]      (only read when use_f8s != 0)
//   idx     i32  [8, T]       (top-8 expert IDs per token)
//   rw      f32  [8, T]       (BF16-rounded normalized top-8 softmax weights)
// Index space: [T]. Params: use_f8s (i32: 0 = BF16 logits, 1 = rescale by w_sint * x_sc).
#include "ink_math_gaudi2.h"

__local__ float64 r256_ws[4];

#define R256_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline int64 r256_imax64(int64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, R256_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, R256_ALL_DG, x));
    x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c4, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c2, 0, x));
    x = v_i32_max_b(x, v_i32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 r256_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, R256_ALL_DG, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, R256_ALL_DG, x);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline float64 r256_exp1(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.0f), 88.0f);
    const float64 t  = xc * 1.4426950408889634f;
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 q = 0.0013333558f;
    q = v_f32_mac_b(q, f, 0.0096181291f);
    q = v_f32_mac_b(q, f, 0.0555041087f);
    q = v_f32_mac_b(q, f, 0.2402265070f);
    q = v_f32_mac_b(q, f, 0.6931471806f);
    q = v_f32_mac_b(q, f, 1.0f);
    return q * as_float64((n + 127) << 23);
}

static inline int64 r256_pack_key(float64 f, int64 rev_e) {
    const int64 u   = as_int64(f + 0.0f);
    const int64 ord = u ^ ((u >> 31) & (int64)0x7fffffff);
    return (ord & (int64)0xffffff00) | rev_e;
}

static inline float64 r256_key_to_f32(int64 key) {
    const int64 hi = key & (int64)0xffffff00;
    const int64 u  = hi ^ ((hi >> 31) & (int64)0x7fffff00);
    return as_float64(u);
}

void main(tensor logits, tensor w_sint, tensor x_sc, tensor idx, tensor rw, int use_f8s)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();

    const int64 ulanes = (int64)read_lane_id_4b_b();
    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    if (use_f8s) {
        for (int s = 0; s < 4; ++s) {
            int5 sc = {s << 6, 0, 0, 0, 0};
            r256_ws[s] = v_f32_ld_tnsr_b(sc, w_sint);
        }
    }

    const int64 re0 = (int64)255 - (ulanes << 1);
    const int64 re1 = re0 - (int64)1;
    const int64 kmin = (int64)0x80000000;
    const float64 lane_f = v_convert_i32_to_f32_b(ulanes, 0);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        int5 c0 = {0, t, 0, 0, 0}, c1c = {128, t, 0, 0, 0};
        const float64_pair_t f01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, logits, SW_L0CS));
        const float64_pair_t f23 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, logits, SW_L0CS));
        float64 p0 = f01.v1, p1 = f01.v2, p2 = f23.v1, p3 = f23.v2;
        if (use_f8s) {
            const float xa = s_f32_ld_g((__global__ float*)gen_addr(c0, x_sc));
            const float64_pair_t q01 = {p0 * (r256_ws[0] * xa), p1 * (r256_ws[1] * xa)};
            const float64_pair_t q23 = {p2 * (r256_ws[2] * xa), p3 * (r256_ws[3] * xa)};
            const float64_pair_t b01 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(q01));
            const float64_pair_t b23 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(q23));
            p0 = b01.v1; p1 = b01.v2; p2 = b23.v1; p3 = b23.v2;
        }

        int64 k0 = r256_pack_key(p0, re0),              k1 = r256_pack_key(p1, re1);
        int64 k2 = r256_pack_key(p2, re0 - (int64)128), k3 = r256_pack_key(p3, re1 - (int64)128);

        int64 ok = (int64)0, tmax = (int64)0;
        #pragma loop_unroll(1)
        for (int j = 0; j < 8; ++j) {
            const int64 ma = r256_imax64(v_i32_max_b(v_i32_max_b(k0, k1), v_i32_max_b(k2, k3)), c4, c2, c1);
            if (j == 0) tmax = ma;
            ok = v_i32_sel_eq_i32_b(ulanes, (int64)j, ma, ok);
            k0 = v_i32_sel_eq_i32_b(k0, ma, kmin, k0);
            k1 = v_i32_sel_eq_i32_b(k1, ma, kmin, k1);
            k2 = v_i32_sel_eq_i32_b(k2, ma, kmin, k2);
            k3 = v_i32_sel_eq_i32_b(k3, ma, kmin, k3);
        }

        const float64 ov = r256_key_to_f32(ok);
        const float64 mx = r256_key_to_f32(tmax);
        const float64 ow = v_f32_sel_less_f32_b(lane_f, 8.0f, r256_exp1(ov - mx), 0.0f);
        const float64 wn = ow * ink_recip(r256_sum64(ow, c4, c2, c1));
        const float64_pair_t wp = {wn, wn};
        v_i32_st_tnsr_partial(c0, idx, (int64)255 - (ok & (int64)0xff), 7, 0);
        v_f32_st_tnsr_partial(c0, rw,  v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wp)).v1, 7, 0);
    }
}
