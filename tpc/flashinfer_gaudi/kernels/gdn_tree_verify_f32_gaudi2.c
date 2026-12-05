// SPDX-License-Identifier: Apache-2.0
// g2e: Arbitrary-tree VLM-resident DFS-stack GatedDeltaNet verifier for Qwen3.8-27B (read-only on ssm_in).
//
// Key design:
//   - Index space [HV] (= 48 = 2 exact waves on 24 Gaudi2 TPCs) with exact disjoint output access patterns.
//   - Each work item owns one value head vh and sweeps 16 V-tiles of ROWS=8 rows across DV=128.
//   - Hoists meta, q[0..N-1], k[0..N-1] (in VLM), k.q, exp(g), beta (in 3 VRF vectors!) ONCE per head,
//     eliminating 16x redundant loads/exp/dot-products and all inner-loop scalar HBM stalls.
//   - Lightest-first DFS guarantees at most floor(log2(N)) <= 4 active stack slots for ANY N=32 tree
//     (MAX_SLOTS = 6 supports arbitrary trees up to 126 nodes), so stack_lo/stack_hi + k/q buffers use 56 KiB VLM:
//     ZERO HBM scratchpad allocation and ZERO HBM traffic at branching nodes!
//   - Computes all 16 dot products (S.k and S.q for 8 rows) simultaneously in ONE 64-lane interleaving reduction tree
//     with paired eager merging (low VRF pressure), single-cycle shuffle broadcasts, and emits both
//     core_out [128, HV, N] and delta stash ds_out [128, HV, N] for O(1)-reduction tree commit!
//
// Tensors (dim 0 fastest):
//   0 ssm_in  F32 [128, 128, HV]    (read-only initial recurrent state)
//   1 q_in    F32 [128, HK, N]      (L2-normalized * 1/sqrt(128), N <= 32)
//   2 k_in    F32 [128, HK, N]      (L2-normalized)
//   3 v_in    F32 [128, HV, N]
//   4 g_in    F32 [HV, N]           (log-decay)
//   5 b_in    F32 [HV, N]           (beta)
//   6 meta    I32 [N, 7]            (row 4=dfs_order, row 5=load_slot, row 6=save_slot)
//   7 out     F32 [128, HV, N]      (core GDN output)
//   8 ds_out  F32 [128, HV, N]      (per-node delta vector for fast outer-product path commit)
// Index space: [HV] (one value head per work item).

#define ROWS 8
#define MAX_SLOTS 6
#define MAX_N 32

__local__ float64 stack_lo[MAX_SLOTS * ROWS];
__local__ float64 stack_hi[MAX_SLOTS * ROWS];
__local__ float64 k_lo_vlm[MAX_N];
__local__ float64 k_hi_vlm[MAX_N];
__local__ float64 q_lo_vlm[MAX_N];
__local__ float64 q_hi_vlm[MAX_N];

__local__ int meta_ord[MAX_N];
__local__ int meta_ls[MAX_N];
__local__ int meta_ss[MAX_N];

#define XOR_LUT(name, m)                                                                                       \
    uint64 name##_bytes = 0x80808080;                                                                          \
    name##_bytes += v_u32_xor_b(read_lane_id_4b_b() * 0x01010101, (m) * 0x01010101);                           \
    name##_bytes = v_u32_mov_group_b(name##_bytes, 0xFFFFFFFF, (SW_GROUP1_EN | SW_DUAL_GROUP0_EN), name##_bytes, \
                                     1, 0);                                                                    \
    name##_bytes = v_u32_add_vb(name##_bytes, 0x20202020, 0, name##_bytes, to_bool64(pred_group_1));           \
    name##_bytes = v_u32_mov_dual_group_all_b(name##_bytes, 0xFFFFFFFF, 0, 0, 0, 0,                            \
                                              MkWrA(0b11, 0b11, 0b11, 0b11), 0);                               \
    const uchar256 name = (uchar256)name##_bytes;

#define XOR8(v) v_f32_mov_group_b((v), 0xFFFFFFFF, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |           \
                                  SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, (v), 1, 0)
#define XOR16(v) v_f32_mov_dual_group_all_b((v), 0xFFFFFFFF, 1, 0, 3, 2, MkWrA(0b11, 0b11, 0b11, 0b11), (v))
#define XOR32(v) v_f32_mov_dual_group_all_b((v), 0xFFFFFFFF, 2, 3, 0, 1, MkWrA(0b11, 0b11, 0b11, 0b11), (v))
#define MERGE(a, b, keep_a, partner) \
    (v_f32_mov_vb((a), 0, (b), (keep_a)) + partner(v_f32_mov_vb((b), 0, (a), (keep_a))))
#define P1(v) v_f32_shuffle_b((v), lut_x1, 0, (v))
#define P2(v) v_f32_shuffle_b((v), lut_x2, 0, (v))
#define P4(v) v_f32_shuffle_b((v), lut_x4, 0, (v))

static inline uchar256 make_shuf_const(unsigned char idx)
{
    const uchar256 v = (uchar256)idx;
    return v;
}

static inline float64 exp_vec_f32(float64 x)
{
    const float64 xc = v_f32_max_b(x, -87.0f);
    const float64 t = xc * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0096181291f;
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 bits = (n + 127) << 23;
    const float64 r = p * (*((float64*)&bits));
    return v_f32_sel_leq_f32_b(x, -87.0f, 0.0f, r);
}

void main(tensor ssm_in, tensor q_in, tensor k_in, tensor v_in, tensor g_in, tensor b_in, tensor meta,
          tensor out, tensor ds_out)
{
    const float64 zero = 0.0f;
    const uint64 lanes = read_lane_id_4b_b();
    const bool256 pred_group_1 = v_i1_mov_flavor_b(0xffffffff, 1, 0, (bool256)0);
    XOR_LUT(lut_x1, 1)
    XOR_LUT(lut_x2, 2)
    XOR_LUT(lut_x4, 4)
    const bool64 keep1 = v_u32_cmp_eq_b(lanes & 1, 0);
    const bool64 keep2 = v_u32_cmp_eq_b(lanes & 2, 0);
    const bool64 keep4 = v_u32_cmp_eq_b(lanes & 4, 0);
    const bool64 keep8 = v_u32_cmp_eq_b(lanes & 8, 0);

    const int all_dg = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    const uchar256 sh0 = make_shuf_const(0x80);
    const uchar256 sh1 = make_shuf_const(0x81);
    const uchar256 sh2 = make_shuf_const(0x82);
    const uchar256 sh3 = make_shuf_const(0x83);
    const uchar256 sh4 = make_shuf_const(0x84);
    const uchar256 sh5 = make_shuf_const(0x85);
    const uchar256 sh6 = make_shuf_const(0x86);
    const uchar256 sh7 = make_shuf_const(0x87);

    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int N = get_dim_size(q_in, 2);
    const int HK = get_dim_size(q_in, 1);
    const int HV = get_dim_size(v_in, 1);
    const int rep = HV / HK;

    // Load DFS traversal metadata into SLM once per TPC core
    for (int step = 0; step < N; ++step) {
        int5 mc_ord = {step, 4, 0, 0, 0};
        int5 mc_ls  = {step, 5, 0, 0, 0};
        int5 mc_ss  = {step, 6, 0, 0, 0};
        meta_ord[step] = s_i32_ld_g((__global__ int*)gen_addr(mc_ord, meta));
        meta_ls[step]  = s_i32_ld_g((__global__ int*)gen_addr(mc_ls, meta));
        meta_ss[step]  = s_i32_ld_g((__global__ int*)gen_addr(mc_ss, meta));
    }

    int prev_kh = -1;
    float64 kq_vec = zero;

    for (int vh = begin[0]; vh < end[0]; ++vh) {
        const int kh = vh / rep;

        // Hoist k, q, and k.q once per key head across all 16 V-tiles (and shared across value heads of same kh)
        if (kh != prev_kh) {
            kq_vec = zero;
            for (int step = 0; step < N; ++step) {
                const int t = meta_ord[step];
                int5 qkc = {0, kh, t, 0, 0};
                const float64 k_lo = v_f32_ld_tnsr_b(qkc, k_in);
                const float64 q_lo = v_f32_ld_tnsr_b(qkc, q_in);
                qkc[0] = 64;
                const float64 k_hi = v_f32_ld_tnsr_b(qkc, k_in);
                const float64 q_hi = v_f32_ld_tnsr_b(qkc, q_in);
                k_lo_vlm[step] = k_lo;
                k_hi_vlm[step] = k_hi;
                q_lo_vlm[step] = q_lo;
                q_hi_vlm[step] = q_hi;

                float64 kq = v_f32_mac_b(k_hi, q_hi, k_lo * q_lo);
                kq += P1(kq);
                kq += P2(kq);
                kq += P4(kq);
                kq += XOR8(kq);
                kq += XOR16(kq);
                kq += XOR32(kq);
                const bool64 ms = v_u32_cmp_eq_b(lanes, (unsigned int)step);
                kq_vec = v_f32_mov_vb(kq, 0, kq_vec, ms);
            }
            prev_kh = kh;
        }

        // Hoist g & beta for all N steps of this vh into 2 VRF vectors; compute ALL N exps in ONE SIMD call!
        float64 g_vec = zero;
        float64 beta_vec = zero;
        for (int step = 0; step < N; ++step) {
            const int t = meta_ord[step];
            int5 gbc = {vh, t, 0, 0, 0};
            const float g_sc = s_f32_ld_g((__global__ float*)gen_addr(gbc, g_in));
            const float b_sc = s_f32_ld_g((__global__ float*)gen_addr(gbc, b_in));
            const bool64 ms = v_u32_cmp_eq_b(lanes, (unsigned int)step);
            g_vec = v_f32_mov_vb((float64)g_sc, 0, g_vec, ms);
            beta_vec = v_f32_mov_vb((float64)b_sc, 0, beta_vec, ms);
        }
        const float64 dec_vec = exp_vec_f32(g_vec);

        for (int tile = 0; tile < 16; ++tile) {
            const int v0 = tile * ROWS;

            float64 s_lo[ROWS];
            float64 s_hi[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                int5 sc = {0, v0 + r, vh, 0, 0};
                s_lo[r] = v_f32_ld_tnsr_b(sc, ssm_in);
                sc[0] = 64;
                s_hi[r] = v_f32_ld_tnsr_b(sc, ssm_in);
            }

            for (int step = 0; step < N; ++step) {
                const int t  = meta_ord[step];
                const int ls = meta_ls[step];
                const int ss = meta_ss[step];

                if (ls >= 0) {
                    const int base = ls * ROWS;
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        s_lo[r] = stack_lo[base + r];
                        s_hi[r] = stack_hi[base + r];
                    }
                }

                const float64 k_lo = k_lo_vlm[step];
                const float64 k_hi = k_hi_vlm[step];
                const float64 q_lo = q_lo_vlm[step];
                const float64 q_hi = q_hi_vlm[step];

                int5 vc = {v0, vh, t, 0, 0};
                const float64 v_vec = v_f32_ld_tnsr_b(vc, v_in);

                const float64 decay = v_broadcast_element_f32(dec_vec, step);
                const float64 beta  = v_broadcast_element_f32(beta_vec, step);
                const float64 kq    = v_broadcast_element_f32(kq_vec, step);

                // Paired eager 16-way reduction for S.k (lanes 0..7) and S.q (lanes 8..15) with low VRF pressure
                float64 level1[ROWS];
                #pragma unroll
                for (int r = 0; r < ROWS / 2; ++r) {
                    const float64 sk0 = v_f32_mac_b(s_hi[2 * r],     k_hi, s_lo[2 * r]     * k_lo);
                    const float64 sk1 = v_f32_mac_b(s_hi[2 * r + 1], k_hi, s_lo[2 * r + 1] * k_lo);
                    level1[r] = MERGE(sk0, sk1, keep1, P1);
                    const float64 sq0 = v_f32_mac_b(s_hi[2 * r],     q_hi, s_lo[2 * r]     * q_lo);
                    const float64 sq1 = v_f32_mac_b(s_hi[2 * r + 1], q_hi, s_lo[2 * r + 1] * q_lo);
                    level1[ROWS / 2 + r] = MERGE(sq0, sq1, keep1, P1);
                }
                const float64 l2_0 = MERGE(level1[0], level1[1], keep2, P2);
                const float64 l2_1 = MERGE(level1[2], level1[3], keep2, P2);
                const float64 l2_2 = MERGE(level1[4], level1[5], keep2, P2);
                const float64 l2_3 = MERGE(level1[6], level1[7], keep2, P2);
                const float64 l3_0 = MERGE(l2_0, l2_1, keep4, P4);
                const float64 l3_1 = MERGE(l2_2, l2_3, keep4, P4);
                float64 sums = MERGE(l3_0, l3_1, keep8, XOR8);
                sums += XOR16(sums);
                sums += XOR32(sums);

                const float64 q_sums = XOR8(sums);
                const float64 delta = (v_vec - sums * decay) * beta;
                const float64 out_vec = v_f32_mac_b(delta, kq, q_sums * decay);

                // Replicate lanes 0..7 to all 4 dual-groups once, then 1-cycle VPU shuffle broadcast per row
                const float64 dr = v_f32_mov_dual_group_all_b(delta, 0xffffffff, 0, 0, 0, 0, all_dg, delta);
                const float64 d0 = v_f32_shuffle_b(dr, sh0, 0, zero);
                const float64 d1 = v_f32_shuffle_b(dr, sh1, 0, zero);
                const float64 d2 = v_f32_shuffle_b(dr, sh2, 0, zero);
                const float64 d3 = v_f32_shuffle_b(dr, sh3, 0, zero);
                const float64 d4 = v_f32_shuffle_b(dr, sh4, 0, zero);
                const float64 d5 = v_f32_shuffle_b(dr, sh5, 0, zero);
                const float64 d6 = v_f32_shuffle_b(dr, sh6, 0, zero);
                const float64 d7 = v_f32_shuffle_b(dr, sh7, 0, zero);

                s_lo[0] = v_f32_mac_b(k_lo, d0, s_lo[0] * decay);
                s_hi[0] = v_f32_mac_b(k_hi, d0, s_hi[0] * decay);
                s_lo[1] = v_f32_mac_b(k_lo, d1, s_lo[1] * decay);
                s_hi[1] = v_f32_mac_b(k_hi, d1, s_hi[1] * decay);
                s_lo[2] = v_f32_mac_b(k_lo, d2, s_lo[2] * decay);
                s_hi[2] = v_f32_mac_b(k_hi, d2, s_hi[2] * decay);
                s_lo[3] = v_f32_mac_b(k_lo, d3, s_lo[3] * decay);
                s_hi[3] = v_f32_mac_b(k_hi, d3, s_hi[3] * decay);
                s_lo[4] = v_f32_mac_b(k_lo, d4, s_lo[4] * decay);
                s_hi[4] = v_f32_mac_b(k_hi, d4, s_hi[4] * decay);
                s_lo[5] = v_f32_mac_b(k_lo, d5, s_lo[5] * decay);
                s_hi[5] = v_f32_mac_b(k_hi, d5, s_hi[5] * decay);
                s_lo[6] = v_f32_mac_b(k_lo, d6, s_lo[6] * decay);
                s_hi[6] = v_f32_mac_b(k_hi, d6, s_hi[6] * decay);
                s_lo[7] = v_f32_mac_b(k_lo, d7, s_lo[7] * decay);
                s_hi[7] = v_f32_mac_b(k_hi, d7, s_hi[7] * decay);

                v_f32_st_tnsr_partial(vc, out, out_vec, ROWS - 1, 0);
                v_f32_st_tnsr_partial(vc, ds_out, delta, ROWS - 1, 0);

                if (ss >= 0) {
                    const int base = ss * ROWS;
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        stack_lo[base + r] = s_lo[r];
                        stack_hi[base + r] = s_hi[r];
                    }
                }
            }
        }
    }
}
