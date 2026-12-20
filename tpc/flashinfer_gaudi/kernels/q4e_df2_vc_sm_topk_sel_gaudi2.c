// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp / Qwen4Moe DFlash2 VeriCompact: 3-layer softmax + mean_si(prob) + exact Top-n_pick (b=32, n_pick <= 62)
// + dual-sentinel VRF->SRF handoff + chronological sort -> sel_pos[2048].
// Exact paper VeriCompact selection logic reusing m15_math_gaudi2.h helpers!
// Tensors (dim 0 fastest):
//   sc32_in f32 [max_b32, 3]
//   sel_pos i32 [2048]
//   scr     i32 [64]          (256B line for race-free VRF->SRF handoff)
// Index space: [1].
// Params: ctx_pos, sink, dist, local, start_blk, end_blk, sm_scale_bits, use_sc32.
#include "m15_math_gaudi2.h"

__local__ float64 q4vc3_acc[128];  // 32 KiB VLM (up to 8192 blocks = 262K ctx!)
__local__ int q4vc3_pick[64];

static inline int64 q4vc3_min64_i32(int64 x) {
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, 0));
    const int64 a = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x80, 0, x), v_i32_shuffle_b(x, (uchar256)0x81, 0, x));
    const int64 b = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x82, 0, x), v_i32_shuffle_b(x, (uchar256)0x83, 0, x));
    const int64 c = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x84, 0, x), v_i32_shuffle_b(x, (uchar256)0x85, 0, x));
    const int64 d = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x86, 0, x), v_i32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));
}

void main(tensor sc32_in, tensor sel_pos, tensor scr,
          int ctx_pos, int sink, int dist, int local, int start_blk, int end_blk, int sm_scale_bits, int use_sc32)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int n_pick = dist >> 5;
    if (ctx_pos <= 2048 || use_sc32 == 0 || end_blk <= start_blk + n_pick) {
        const int base = (ctx_pos > 2048) ? (ctx_pos - 2048) : 0;
        const int n = (ctx_pos > 2048) ? 2048 : ctx_pos;
        for (int i = 0; i < n; ++i) {
            int5 oc = {i, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), base + i);
        }
        cache_flush();
        return;
    }

    const int64 lanes = (int64)read_lane_id_4b_b();
    const uint64 ulanes = (uint64)lanes;
    const int v_beg = start_blk >> 6;
    const int v_end = (end_blk + 63) >> 6;
    const float64 neg_inf = (float64)(-1.0e30f);
    const float64 neg_one = (float64)(-1.0f);
    const float64 neg_two = (float64)(-2.0f);
    const float64 log2e_s = (float64)(1.4426950408889634f * as_float(sm_scale_bits));
    const float64 inv3 = (float64)(1.0f / 3.0f);

    for (int vi = v_beg; vi < v_end; ++vi) q4vc3_acc[vi] = (float64)0.0f;

    // 3-layer softmax(sc32 * sm_scale) accumulated in q4vc3_acc (fits easily in 32 KiB VLM)
    for (int si = 0; si < 3; ++si) {
        float64 vmax = neg_inf;
        for (int vi = v_beg; vi < v_end; ++vi) {
            const int b0 = vi << 6;
            const int64 bidx = lanes + b0;
            int5 ic = {b0, si, 0, 0, 0};
            const float64 x = v_f32_ld_tnsr_b(ic, sc32_in, SW_L0CS);
            const bool64 ok = v_i32_cmp_leq_b((int64)start_blk, bidx) & v_i32_cmp_less_b(bidx, end_blk);
            vmax = v_f32_max_b(vmax, v_f32_mov_vb(x, 0, neg_inf, ok, 0));
        }
        vmax = m5_r_max64(vmax);
        const float64 neg_m = -(vmax * log2e_s);

        float64 esum = (float64)0.0f;
        for (int vi = v_beg; vi < v_end; ++vi) {
            const int b0 = vi << 6;
            const int64 bidx = lanes + b0;
            int5 ic = {b0, si, 0, 0, 0};
            const float64 x = v_f32_ld_tnsr_b(ic, sc32_in, SW_L0CS);
            const bool64 ok = v_i32_cmp_leq_b((int64)start_blk, bidx) & v_i32_cmp_less_b(bidx, end_blk);
            const float64 e = v_f32_mov_vb(m15_exp2_le0_64(v_f32_mac_b(x, log2e_s, neg_m)), 0, (float64)0.0f, ok, 0);
            esum += e;
        }
        const float64 inv = m15_recip_fast64(v_f32_max_b(m5_r_sum64(esum), (float64)1.0e-30f));
        for (int vi = v_beg; vi < v_end; ++vi) {
            const int b0 = vi << 6;
            const int64 bidx = lanes + b0;
            int5 ic = {b0, si, 0, 0, 0};
            const float64 x = v_f32_ld_tnsr_b(ic, sc32_in, SW_L0CS);
            const bool64 ok = v_i32_cmp_leq_b((int64)start_blk, bidx) & v_i32_cmp_less_b(bidx, end_blk);
            const float64 e = v_f32_mov_vb(m15_exp2_le0_64(v_f32_mac_b(x, log2e_s, neg_m)), 0, (float64)0.0f, ok, 0);
            q4vc3_acc[vi] += e * inv;
        }
    }

    for (int vi = v_beg; vi < v_end; ++vi) {
        const int64 bidx = lanes + (vi << 6);
        const bool64 ok = v_i32_cmp_leq_b((int64)start_blk, bidx) & v_i32_cmp_less_b(bidx, end_blk);
        q4vc3_acc[vi] = v_f32_mov_vb(q4vc3_acc[vi] * inv3, 0, neg_one, ok, 0);
    }

    // Strict exact Top-n_pick selection (n_pick <= 62)
    int64 pick_v = (int64)0;
    for (int k = 0; k < n_pick; ++k) {
        float64 best_v = neg_one;
        for (int vi = v_beg; vi < v_end; ++vi) best_v = v_f32_max_b(best_v, q4vc3_acc[vi]);
        best_v = m5_r_max64(best_v);
        int64 best_i = (int64)0x7fffffff;
        for (int vi = v_beg; vi < v_end; ++vi) {
            const int64 cand = v_i32_sel_eq_f32_b(q4vc3_acc[vi], best_v, lanes + (vi << 6), 0x7fffffff);
            best_i = v_i32_min_b(best_i, cand);
        }
        best_i = q4vc3_min64_i32(best_i);
        pick_v = v_i32_sel_eq_u32_b(ulanes, (uint64)k, best_i, pick_v);
        for (int vi = v_beg; vi < v_end; ++vi) {
            const bool64 hit = v_i32_cmp_eq_b(lanes + (vi << 6), best_i);
            q4vc3_acc[vi] = v_f32_mov_vb(neg_two, 0, q4vc3_acc[vi], hit, 0);
        }
    }

    // Single dual-sentinel VRF -> SRF handoff
    int5 m0c = {62, 0, 0, 0, 0}, m1c = {63, 0, 0, 0, 0}, zc = {0, 0, 0, 0, 0};
    const unsigned mag0 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, scr), SW_L0CD)) ^ 0xA5A55A5Au;
    const unsigned mag1 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, scr), SW_L0CD)) ^ 0x5A5AA5A5u;
    uint64 pv_u = as_uint64(pick_v);
    pv_u = v_u32_sel_eq_u32_b(ulanes, 62u, (uint64)mag0, pv_u);
    pv_u = v_u32_sel_eq_u32_b(ulanes, 63u, (uint64)mag1, pv_u);
    v_u32_st_tnsr(zc, scr, pv_u);
    #pragma loop_unroll(1)
    for (int spin = 0; spin < 4096; ++spin) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        const unsigned g0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, scr), SW_L0CD);
        const unsigned g1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, scr), SW_L0CD);
        if (g0 == mag0 && g1 == mag1) break;
    }
    __global__ int* rp = (__global__ int*)gen_addr(zc, scr);
    for (int k = 0; k < n_pick; ++k) q4vc3_pick[k] = s_i32_ld_g_inc(&rp);

    // Chronological insertion sort
    for (int i = 1; i < n_pick; ++i) {
        const int key = q4vc3_pick[i];
        int j = i - 1;
        while (j >= 0 && q4vc3_pick[j] > key) {
            q4vc3_pick[j + 1] = q4vc3_pick[j];
            --j;
        }
        q4vc3_pick[j + 1] = key;
    }

    int w = 0;
    for (int i = 0; i < sink; ++i) {
        int5 oc = {w++, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), i);
    }
    for (int k = 0; k < n_pick; ++k) {
        const int base = q4vc3_pick[k] << 5;
        for (int o = 0; o < 32; ++o) {
            int5 oc = {w++, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), base + o);
        }
    }
    const int loc_base = ctx_pos - local;
    for (int i = 0; i < local; ++i) {
        int5 oc = {w++, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), loc_base + i);
    }
    cache_flush();
}
