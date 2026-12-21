// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 VeriCompact Pass 3: reduce mean_si(max_{kv,g}(prob)), select top-n_pick blocks (n_pick <= 62),
// sort chronologically via single dual-sentinel VRF->SRF handoff, and write sel_pos[2048].
// Tensors (dim 0 fastest):
//   pr_in   f32 [max_blks, 16, 2, 3]
//   sel_pos i32 [2048]
//   scr     i32 [64]            (256B line for race-free VRF->SRF handoff)
// Index space: [1]. Params: ctx_pos, sink, dist, local, blk_sz, start_blk, end_blk.
#include "m15_math_gaudi2.h"

__local__ float64 m15_vc_sc[128];  // 128 * 256 B = 32 KiB VLM (up to 8192 blocks = 262K ctx!)
__local__ int m15_vc_pick[64];

static inline int64 m15_vc_min64_i32(int64 x) {
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, 0));
    const int64 a = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x80, 0, x), v_i32_shuffle_b(x, (uchar256)0x81, 0, x));
    const int64 b = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x82, 0, x), v_i32_shuffle_b(x, (uchar256)0x83, 0, x));
    const int64 c = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x84, 0, x), v_i32_shuffle_b(x, (uchar256)0x85, 0, x));
    const int64 d = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x86, 0, x), v_i32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));
}

void main(tensor pr_in, tensor sel_pos, tensor scr,
          int ctx_pos, int sink, int dist, int local, int blk_sz, int start_blk, int end_blk)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int64 lanes = (int64)read_lane_id_4b_b();
    const uint64 ulanes = (uint64)lanes;
    if (end_blk > 8192) end_blk = 8192;
    const int v_beg = start_blk >> 6;
    int v_end = (end_blk + 63) >> 6;
    if (v_beg < 0) return;
    if (v_beg >= 128 || v_beg >= v_end) return;
    if (v_end > 128) v_end = 128;
    const int n_pick = dist / blk_sz;
    const float64 neg_one = (float64)(-1.0f);
    const float64 neg_two = (float64)(-2.0f);
    const float inv3 = 1.0f / 3.0f;

    for (int vi = v_beg; vi < v_end; ++vi) {
        const int b0 = vi << 6;
        const int64 bidx = lanes + b0;
        float64 sum_l = (float64)0.0f;
        for (int si = 0; si < 3; ++si) {
            float64 mx = (float64)0.0f;
            for (int kv = 0; kv < 2; ++kv) {
                for (int g = 0; g < 16; ++g) {
                    int5 ic = {b0, g, kv, si, 0};
                    mx = v_f32_max_b(mx, v_f32_ld_tnsr_b(ic, pr_in, SW_L0CS));
                }
            }
            sum_l += mx;
        }
        const bool64 ok = v_i32_cmp_leq_b((int64)start_blk, bidx) & v_i32_cmp_less_b(bidx, end_blk);
        m15_vc_sc[vi] = v_f32_mov_vb(sum_l * inv3, 0, neg_one, ok, 0);
    }

    int64 pick_v = (int64)0;
    for (int k = 0; k < n_pick; ++k) {
        float64 best_v = neg_one;
        for (int vi = v_beg; vi < v_end; ++vi) {
            best_v = v_f32_max_b(best_v, m15_vc_sc[vi]);
        }
        best_v = m5_r_max64(best_v);
        int64 best_i = (int64)0x7fffffff;
        for (int vi = v_beg; vi < v_end; ++vi) {
            const int64 cand = v_i32_sel_eq_f32_b(m15_vc_sc[vi], best_v, lanes + (vi << 6), 0x7fffffff);
            best_i = v_i32_min_b(best_i, cand);
        }
        best_i = m15_vc_min64_i32(best_i);
        pick_v = v_i32_sel_eq_u32_b(ulanes, (uint64)k, best_i, pick_v);
        // Vectorized mask of selected block across all v_beg..v_end (zero scalar extract!)
        for (int vi = v_beg; vi < v_end; ++vi) {
            const bool64 hit = v_i32_cmp_eq_b(lanes + (vi << 6), best_i);
            m15_vc_sc[vi] = v_f32_mov_vb(neg_two, 0, m15_vc_sc[vi], hit, 0);
        }
    }

    // Single dual-sentinel VRF -> SRF handoff (lanes 62 and 63 hold magic sentinels; n_pick <= 62!)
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
    for (int k = 0; k < n_pick; ++k) m15_vc_pick[k] = s_i32_ld_g_inc(&rp);

    // Insertion sort picked block indices ascending (chronological order for compact Re-RoPE!)
    for (int i = 1; i < n_pick; ++i) {
        const int key = m15_vc_pick[i];
        int j = i - 1;
        while (j >= 0 && m15_vc_pick[j] > key) {
            m15_vc_pick[j + 1] = m15_vc_pick[j];
            --j;
        }
        m15_vc_pick[j + 1] = key;
    }

    int w = 0;
    for (int i = 0; i < sink; ++i) {
        int5 oc = {w++, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), i);
    }
    for (int k = 0; k < n_pick; ++k) {
        const int base = m15_vc_pick[k] * blk_sz;
        for (int o = 0; o < blk_sz; ++o) {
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
