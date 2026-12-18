// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL 24-TPC Exact Argmax over F32 Logits [V=262144, T] (with optional FP8 w_sc multiply!).
// Stage 0 (mode=0, grid=[24]): each TPC finds (val, idx) over its slice of V -> writes part_val[24, T], part_idx[24, T].
// Stage 1 (mode=1, grid=[1]):  reduces 24 partials per token -> writes argmax[T].
// Tensors (dim 0 fastest):
//   logits   f32 [V, T]
//   w_sc     f32 [V]        (linear F32 scales; used only when use_wsc != 0)
//   part_val f32 [24, T]
//   part_idx i32 [24, T]
//   out_idx  i32 [T]
// Scalar params: mode (int: 0=part, 1=reduce), use_wsc (int: 0=BF16 lm_head, 1=FP8 lm_head).
// Index space: [24] for mode=0, [1] for mode=1.
#include "m5_math_gaudi2.h"

void main(tensor logits, tensor w_sc, tensor part_val, tensor part_idx, tensor out_idx, int mode, int use_wsc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits, 0);
    const int T = get_dim_size(logits, 1);

    if (mode == 0) {
        const int64 lanes = (int64)read_lane_id_4b_b();
        const int nv = V >> 6;  // 262144 / 64 = 4096 vectors
        const int per = (nv + 23) / 24;
        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int v0 = tid * per;
            int v1 = v0 + per;
            if (v1 > nv) v1 = nv;
            for (int t = 0; t < T; ++t) {
                float64 bval = (float64)(-1.0e38f);
                int64   bidx = 0;
                for (int vi = v0; vi < v1; ++vi) {
                    const int j = vi << 6;
                    int5 lc = {j, t, 0, 0, 0};
                    float64 x = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
                    if (use_wsc) {
                        int5 wc = {j, 0, 0, 0, 0};
                        x = x * v_f32_ld_tnsr_b(wc, w_sc, SW_L0CS);
                    }
                    const int64 cur_idx = lanes + j;
                    bidx = v_i32_sel_grt_f32_b(x, bval, cur_idx, bidx);
                    bval = v_f32_max_b(x, bval);
                }
                // Horizontal max + lowest matching index across 64 lanes
                const float64 rmax = m5_r_max64(bval);
                const int64 cand = v_i32_sel_eq_f32_b(bval, rmax, bidx, 0x7fffffff);
                // Extract scalar best value and min index across 64 lanes via VLM? Use broadcast lane 0 of min!
                // Reduce int64 min across 64 lanes (LUT-free)
                int64 mn = cand;
                mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
                mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
                mn = v_i32_min_b(mn, v_i32_mov_group_b(mn, 0xffffffff, 63, 0));
                const int64 a = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x80, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x81, 0, mn));
                const int64 b = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x82, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x83, 0, mn));
                const int64 c = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x84, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x85, 0, mn));
                const int64 d = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x86, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x87, 0, mn));
                const int64 rmin = v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));

                int5 pc = {tid, t, 0, 0, 0};
                v_f32_st_tnsr_partial(pc, part_val, rmax, 0, 0);
                v_i32_st_tnsr_partial(pc, part_idx, rmin, 0, 0);
            }
        }
    } else if (start[0] == 0) {
        for (int t = 0; t < T; ++t) {
            float bv = -1.0e38f;
            int bi = 0;
            for (int k = 0; k < 24; ++k) {
                int5 pc = {k, t, 0, 0, 0};
                const float v = s_f32_ld_g((__global__ float*)gen_addr(pc, part_val));
                const int idx = s_i32_ld_g((__global__ int*)gen_addr(pc, part_idx));
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            int5 oc = {t, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, out_idx), bi);
        }
        cache_flush();
    }
}
