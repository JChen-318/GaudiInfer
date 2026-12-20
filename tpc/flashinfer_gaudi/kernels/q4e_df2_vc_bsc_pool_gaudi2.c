// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp / Qwen4Moe DFlash2 VeriCompact: pool 4-token QSA block scores -> b=32 block scores (1 of 3 guide layers).
// Tensors (dim 0 fastest):
//   bsc_in   f32 [NB, 1]         (NB % 512 == 0, 4-token block scores from QSA indexer)
//   sc32_out f32 [max_b32, 3]    (32-token pooled block scores across 3 guide layers)
// Index space: [NB / 512] (each item emits 64 coalesced 32-token block scores).
// Params: layer_slot (0..2), pool_mode (0=max, 1=mean).
#include "norm_math_gaudi2.h"

void main(tensor bsc_in, tensor sc32_out, int layer_slot, int pool_mode)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int max_b32 = get_dim_size(sc32_out, 0);
    const int64 lanes = (int64)read_lane_id_4b_b();

    for (int v = start[0]; v < end[0]; ++v) {
        const int b32_0 = v << 6;
        if (b32_0 >= max_b32) continue;
        float64 out_v = (float64)(-1.0e30f);
        for (int j = 0; j < 64; ++j) {
            const int b4_0 = (b32_0 + j) << 3;
            int5 ic = {b4_0, 0, 0, 0, 0};
            __global__ float* p = (__global__ float*)gen_addr(ic, bsc_in);
            float val;
            if (pool_mode == 0) {
                val = s_f32_ld_g_inc(&p);
                #pragma loop_unroll(7)
                for (int r = 1; r < 8; ++r) {
                    const float x = s_f32_ld_g_inc(&p);
                    if (x > val) val = x;
                }
            } else {
                float sum = 0.0f;
                int cnt = 0;
                #pragma loop_unroll(8)
                for (int r = 0; r < 8; ++r) {
                    const float x = s_f32_ld_g_inc(&p);
                    if (x > -1.0e20f) { sum += x; ++cnt; }
                }
                val = (cnt > 0) ? (sum / (float)cnt) : -1.0e30f;
            }
            out_v = v_f32_sel_eq_i32_b(lanes, (int64)j, (float64)val, out_v);
        }
        int5 oc = {b32_0, layer_slot, 0, 0, 0};
        v_f32_st_tnsr(oc, sc32_out, out_v);
    }
}
