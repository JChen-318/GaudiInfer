// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill 24-TPC expert-contiguous gather + fused dynamic per-token FP8 E4M3 quantization!
// Quantizes each token x bf16 [H=2560, t] ONCE into 10 x minifloat256 (natural 0..2559 order) + x_scale f32,
// then scatters HALF the HBM traffic (2560 B/row vs 5120 B/row!) to xq f8 [H=2560, R_flat] + xq_scale f32 [R_flat].
// Tensors (dim 0 fastest):
//   x        bf16 [H=2560, T]
//   idx      i32  [J=10, T]
//   off      i32  [E=512, 24]
//   exp_base i32  [E+1=513]
//   valid_t  i32  [1]
//   xq       f8   [H=2560, R_flat]
//   xq_scale f32  [1, R_flat]
//   slot_row i32  [J=10, T]
// Index space: [24]. Params: none.
#include "norm_math_gaudi2.h"

__local__ int pf_cur_slm[512];

static inline float64 max64_f32(float64 x) {
    const int all = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, all, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, all, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, x));
    const uint64 lanes = read_lane_id_4b_b() & 7;
    const uint64 c4 = ((lanes ^ 4) | 0x80) * 0x01010101;
    const uint64 c2 = ((lanes ^ 2) | 0x80) * 0x01010101;
    const uint64 c1 = ((lanes ^ 1) | 0x80) * 0x01010101;
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1), 0, x));
    return x;
}

static inline minifloat256 bf16_pair_to_f8_256(bfloat128 a, bfloat128 b) {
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

void main(tensor x, tensor idx, tensor off, tensor exp_base, tensor valid_t,
          tensor xq, tensor xq_scale, tensor slot_row)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H  = get_dim_size(x, 0);
    const int NV = H >> 7;   // 20
    const int NP = NV >> 1;  // 10 (each = 256 F8 elems)
    const int JJ = get_dim_size(idx, 0);
    const int T  = get_dim_size(idx, 1);
    const int E  = get_dim_size(off, 0);
    int5 vc = {0, 0, 0, 0, 0};
    int vt = s_i32_ld_g((__global__ int*)gen_addr(vc, valid_t));
    if (vt > T) vt = T;
    const int per = (T + 23) / 24;

    bfloat128 xbuf[20];
    minifloat256 xf8[10];

    for (int tid = start[0]; tid < end[0]; ++tid) {
        for (int e = 0; e < E; ++e) {
            int5 ec = {e, 0, 0, 0, 0};
            int5 oc = {e, tid, 0, 0, 0};
            pf_cur_slm[e] = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base)) +
                            s_i32_ld_g((__global__ int*)gen_addr(oc, off));
        }

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
            for (int v = 0; v < NV; v += 2) {
                int5 xc0 = {v << 7, t, 0, 0, 0};
                int5 xc1 = {(v + 1) << 7, t, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(xc0, x, SW_L0CS);
                const bfloat128 b = v_bf16_ld_tnsr_b(xc1, x, SW_L0CS);
                xbuf[v] = a;
                xbuf[v + 1] = b;
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(a));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(b));
            }
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
            const float64 mx64 = max64_f32(v_f32_max_b(mxf.v1, mxf.v2));
            const float64 sc_v = (mx64 + 1e-8f) * (1.0f / 240.0f);
            float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            const float64_pair_t invp = {inv_v, inv_v};
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

            for (int p = 0; p < NP; ++p) {
                xf8[p] = bf16_pair_to_f8_256(xbuf[p * 2] * inv_b, xbuf[p * 2 + 1] * inv_b);
            }

            #pragma loop_unroll(1)
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
                if (e < 0 || e >= E) {
                    s_i32_st_g((__global__ int*)gen_addr(ic, slot_row), -1);
                    continue;
                }
                const int r = pf_cur_slm[e]++;
                s_i32_st_g((__global__ int*)gen_addr(ic, slot_row), r);
                int5 sc_c = {0, r, 0, 0, 0};
                v_f32_st_tnsr(sc_c, xq_scale, sc_v);
                for (int p = 0; p < NP; p += 2) {
                    int5 dc0 = {(p * 2) << 7,     r, 0, 0, 0};
                    int5 dc1 = {(p * 2 + 2) << 7, r, 0, 0, 0};
                    v_f8_st_tnsr(dc0, xq, xf8[p]);
                    v_f8_st_tnsr(dc1, xq, xf8[p + 1]);
                }
            }
        }
    }
    cache_flush();
}
