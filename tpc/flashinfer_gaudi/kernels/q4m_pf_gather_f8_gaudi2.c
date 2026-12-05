// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Prefill Native-FP8 Gather-Scatter (H=2048, J=8, E=256, 0 VRF spills!).
// Copies pre-quantized x_f8 [2048, T] -> expert-contiguous xq [2048, R_flat] (2x less HBM than BF16!)
// and packs per-row scales into row_sc [64, R_flat] (lane 0 = x_sc[t] * smax_w13[e], lane 1 = smax_w2[e]).
// Tensors (dim 0 fastest):
//   x_f8     f8   [2048, T]
//   x_sc     f32  [64, T]
//   idx      i32  [8, T]
//   off      i32  [256, 24]
//   exp_base i32  [257]
//   smax_w13 f32  [256]
//   smax_w2  f32  [256]
//   valid_t  i32  [1]
//   xq       f8   [2048, R_flat]
//   row_sc   f32  [64, R_flat]
//   slot_row i32  [64, T]
// Index space: [24]. Params: none.

__local__ int   q4mg_cur[256];
__local__ float q4mg_s13[256];
__local__ float q4mg_s2[256];

void main(tensor x_f8, tensor x_sc, tensor idx, tensor off, tensor exp_base,
          tensor smax_w13, tensor smax_w2, tensor valid_t,
          tensor xq, tensor row_sc, tensor slot_row)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int T      = get_dim_size(idx, 1);
    const int E      = get_dim_size(off, 0);
    int5 vc = {0, 0, 0, 0, 0};
    int vt = s_i32_ld_g((__global__ int*)gen_addr(vc, valid_t));
    if (vt > T) vt = T;
    const int per = (T + 23) / 24;
    const int64 ilanes = (int64)read_lane_id_4b_b();

    #pragma loop_unroll(1)
    for (int e = 0; e < E; e += 4) {
        int5 e0 = {e, 0, 0, 0, 0}, e1 = {e + 1, 0, 0, 0, 0}, e2 = {e + 2, 0, 0, 0, 0}, e3 = {e + 3, 0, 0, 0, 0};
        q4mg_s13[e + 0] = s_f32_ld_g((__global__ float*)gen_addr(e0, smax_w13));
        q4mg_s13[e + 1] = s_f32_ld_g((__global__ float*)gen_addr(e1, smax_w13));
        q4mg_s13[e + 2] = s_f32_ld_g((__global__ float*)gen_addr(e2, smax_w13));
        q4mg_s13[e + 3] = s_f32_ld_g((__global__ float*)gen_addr(e3, smax_w13));
        q4mg_s2[e + 0]  = s_f32_ld_g((__global__ float*)gen_addr(e0, smax_w2));
        q4mg_s2[e + 1]  = s_f32_ld_g((__global__ float*)gen_addr(e1, smax_w2));
        q4mg_s2[e + 2]  = s_f32_ld_g((__global__ float*)gen_addr(e2, smax_w2));
        q4mg_s2[e + 3]  = s_f32_ld_g((__global__ float*)gen_addr(e3, smax_w2));
    }

    for (int tid = start[0]; tid < end[0]; ++tid) {
        #pragma loop_unroll(1)
        for (int e = 0; e < E; e += 4) {
            int5 e0 = {e, 0, 0, 0, 0}, e1 = {e + 1, 0, 0, 0, 0}, e2 = {e + 2, 0, 0, 0, 0}, e3 = {e + 3, 0, 0, 0, 0};
            int5 o0 = {e, tid, 0, 0, 0}, o1 = {e + 1, tid, 0, 0, 0}, o2 = {e + 2, tid, 0, 0, 0}, o3 = {e + 3, tid, 0, 0, 0};
            const int b0 = s_i32_ld_g((__global__ int*)gen_addr(e0, exp_base));
            const int b1 = s_i32_ld_g((__global__ int*)gen_addr(e1, exp_base));
            const int b2 = s_i32_ld_g((__global__ int*)gen_addr(e2, exp_base));
            const int b3 = s_i32_ld_g((__global__ int*)gen_addr(e3, exp_base));
            const int f0 = s_i32_ld_g((__global__ int*)gen_addr(o0, off));
            const int f1 = s_i32_ld_g((__global__ int*)gen_addr(o1, off));
            const int f2 = s_i32_ld_g((__global__ int*)gen_addr(o2, off));
            const int f3 = s_i32_ld_g((__global__ int*)gen_addr(o3, off));
            q4mg_cur[e + 0] = b0 + f0; q4mg_cur[e + 1] = b1 + f1;
            q4mg_cur[e + 2] = b2 + f2; q4mg_cur[e + 3] = b3 + f3;
        }

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
        if (t0 >= t1) continue;

        // Software-pipelined token gather: prefetch token t+1 x_f8[0..7] + x_sc while scattering token t!
        int5 c0 = {0, t0, 0, 0, 0}, c1 = {256, t0, 0, 0, 0}, c2 = {512, t0, 0, 0, 0}, c3 = {768, t0, 0, 0, 0};
        int5 c4 = {1024, t0, 0, 0, 0}, c5 = {1280, t0, 0, 0, 0}, c6 = {1536, t0, 0, 0, 0}, c7 = {1792, t0, 0, 0, 0};
        minifloat256 x0 = v_f8_ld_tnsr_b(c0, x_f8, SW_L0CS), x1 = v_f8_ld_tnsr_b(c1, x_f8, SW_L0CS);
        minifloat256 x2 = v_f8_ld_tnsr_b(c2, x_f8, SW_L0CS), x3 = v_f8_ld_tnsr_b(c3, x_f8, SW_L0CS);
        minifloat256 x4 = v_f8_ld_tnsr_b(c4, x_f8, SW_L0CS), x5 = v_f8_ld_tnsr_b(c5, x_f8, SW_L0CS);
        minifloat256 x6 = v_f8_ld_tnsr_b(c6, x_f8, SW_L0CS), x7 = v_f8_ld_tnsr_b(c7, x_f8, SW_L0CS);
        float64 xsv = v_f32_ld_tnsr_b(c0, x_sc, SW_L0CS);

        #pragma loop_unroll(1)
        for (int t = t0; t < t1; ++t) {
            int5 ic0 = {0, t, 0, 0, 0}, ic1 = {1, t, 0, 0, 0}, ic2 = {2, t, 0, 0, 0}, ic3 = {3, t, 0, 0, 0};
            int5 ic4 = {4, t, 0, 0, 0}, ic5 = {5, t, 0, 0, 0}, ic6 = {6, t, 0, 0, 0}, ic7 = {7, t, 0, 0, 0};
            const int e0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, idx));
            const int e1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, idx));
            const int e2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, idx));
            const int e3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, idx));
            const int e4 = s_i32_ld_g((__global__ int*)gen_addr(ic4, idx));
            const int e5 = s_i32_ld_g((__global__ int*)gen_addr(ic5, idx));
            const int e6 = s_i32_ld_g((__global__ int*)gen_addr(ic6, idx));
            const int e7 = s_i32_ld_g((__global__ int*)gen_addr(ic7, idx));

            int rs[8], es[8];
            int64 rv = (int64)-1;
            #define Q4MG_ALLOC(J, EV) do { \
                int r_ = -1; \
                if ((EV) >= 0 && (EV) < E) r_ = q4mg_cur[(EV)]++; \
                rs[(J)] = r_; es[(J)] = (EV); \
                rv = v_i32_sel_eq_i32_b(ilanes, (J), r_, rv); \
            } while (0)
            Q4MG_ALLOC(0, e0); Q4MG_ALLOC(1, e1); Q4MG_ALLOC(2, e2); Q4MG_ALLOC(3, e3);
            Q4MG_ALLOC(4, e4); Q4MG_ALLOC(5, e5); Q4MG_ALLOC(6, e6); Q4MG_ALLOC(7, e7);
            #undef Q4MG_ALLOC
            v_i32_st_tnsr(ic0, slot_row, rv);

            const minifloat256 tx0 = x0, tx1 = x1, tx2 = x2, tx3 = x3;
            const minifloat256 tx4 = x4, tx5 = x5, tx6 = x6, tx7 = x7;
            const float64 txsv = xsv;
            if (t + 1 < t1) {
                const int nt = t + 1;
                int5 n0 = {0, nt, 0, 0, 0},    n1 = {256, nt, 0, 0, 0},  n2 = {512, nt, 0, 0, 0},  n3 = {768, nt, 0, 0, 0};
                int5 n4 = {1024, nt, 0, 0, 0}, n5 = {1280, nt, 0, 0, 0}, n6 = {1536, nt, 0, 0, 0}, n7 = {1792, nt, 0, 0, 0};
                x0 = v_f8_ld_tnsr_b(n0, x_f8, SW_L0CS); x1 = v_f8_ld_tnsr_b(n1, x_f8, SW_L0CS);
                x2 = v_f8_ld_tnsr_b(n2, x_f8, SW_L0CS); x3 = v_f8_ld_tnsr_b(n3, x_f8, SW_L0CS);
                x4 = v_f8_ld_tnsr_b(n4, x_f8, SW_L0CS); x5 = v_f8_ld_tnsr_b(n5, x_f8, SW_L0CS);
                x6 = v_f8_ld_tnsr_b(n6, x_f8, SW_L0CS); x7 = v_f8_ld_tnsr_b(n7, x_f8, SW_L0CS);
                xsv = v_f32_ld_tnsr_b(n0, x_sc, SW_L0CS);
            }

            #pragma loop_unroll(1)
            for (int j = 0; j < 8; ++j) {
                const int r = rs[j];
                if (r < 0) continue;
                const int e = es[j];
                const float64 sc_v = v_f32_sel_eq_i32_b(ilanes, 1, (float64)q4mg_s2[e], txsv * (float64)q4mg_s13[e]);
                int5 d0 = {0,    r, 0, 0, 0}, d1 = {256,  r, 0, 0, 0}, d2 = {512,  r, 0, 0, 0}, d3 = {768,  r, 0, 0, 0};
                int5 d4 = {1024, r, 0, 0, 0}, d5 = {1280, r, 0, 0, 0}, d6 = {1536, r, 0, 0, 0}, d7 = {1792, r, 0, 0, 0};
                v_f32_st_tnsr(d0, row_sc, sc_v);
                v_f8_st_tnsr(d0, xq, tx0); v_f8_st_tnsr(d1, xq, tx1);
                v_f8_st_tnsr(d2, xq, tx2); v_f8_st_tnsr(d3, xq, tx3);
                v_f8_st_tnsr(d4, xq, tx4); v_f8_st_tnsr(d5, xq, tx5);
                v_f8_st_tnsr(d6, xq, tx6); v_f8_st_tnsr(d7, xq, tx7);
            }
        }
    }
}
