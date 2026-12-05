// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill ultra-fast FP8 gather-scatter from pre-quantized x_f8 + x_sc (from q4e_hc_mix_q8)!
// Eliminates ALL BF16 reads, row-max reductions, Newton reciprocals, and FP8 packing from Plan A2 (-10 ms across 48L!).
// Tensors (dim 0 fastest):
//   x_f8     f8   [H=2560, T]
//   x_sc     f32  [64, T]
//   idx      i32  [J=10, T]
//   off      i32  [E=512, 24]
//   exp_base i32  [E+1=513]
//   valid_t  i32  [1]
//   xq       f8   [H=2560, R_flat]
//   xq_scale f32  [1, R_flat]
//   slot_row i32  [64, T]
// Index space: [24]. Params: none.

__local__ int pfc_cur_slm[512];

void main(tensor x_f8, tensor x_sc, tensor idx, tensor off, tensor exp_base, tensor valid_t,
          tensor xq, tensor xq_scale, tensor slot_row)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H  = get_dim_size(x_f8, 0);
    const int NP = H >> 8;   // 10 (each = 256 F8 elems)
    const int JJ = get_dim_size(idx, 0);
    const int T  = get_dim_size(idx, 1);
    const int E  = get_dim_size(off, 0);
    int5 vc = {0, 0, 0, 0, 0};
    int vt = s_i32_ld_g((__global__ int*)gen_addr(vc, valid_t));
    if (vt > T) vt = T;
    const int per = (T + 23) / 24;

    minifloat256 xf8[10];

    for (int tid = start[0]; tid < end[0]; ++tid) {
        #pragma loop_unroll(1)
        for (int e = 0; e < E; e += 4) {
            int5 e0={e,0,0,0,0}, e1={e+1,0,0,0,0}, e2={e+2,0,0,0,0}, e3={e+3,0,0,0,0};
            int5 o0={e,tid,0,0,0}, o1={e+1,tid,0,0,0}, o2={e+2,tid,0,0,0}, o3={e+3,tid,0,0,0};
            const int b0 = s_i32_ld_g((__global__ int*)gen_addr(e0, exp_base));
            const int b1 = s_i32_ld_g((__global__ int*)gen_addr(e1, exp_base));
            const int b2 = s_i32_ld_g((__global__ int*)gen_addr(e2, exp_base));
            const int b3 = s_i32_ld_g((__global__ int*)gen_addr(e3, exp_base));
            const int f0 = s_i32_ld_g((__global__ int*)gen_addr(o0, off));
            const int f1 = s_i32_ld_g((__global__ int*)gen_addr(o1, off));
            const int f2 = s_i32_ld_g((__global__ int*)gen_addr(o2, off));
            const int f3 = s_i32_ld_g((__global__ int*)gen_addr(o3, off));
            pfc_cur_slm[e+0] = b0 + f0; pfc_cur_slm[e+1] = b1 + f1;
            pfc_cur_slm[e+2] = b2 + f2; pfc_cur_slm[e+3] = b3 + f3;
        }

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
        if (NP == 10 && JJ == 10) {
            // Fast register-resident H=2560, J=10 path: explicit x0..x9 in VRF (0 spills, 0 VLM reloads!),
            // batched idx[0..9] loads overlapped with x_f8[0..9] vector loads, fully unrolled 10x256B stores!
            #pragma loop_unroll(1)
            for (int t = t0; t < t1; ++t) {
                int5 ic0={0,t,0,0,0}, ic1={1,t,0,0,0}, ic2={2,t,0,0,0}, ic3={3,t,0,0,0}, ic4={4,t,0,0,0};
                int5 ic5={5,t,0,0,0}, ic6={6,t,0,0,0}, ic7={7,t,0,0,0}, ic8={8,t,0,0,0}, ic9={9,t,0,0,0};
                const int e0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, idx));
                const int e1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, idx));
                const int e2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, idx));
                const int e3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, idx));
                const int e4 = s_i32_ld_g((__global__ int*)gen_addr(ic4, idx));
                const int e5 = s_i32_ld_g((__global__ int*)gen_addr(ic5, idx));
                const int e6 = s_i32_ld_g((__global__ int*)gen_addr(ic6, idx));
                const int e7 = s_i32_ld_g((__global__ int*)gen_addr(ic7, idx));
                const int e8 = s_i32_ld_g((__global__ int*)gen_addr(ic8, idx));
                const int e9 = s_i32_ld_g((__global__ int*)gen_addr(ic9, idx));

                int5 scc = {0, t, 0, 0, 0};
                const float64 sc_v = v_f32_ld_tnsr_b(scc, x_sc, SW_L0CS);
                int5 c0={0,t,0,0,0}, c1={256,t,0,0,0}, c2={512,t,0,0,0}, c3={768,t,0,0,0}, c4={1024,t,0,0,0};
                int5 c5={1280,t,0,0,0}, c6={1536,t,0,0,0}, c7={1792,t,0,0,0}, c8={2048,t,0,0,0}, c9={2304,t,0,0,0};
                const minifloat256 x0 = v_f8_ld_tnsr_b(c0, x_f8, SW_L0CS);
                const minifloat256 x1 = v_f8_ld_tnsr_b(c1, x_f8, SW_L0CS);
                const minifloat256 x2 = v_f8_ld_tnsr_b(c2, x_f8, SW_L0CS);
                const minifloat256 x3 = v_f8_ld_tnsr_b(c3, x_f8, SW_L0CS);
                const minifloat256 x4 = v_f8_ld_tnsr_b(c4, x_f8, SW_L0CS);
                const minifloat256 x5 = v_f8_ld_tnsr_b(c5, x_f8, SW_L0CS);
                const minifloat256 x6 = v_f8_ld_tnsr_b(c6, x_f8, SW_L0CS);
                const minifloat256 x7 = v_f8_ld_tnsr_b(c7, x_f8, SW_L0CS);
                const minifloat256 x8 = v_f8_ld_tnsr_b(c8, x_f8, SW_L0CS);
                const minifloat256 x9 = v_f8_ld_tnsr_b(c9, x_f8, SW_L0CS);

                int rs[10];
                #define ALLOC_R(J, E_VAL, IC) do { \
                    int r_ = -1; \
                    if ((E_VAL) >= 0 && (E_VAL) < E) r_ = pfc_cur_slm[(E_VAL)]++; \
                    s_i32_st_g((__global__ int*)gen_addr((IC), slot_row), r_); \
                    rs[(J)] = r_; \
                } while (0)
                ALLOC_R(0, e0, ic0); ALLOC_R(1, e1, ic1); ALLOC_R(2, e2, ic2); ALLOC_R(3, e3, ic3); ALLOC_R(4, e4, ic4);
                ALLOC_R(5, e5, ic5); ALLOC_R(6, e6, ic6); ALLOC_R(7, e7, ic7); ALLOC_R(8, e8, ic8); ALLOC_R(9, e9, ic9);
                #undef ALLOC_R

                #pragma loop_unroll(1)
                for (int j = 0; j < 10; ++j) {
                    const int r = rs[j];
                    if (r < 0) continue;
                    int5 d0={0,r,0,0,0}, d1={256,r,0,0,0}, d2={512,r,0,0,0}, d3={768,r,0,0,0}, d4={1024,r,0,0,0};
                    int5 d5={1280,r,0,0,0}, d6={1536,r,0,0,0}, d7={1792,r,0,0,0}, d8={2048,r,0,0,0}, d9={2304,r,0,0,0};
                    v_f32_st_tnsr(d0, xq_scale, sc_v);
                    v_f8_st_tnsr(d0, xq, x0); v_f8_st_tnsr(d1, xq, x1);
                    v_f8_st_tnsr(d2, xq, x2); v_f8_st_tnsr(d3, xq, x3);
                    v_f8_st_tnsr(d4, xq, x4); v_f8_st_tnsr(d5, xq, x5);
                    v_f8_st_tnsr(d6, xq, x6); v_f8_st_tnsr(d7, xq, x7);
                    v_f8_st_tnsr(d8, xq, x8); v_f8_st_tnsr(d9, xq, x9);
                }
            }
        } else {
            #pragma loop_unroll(1)
            for (int t = t0; t < t1; ++t) {
                int5 scc = {0, t, 0, 0, 0};
                const float64 sc_v = v_f32_ld_tnsr_b(scc, x_sc, SW_L0CS);
                for (int p = 0; p < NP; p += 2) {
                    int5 c0 = {p << 8, t, 0, 0, 0}, c1 = {(p + 1) << 8, t, 0, 0, 0};
                    xf8[p]     = v_f8_ld_tnsr_b(c0, x_f8, SW_L0CS);
                    xf8[p + 1] = v_f8_ld_tnsr_b(c1, x_f8, SW_L0CS);
                }
                #pragma loop_unroll(1)
                for (int j = 0; j < JJ; ++j) {
                    int5 ic = {j, t, 0, 0, 0};
                    const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
                    if (e < 0 || e >= E) {
                        s_i32_st_g((__global__ int*)gen_addr(ic, slot_row), -1);
                        continue;
                    }
                    const int r = pfc_cur_slm[e]++;
                    s_i32_st_g((__global__ int*)gen_addr(ic, slot_row), r);
                    int5 dsc = {0, r, 0, 0, 0};
                    v_f32_st_tnsr(dsc, xq_scale, sc_v);
                    for (int p = 0; p < NP; p += 2) {
                        int5 dc0 = {p << 8, r, 0, 0, 0}, dc1 = {(p + 1) << 8, r, 0, 0, 0};
                        v_f8_st_tnsr(dc0, xq, xf8[p]);
                        v_f8_st_tnsr(dc1, xq, xf8[p + 1]);
                    }
                }
            }
        }
    }
    cache_flush();
}
