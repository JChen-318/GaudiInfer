// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL 24-TPC FP8 GEMM Rescale (BF16 -> BF16).
// Zero inner-loop integer division, cached per-token x_sc, and L0C-cached w_sc (100% bit-exact!).
// Tensors (dim 0 fastest):
//   raw   bf16 [N, T]
//   x_sc  f32  [1, T]
//   w_sc  f32  [N]        (pre-interleaved via DirectRuntime::interleave_f32_scales)
//   out   bf16 [N, T]     (may alias raw in-place!)
// Index space: [T * (N / 128)]. Params: none.

void main(tensor raw, tensor x_sc, tensor w_sc, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int N = get_dim_size(raw, 0);
    const int NV = N >> 7;

    int t = start[0] / NV;
    int v = start[0] - t * NV;
    int5 xc = {0, t, 0, 0, 0};
    float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int d = v << 7;
        int5 rc = {d, t, 0, 0, 0};
        const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, raw, SW_L0CS));

        int5 w0 = {d,      0, 0, 0, 0};
        int5 w1 = {d + 64, 0, 0, 0, 0};
        const float64 ws0 = v_f32_ld_tnsr_b(w0, w_sc, 0);
        const float64 ws1 = v_f32_ld_tnsr_b(w1, w_sc, 0);

        float64_pair_t op;
        op.v1 = (rf.v1 * xs) * ws0;
        op.v2 = (rf.v2 * xs) * ws1;
        v_bf16_st_tnsr(rc, out, v_convert_f32_to_bf16_all_b(op));

        if (++v == NV) {
            v = 0;
            ++t;
            if (wi + 1 < end[0]) {
                xc[1] = t;
                xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
            }
        }
    }
}
