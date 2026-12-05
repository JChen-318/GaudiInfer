// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp universal in-place/out-of-place FP8 MME BF16 epilogue rescale (LUT-free, 0 spills, 2-deep SWP!):
//   out[n, m] = bf16(f32(y[n, m]) * (x_scale[m] * w_scale[n]))
// Supports 2D [ceil(N/128), M] AND flat [ceil(N/128)*M, 1] across all 24 TPCs.
// Tensors (dim 0 fastest): y bf16 [N, M], x_scale f32 [1, M], w_scale f32 [N], out bf16 [N, M].
// Index space: [ceil(N/128), M] or [ceil(N/128)*M, 1]. Params: none.

#define RS_EMIT(YB, W0, W1, COL, ROW) do { \
        const float64_pair_t yf_ = v_convert_bf16_to_f32_all_b((YB)); \
        float64_pair_t of_; \
        of_.v1 = yf_.v1 * ((W0) * xs_); \
        of_.v2 = yf_.v2 * ((W1) * xs_); \
        int5 oc_ = {(COL), (ROW), 0, 0, 0}; \
        v_bf16_st_tnsr(oc_, out, v_convert_f32_to_bf16_all_b(of_)); \
    } while (0)

void main(tensor y, tensor x_scale, tensor w_scale, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N  = get_dim_size(y, 0);
    const int M  = get_dim_size(y, 1);
    const int NC = (N + 127) >> 7;

    // Interleaved F32 lane order of v_convert_bf16_to_f32_all_b:
    //   v1[i] = lane 2*i (even), v2[i] = lane 2*i+1 (odd).
    // IMPORTANT: w_scale must be pre-interleaved via DirectRuntime::interleave_f32_scales()
    // so w_scale[col..col+63] = even 64 scales and w_scale[col+64..col+127] = odd 64 scales -> ZERO shuffle cost!
    if (M > 1 && start[1] == 0 && end[1] == 1 && (end[0] > NC || start[0] > 0)) {
        const int i0 = start[0], i1 = end[0];
        if (i0 >= i1) return;
        int m_cur = i0 / NC;
        int col_cur = (i0 - m_cur * NC) << 7;
        int5 xc = {0, m_cur, 0, 0, 0};
        float64 xs_ = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_scale));
        int5 yc = {col_cur, m_cur, 0, 0, 0};
        int5 w0c = {col_cur, 0, 0, 0, 0}, w1c = {col_cur + 64, 0, 0, 0, 0};
        bfloat128 yb = v_bf16_ld_tnsr_b(yc, y, SW_L0CS);
        float64 w0 = v_f32_ld_tnsr_b(w0c, w_scale, SW_L0CS);
        float64 w1 = v_f32_ld_tnsr_b(w1c, w_scale, SW_L0CS);
        #pragma loop_unroll(1)
        for (int idx = i0; idx < i1 - 1; ++idx) {
            const int nm = (idx + 1) / NC;
            const int ncol = ((idx + 1) - nm * NC) << 7;
            yc[0] = ncol; yc[1] = nm;
            w0c[0] = ncol; w1c[0] = ncol + 64;
            const bfloat128 nyb = v_bf16_ld_tnsr_b(yc, y, SW_L0CS);
            const float64 nw0 = v_f32_ld_tnsr_b(w0c, w_scale, SW_L0CS);
            const float64 nw1 = v_f32_ld_tnsr_b(w1c, w_scale, SW_L0CS);
            RS_EMIT(yb, w0, w1, col_cur, m_cur);
            if (nm != m_cur) {
                xc[1] = nm;
                xs_ = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_scale));
            }
            yb = nyb; w0 = nw0; w1 = nw1;
            m_cur = nm; col_cur = ncol;
        }
        RS_EMIT(yb, w0, w1, col_cur, m_cur);
        return;
    }

    const int cs0 = start[0], cs1 = end[0];
    if (cs0 >= cs1) return;
    #pragma loop_unroll(1)
    for (int m = start[1]; m < end[1]; ++m) {
        int5 xc = {0, m, 0, 0, 0};
        const float64 xs_ = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_scale));
        int col = cs0 << 7;
        int5 yc = {col, m, 0, 0, 0};
        int5 w0c = {col, 0, 0, 0, 0}, w1c = {col + 64, 0, 0, 0, 0};
        bfloat128 yb = v_bf16_ld_tnsr_b(yc, y, SW_L0CS);
        float64 w0 = v_f32_ld_tnsr_b(w0c, w_scale, SW_L0CS);
        float64 w1 = v_f32_ld_tnsr_b(w1c, w_scale, SW_L0CS);
        #pragma loop_unroll(1)
        for (int c = cs0; c < cs1 - 1; ++c) {
            const int ncol = (c + 1) << 7;
            yc[0] = ncol; w0c[0] = ncol; w1c[0] = ncol + 64;
            const bfloat128 nyb = v_bf16_ld_tnsr_b(yc, y, SW_L0CS);
            const float64 nw0 = v_f32_ld_tnsr_b(w0c, w_scale, SW_L0CS);
            const float64 nw1 = v_f32_ld_tnsr_b(w1c, w_scale, SW_L0CS);
            RS_EMIT(yb, w0, w1, col, m);
            yb = nyb; w0 = nw0; w1 = nw1;
            col = ncol;
        }
        RS_EMIT(yb, w0, w1, col, m);
    }
}
