// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 Fused FP8-Rescale + Stage-1 Dynamic Grouped Conv + Residual Add (ZERO extra launch!).
// Tensors (dim 0 fastest):
//   x_raw  bf16 [2560, B]
//   x_sc   f32  [64, B]
//   w_sint f32  [2560]
//   coeff  bf16 [640, B]
//   base   bf16 [2560, 2, 2]
//   res    bf16 [2560, B]
//   out    bf16 [2560, B]
// Index space: [20]. Params: none.

static inline float64 df2gf_bcast8(tensor coeff, int g0, int b, uint64 gid) {
    float64 v = 0.0f;
    #pragma loop_unroll(8)
    for (int i = 0; i < 8; ++i) {
        int5 cc = {g0 + i, b, 0, 0, 0};
        const float d = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(cc, coeff));
        v = v_f32_sel_eq_u32_b(gid, (unsigned)i, d, v);
    }
    return v;
}

void main(tensor x_raw, tensor x_sc, tensor w_sint, tensor coeff, tensor base, tensor res, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(x_raw, 0);
    const int NG     = H >> 4;  // 160 or 128
    const int B      = get_dim_size(x_raw, 1);
    const uint64 gid = read_lane_id_4b_b() >> 3;

    float xsc_s[16];
    for (int b = 0; b < B; ++b) {
        int5 sc = {0, b, 0, 0, 0};
        xsc_s[b] = s_f32_ld_g((__global__ float*)gen_addr(sc, x_sc));
    }

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        const int g0  = cg << 3;
        int5 bc0 = {col, 0, 1, 0, 0}, bc1 = {col, 1, 1, 0, 0};
        int5 wsc0 = {col, 0, 0, 0, 0}, wsc1 = {col + 64, 0, 0, 0, 0};
        const float64_pair_t bk0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc0, base));
        const float64_pair_t bk1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc1, base));
        const float64 ws0 = v_f32_ld_tnsr_b(wsc0, w_sint);
        const float64 ws1 = v_f32_ld_tnsr_b(wsc1, w_sint);

        float64_pair_t prev;
        prev.v1 = 0.0f;
        prev.v2 = 0.0f;
        for (int b = 0; b < B; ++b) {
            int5 xc = {col, b, 0, 0, 0};
            const float64 xs = (float64)xsc_s[b];
            const float64_pair_t raw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_raw, SW_L0CS));
            const float64_pair_t sc_f = {raw.v1 * (ws0 * xs), raw.v2 * (ws1 * xs)};
            const float64_pair_t cur  = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(sc_f));
            const float64 d0 = df2gf_bcast8(coeff, (NG << 1) + g0, b, gid);

            float64_pair_t y = {(bk0.v1 + d0) * cur.v1, (bk0.v2 + d0) * cur.v2};
            if (b > 0) {
                const float64 d1 = df2gf_bcast8(coeff, 3 * NG + g0, b, gid);
                y.v1 = v_f32_mac_b(bk1.v1 + d1, prev.v1, y.v1);
                y.v2 = v_f32_mac_b(bk1.v2 + d1, prev.v2, y.v2);
            }
            const float64_pair_t yb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y));
            const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, res, SW_L0CS));
            const float64_pair_t of = {rf.v1 + yb.v1, rf.v2 + yb.v2};
            v_bf16_st_tnsr(xc, out, v_convert_f32_to_bf16_all_b(of));
            prev = cur;
        }
    }
}
