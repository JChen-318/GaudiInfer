// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 dynamic 2-tap grouped conv (group_size=16, num_groups=160, H=2560, LUT-free, Direct safe):
//   mode == 0 (prepare):
//     out[b] = (base[0,0] + coeff[b,0,0]) * x[b] + (b >= 1 ? (base[0,1] + coeff[b,0,1]) * x[b-1] : 0)
//   mode == 1 (finish + fused residual add):
//     out[b] = res[b] + (base[1,0] + coeff[b,1,0]) * x[b] + (b >= 1 ? (base[1,1] + coeff[b,1,1]) * x[b-1] : 0)
// Tensors (dim 0 fastest):
//   x     bf16 [2560, B]
//   coeff bf16 [640, B]     (layout per row b: [stage0_tap0(160) | stage0_tap1(160) | stage1_tap0(160) | stage1_tap1(160)])
//   base  bf16 [2560, 2, 2] (base[col, tap, stage])
//   res   bf16 [2560, B]    (only read when mode == 1; may alias x when mode == 0)
//   out   bf16 [2560, B]
// Index space: [20] (20 x 128 = 2560, each 128-ch chunk = 8 groups of 16 -> exact 1:1 map to 8 VRF groups of 8!).
// Params: mode (i32: 0=prepare, 1=finish+res).

static inline float64 broadcast_8_groups(tensor coeff, int g0, int b, uint64 gid) {
    float64 v = 0.0f;
    #pragma loop_unroll(8)
    for (int i = 0; i < 8; ++i) {
        int5 cc = {g0 + i, b, 0, 0, 0};
        const float d = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(cc, coeff));
        v = v_f32_sel_eq_u32_b(gid, (unsigned)i, d, v);
    }
    return v;
}

void main(tensor x, tensor coeff, tensor base, tensor res, tensor out, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int B = get_dim_size(x, 1);
    const int NG = get_dim_size(x, 0) >> 4;  // 160 (H=2560) or 128 (H=2048)
    const int stage = mode ? 1 : 0;
    const int coff0 = stage * (NG << 1);
    const int coff1 = coff0 + NG;
    const uint64 gid = read_lane_id_4b_b() >> 3;  // 0..7 matching 8 groups of 16 channels in ev/od pairs!

    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        const int g0 = cg << 3;
        int5 bc0 = {col, 0, stage, 0, 0};
        int5 bc1 = {col, 1, stage, 0, 0};
        const float64_pair_t bk0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc0, base));
        const float64_pair_t bk1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc1, base));

        float64_pair_t prev;
        prev.v1 = 0.0f;
        prev.v2 = 0.0f;

        for (int b = 0; b < B; ++b) {
            int5 xc = {col, b, 0, 0, 0};
            const float64_pair_t cur = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x));
            const float64 d0 = broadcast_8_groups(coeff, coff0 + g0, b, gid);

            float64_pair_t y;
            y.v1 = (bk0.v1 + d0) * cur.v1;
            y.v2 = (bk0.v2 + d0) * cur.v2;
            if (b > 0) {
                const float64 d1 = broadcast_8_groups(coeff, coff1 + g0, b, gid);
                y.v1 = v_f32_mac_b(bk1.v1 + d1, prev.v1, y.v1);
                y.v2 = v_f32_mac_b(bk1.v2 + d1, prev.v2, y.v2);
            }
            if (mode) {
                // Round conv output to BF16 before residual add to match PyTorch residual + conv_out
                const float64_pair_t yb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y));
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, res));
                y.v1 = rf.v1 + yb.v1;
                y.v2 = rf.v2 + yb.v2;
            }
            v_bf16_st_tnsr(xc, out, v_convert_f32_to_bf16_all_b(y));
            prev = cur;
        }
    }
}
