// SPDX-License-Identifier: Apache-2.0
// Mistral 5 exact bulk MXFP4 -> BF16 weight dequantization (LUT-free, Direct & Synapse safe).
// Undoes the converter's 256-col interleave, emitting natural column order [0..cols-1].
// Tensors (dim 0 fastest):
//   w     u8   [cols, K/2, E]   (256-col interleaved along cols; low nibble=even k, high nibble=odd k)
//   bs    u8   [cols, K/32, E]  (256-col interleaved along cols; UE8M0+6 exponent)
//   mask  i32  [E]              (when use_mask != 0, experts with mask[e] == 0 are skipped)
//   out   bf16 [cols, K, E]     (natural column order [0..cols-1])
// Scalar param (SRF 0): use_mask (i32).
// Index space: [(cols / 256) * E].

void main(tensor w, tensor bs, tensor mask, tensor out, int use_mask)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KB = get_dim_size(bs, 1);
    const int E = get_dim_size(w, 2);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int g = pp / E;
        const int e = pp - g * E;
        if (use_mask) {
            int5 mc = {e, 0, 0, 0, 0};
            if (s_i32_ld_g((__global__ int*)gen_addr(mc, mask)) == 0) continue;
        }

        const int n0 = g << 8;
        int5 bc = {n0, 0, e, 0, 0};
        int5 wc = {n0, 0, e, 0, 0};
        int5 o0 = {n0, 0, e, 0, 0};
        int5 o1 = {n0 + 128, 0, e, 0, 0};

        for (int kb = 0; kb < KB; ++kb) {
            bc[1] = kb;
            const uchar256 bs_u8 = v_u8_ld_tnsr_b(bc, bs);
            const ushort128 bu = *((ushort128*)&bs_u8);
            const ushort128 s0_bits = (bu & (unsigned short)0x00ff) << 7;
            const ushort128 s1_bits = (bu & (unsigned short)0xff00) >> 1;
            const bfloat128 s0 = *((bfloat128*)&s0_bits);
            const bfloat128 s1 = *((bfloat128*)&s1_bits);

            const int rbase = kb << 4;
            for (int h = 0; h < 16; h += 2) {
                wc[1] = rbase + h;
                const uchar256 b0 = v_u8_ld_tnsr_b(wc, w);
                wc[1] = rbase + h + 1;
                const uchar256 b1 = v_u8_ld_tnsr_b(wc, w);

                const char256 ws0 = *((char256*)&b0);
                const char256 ws1 = *((char256*)&b1);
                const char256 ah0 = v_i8_ash_b(ws0, (char)-2, 0);
                const char256 al0 = v_i8_ash_b(ws0 << 4, (char)-2, 0);
                const char256 ah1 = v_i8_ash_b(ws1, (char)-2, 0);
                const char256 al1 = v_i8_ash_b(ws1 << 4, (char)-2, 0);

                const uchar256 lo0 = *((uchar256*)&al0) & (uchar256)0x9c;
                const uchar256 hi0 = *((uchar256*)&ah0) & (uchar256)0x9c;
                const uchar256 lo1 = *((uchar256*)&al1) & (uchar256)0x9c;
                const uchar256 hi1 = *((uchar256*)&ah1) & (uchar256)0x9c;

                const bfloat128_pair_t pl0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo0));
                const bfloat128_pair_t ph0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi0));
                const bfloat128_pair_t pl1 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo1));
                const bfloat128_pair_t ph1 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi1));

                const int k0 = (rbase + h) << 1;
                o0[1] = k0;     o1[1] = k0;
                v_bf16_st_tnsr(o0, out, pl0.v1 * s0);
                v_bf16_st_tnsr(o1, out, pl0.v2 * s1);
                o0[1] = k0 + 1; o1[1] = k0 + 1;
                v_bf16_st_tnsr(o0, out, ph0.v1 * s0);
                v_bf16_st_tnsr(o1, out, ph0.v2 * s1);
                o0[1] = k0 + 2; o1[1] = k0 + 2;
                v_bf16_st_tnsr(o0, out, pl1.v1 * s0);
                v_bf16_st_tnsr(o1, out, pl1.v2 * s1);
                o0[1] = k0 + 3; o1[1] = k0 + 3;
                v_bf16_st_tnsr(o0, out, ph1.v1 * s0);
                v_bf16_st_tnsr(o1, out, ph1.v2 * s1);
            }
        }
    }
}
