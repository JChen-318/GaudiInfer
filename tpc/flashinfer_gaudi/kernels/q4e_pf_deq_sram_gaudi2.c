// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill rolling-SRAM NVFP4 -> BF16 batch expert weight dequantizer (LUT-free, 0 spills, 2-way paired SWP!).
// Interleaves pairs (WA, WB) across every shift/mask/cvt/mul/store to eliminate VPU 4-cycle RAW stalls!
// Tensors (dim 0 fastest):
//   w      u8   [cols, K/2, E]
//   bs     f8   [cols, K/16, E]
//   e_list i32  [B_e]          (active expert IDs; < 0 skips)
//   out    bf16 [cols, K, B_e] (in on-chip 48 MiB SRAM!)
// Index space: [(cols / 256) * k_splits * B_e]. Params: k_splits (i32).

#define DEQ_EMIT_PAIR(WA, WB, KA, KB_OUT, RA_NEXT, RB_NEXT, DO_W) do { \
        const char256 wsa_ = *((char256*)&(WA)); \
        const char256 wsb_ = *((char256*)&(WB)); \
        const char256 w4a_ = wsa_ << 4; \
        const char256 w4b_ = wsb_ << 4; \
        const char256 aha_ = v_i8_ash_b(wsa_, (char)-2, 0); \
        const char256 ahb_ = v_i8_ash_b(wsb_, (char)-2, 0); \
        const char256 ala_ = v_i8_ash_b(w4a_, (char)-2, 0); \
        const char256 alb_ = v_i8_ash_b(w4b_, (char)-2, 0); \
        if (DO_W) { \
            wc[1] = (RA_NEXT); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            wc[1] = (RB_NEXT); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        } \
        const uchar256 loa_ = *((uchar256*)&ala_) & (uchar256)0x9c; \
        const uchar256 lob_ = *((uchar256*)&alb_) & (uchar256)0x9c; \
        const uchar256 hia_ = *((uchar256*)&aha_) & (uchar256)0x9c; \
        const uchar256 hib_ = *((uchar256*)&ahb_) & (uchar256)0x9c; \
        const bfloat128_pair_t pla_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&loa_)); \
        const bfloat128_pair_t plb_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lob_)); \
        const bfloat128_pair_t pha_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hia_)); \
        const bfloat128_pair_t phb_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hib_)); \
        const bfloat128 y0a_ = pla_.v1 * s0, y1a_ = pla_.v2 * s1; \
        const bfloat128 y0b_ = plb_.v1 * s0, y1b_ = plb_.v2 * s1; \
        const bfloat128 y2a_ = pha_.v1 * s0, y3a_ = pha_.v2 * s1; \
        const bfloat128 y2b_ = phb_.v1 * s0, y3b_ = phb_.v2 * s1; \
        o0[1] = (KA);         o1[1] = (KA);         v_bf16_st_tnsr(o0, out, y0a_); v_bf16_st_tnsr(o1, out, y1a_); \
        o0[1] = (KA) + 1;     o1[1] = (KA) + 1;     v_bf16_st_tnsr(o0, out, y2a_); v_bf16_st_tnsr(o1, out, y3a_); \
        o0[1] = (KB_OUT);     o1[1] = (KB_OUT);     v_bf16_st_tnsr(o0, out, y0b_); v_bf16_st_tnsr(o1, out, y1b_); \
        o0[1] = (KB_OUT) + 1; o1[1] = (KB_OUT) + 1; v_bf16_st_tnsr(o0, out, y2b_); v_bf16_st_tnsr(o1, out, y3b_); \
    } while (0)

void main(tensor w, tensor bs, tensor e_list, tensor out, int k_splits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;
    const int KB = get_dim_size(bs, 1);
    const int B_e = get_dim_size(e_list, 0);
    const int KS = (k_splits > 0) ? k_splits : 1;
    const int kb_per = (KB + KS - 1) / KS;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int tmp = wi / KS;
        const int ks  = wi - tmp * KS;
        const int bi  = tmp / NG;
        const int g   = tmp - bi * NG;
        if (bi >= B_e) continue;

        int5 ec = {bi, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ec, e_list));
        if (e < 0) continue;

        const int kb0 = ks * kb_per;
        int kb1 = kb0 + kb_per;
        if (kb1 > KB) kb1 = KB;
        if (kb0 >= kb1) continue;

        const int n0 = g << 8;
        int5 bc = {n0, kb0, e, 0, 0};
        int5 wc = {n0, kb0 << 3, e, 0, 0};
        int5 o0 = {n0, 0, bi, 0, 0};
        int5 o1 = {n0 + 128, 0, bi, 0, 0};

        minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
        const int r0 = kb0 << 3;
        wc[1] = r0 + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = r0 + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

        #pragma loop_unroll(1)
        for (int kb = kb0; kb < kb1 - 1; ++kb) {
            const bfloat128_pair_t sp = v_convert_f8_to_bf16_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            const bfloat128 s0 = sp.v1, s1 = sp.v2;
            const int r = kb << 3, k = kb << 4;
            DEQ_EMIT_PAIR(w0, w1, k + 0,  k + 2,  r + 4, r + 5,  1);
            DEQ_EMIT_PAIR(w2, w3, k + 4,  k + 6,  r + 6, r + 7,  1);
            DEQ_EMIT_PAIR(w0, w1, k + 8,  k + 10, r + 8, r + 9,  1);
            DEQ_EMIT_PAIR(w2, w3, k + 12, k + 14, r + 10, r + 11, 1);
        }
        {
            const int kb = kb1 - 1;
            const bfloat128_pair_t sp = v_convert_f8_to_bf16_all_b(bs_cur);
            const bfloat128 s0 = sp.v1, s1 = sp.v2;
            const int r = kb << 3, k = kb << 4;
            DEQ_EMIT_PAIR(w0, w1, k + 0,  k + 2,  r + 4, r + 5, 1);
            DEQ_EMIT_PAIR(w2, w3, k + 4,  k + 6,  r + 6, r + 7, 1);
            DEQ_EMIT_PAIR(w0, w1, k + 8,  k + 10, 0,     0,     0);
            DEQ_EMIT_PAIR(w2, w3, k + 12, k + 14, 0,     0,     0);
        }
    }
}
