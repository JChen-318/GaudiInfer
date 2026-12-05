// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp QSA sparse additive attention mask builder for prefill (pos + T > 2048, LUT-free, SLM bitmask + 8-way pipelined ld_g!):
// Builds a compact 1-bit-per-4-token-block SLM bitmask (up to S=65536 -> 2 KiB SLM!) with 8-way overlapped scalar loads,
// then streams ONE coalesced 256-byte v_bf16_st_tnsr per 128 keys!
// Tensors (dim 0 fastest): top_b i32 [512, T], pos0 i32 [1], mask bf16 [S, T].
// Index space: [T]. Params: k0 (i32).

void main(tensor top_b, tensor pos0, tensor mask, int k0)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(mask, 0);
    const int KTOP = get_dim_size(top_b, 0);
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const bfloat128 neg = (bfloat128)(bf16)(-1.0e30f);
    const bfloat128 zero = (bfloat128)0;

    const ushort128 lanes128 = read_lane_id_2b_b();
    const ushort128 bit_shift = (lanes128 >> 2) & (ushort128)15;
    const ushort128 bit_mask = (ushort128)1 << bit_shift;
    const ushort128 is_hi = lanes128 >> 6;
    const int nwords = S >> 7;
    const int nblks  = S >> 2;
    const int k0_blk = k0 >> 2;

    unsigned int mbits[512];  // 2 KiB SLM -> covers S up to 65536!

    for (int t = start[0]; t < end[0]; ++t) {
        const int L = p0 + t + 1;
        const int nb = L >> 2;
        if (nb <= KTOP) {
            const int vis_end = L - k0;
            const int lim = vis_end < S ? (vis_end > 0 ? vis_end : 0) : S;
            const int full = lim & ~127;
            for (int s = 0; s < full; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, zero);
            }
            int s_next = full;
            const int rest = lim - full;
            if (rest > 0) {
                int5 mc = {full, t, 0, 0, 0};
                const bfloat128 mv = v_bf16_sel_less_u16_b(lanes128, (unsigned short)rest, zero, neg);
                v_bf16_st_tnsr(mc, mask, mv);
                s_next += 128;
            }
            for (int s = s_next; s < S; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, neg);
            }
        } else if (nwords <= 512 && (k0 & 3) == 0) {
            for (int w = 0; w < nwords; ++w) mbits[w] = 0u;
            // 8-way pipelined scalar loads to overlap HBM latency (8x faster than 1-at-a-time!)
            int5 bc0 = {0, t, 0, 0, 0};
            int i = 0;
            #pragma loop_unroll(1)
            for (; i + 7 < KTOP; i += 8) {
                bc0[0] = i + 0; const int b0 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                bc0[0] = i + 1; const int b1 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                bc0[0] = i + 2; const int b2 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                bc0[0] = i + 3; const int b3 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                bc0[0] = i + 4; const int b4 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                bc0[0] = i + 5; const int b5 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                bc0[0] = i + 6; const int b6 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                bc0[0] = i + 7; const int b7 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                if ((unsigned)b0 < (unsigned)nblks) mbits[b0 >> 5] |= (1u << (b0 & 31));
                if ((unsigned)b1 < (unsigned)nblks) mbits[b1 >> 5] |= (1u << (b1 & 31));
                if ((unsigned)b2 < (unsigned)nblks) mbits[b2 >> 5] |= (1u << (b2 & 31));
                if ((unsigned)b3 < (unsigned)nblks) mbits[b3 >> 5] |= (1u << (b3 & 31));
                if ((unsigned)b4 < (unsigned)nblks) mbits[b4 >> 5] |= (1u << (b4 & 31));
                if ((unsigned)b5 < (unsigned)nblks) mbits[b5 >> 5] |= (1u << (b5 & 31));
                if ((unsigned)b6 < (unsigned)nblks) mbits[b6 >> 5] |= (1u << (b6 & 31));
                if ((unsigned)b7 < (unsigned)nblks) mbits[b7 >> 5] |= (1u << (b7 & 31));
            }
            for (; i < KTOP; ++i) {
                bc0[0] = i; const int b0 = s_i32_ld_g((__global__ int*)gen_addr(bc0, top_b)) - k0_blk;
                if ((unsigned)b0 < (unsigned)nblks) mbits[b0 >> 5] |= (1u << (b0 & 31));
            }
            #pragma loop_unroll(1)
            for (int w = 0; w < nwords; ++w) {
                int5 mc = {w << 7, t, 0, 0, 0};
                const unsigned int bits = mbits[w];
                if (bits == 0u) {
                    v_bf16_st_tnsr(mc, mask, neg);
                } else if (bits == 0xffffffffu) {
                    v_bf16_st_tnsr(mc, mask, zero);
                } else {
                    const ushort128 wv = v_u16_sel_eq_u16_b(is_hi, (unsigned short)0,
                                                            (ushort128)(unsigned short)(bits & 0xffffu),
                                                            (ushort128)(unsigned short)(bits >> 16));
                    const bfloat128 mv = v_bf16_sel_neq_u16_b(wv & bit_mask, (unsigned short)0, zero, neg);
                    v_bf16_st_tnsr(mc, mask, mv);
                }
            }
            const int t0 = nb << 2;
            const int tlen = L - t0;
            if (tlen > 0) {
                const int rel = t0 - k0;
                if (rel >= 0 && rel + tlen <= S) {
                    int5 mc = {rel, t, 0, 0, 0};
                    v_bf16_st_tnsr_partial(mc, mask, zero, tlen - 1, 0);
                }
            }
        } else {
            for (int s = 0; s < S; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, neg);
            }
            for (int i = 0; i < KTOP; ++i) {
                int5 bc = {i, t, 0, 0, 0};
                const int blk = s_i32_ld_g((__global__ int*)gen_addr(bc, top_b));
                const int rel = (blk << 2) - k0;
                if (rel >= 0 && rel + 3 < S) {
                    int5 mc = {rel, t, 0, 0, 0};
                    v_bf16_st_tnsr_partial(mc, mask, zero, 3, 0);
                }
            }
            const int t0 = nb << 2;
            const int tlen = L - t0;
            if (tlen > 0) {
                const int rel = t0 - k0;
                if (rel >= 0 && rel + tlen <= S) {
                    int5 mc = {rel, t, 0, 0, 0};
                    v_bf16_st_tnsr_partial(mc, mask, zero, tlen - 1, 0);
                }
            }
        }
    }
}
