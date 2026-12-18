// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Sparse-MQA additive attention mask builder (causal when use_topk==0 or L<=KTOP, else top-K sparse).
// Uses a 2 KiB SLM bitmask (1 bit/token up to S=16384) with 8-way overlapped loads and full vector stores,
// with automatic fallback for S > 16384.
// Tensors (dim 0 fastest):
//   top_idx i32  [KTOP, T]  (only read when use_topk != 0)
//   pos0    i32  [1]
//   mask    bf16 [S, T]     (S % 128 == 0)
// Scalar param (SRF 0): use_topk (i32: 0 = dense causal, 1 = sparse top-KTOP).
// Index space: [T].

void main(tensor top_idx, tensor pos0, tensor mask, int use_topk)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(mask, 0);
    const int KTOP = get_dim_size(top_idx, 0);
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const bfloat128 zero = (bfloat128)0;
    const bfloat128 neg = (bfloat128)(bf16)(-1.0e30f);
    const ushort128 lanes128 = read_lane_id_2b_b();

    unsigned int mbits[512];  // 2 KiB SLM -> covers S <= 16384 (512 * 32 bits)
    const int nwords = S >> 5;
    const ushort128 w_sel = lanes128 >> 4;        // 0..7 (8 16-bit half-words per 128 lanes)
    const ushort128 b_mask = (ushort128)1 << (lanes128 & (ushort128)15);

    for (int t = start[0]; t < end[0]; ++t) {
        const int L = p0 + t + 1;
        if (use_topk == 0 || L <= KTOP) {
            const int lim = L < S ? (L > 0 ? L : 0) : S;
            const int full = lim & ~127;
            for (int s = 0; s < full; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, zero);
            }
            int s_next = full;
            const int rest = lim - full;
            if (rest > 0) {
                int5 mc = {full, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, v_bf16_sel_less_u16_b(lanes128, (unsigned short)rest, zero, neg));
                s_next += 128;
            }
            for (int s = s_next; s < S; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, neg);
            }
        } else if (nwords <= 512) {
            for (int w = 0; w < nwords; ++w) mbits[w] = 0u;
            int5 bc = {0, t, 0, 0, 0};
            int i = 0;
            #pragma loop_unroll(1)
            for (; i + 7 < KTOP; i += 8) {
                bc[0] = i + 0; const int j0 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                bc[0] = i + 1; const int j1 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                bc[0] = i + 2; const int j2 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                bc[0] = i + 3; const int j3 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                bc[0] = i + 4; const int j4 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                bc[0] = i + 5; const int j5 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                bc[0] = i + 6; const int j6 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                bc[0] = i + 7; const int j7 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                if ((unsigned)j0 < (unsigned)S) mbits[j0 >> 5] |= (1u << (j0 & 31));
                if ((unsigned)j1 < (unsigned)S) mbits[j1 >> 5] |= (1u << (j1 & 31));
                if ((unsigned)j2 < (unsigned)S) mbits[j2 >> 5] |= (1u << (j2 & 31));
                if ((unsigned)j3 < (unsigned)S) mbits[j3 >> 5] |= (1u << (j3 & 31));
                if ((unsigned)j4 < (unsigned)S) mbits[j4 >> 5] |= (1u << (j4 & 31));
                if ((unsigned)j5 < (unsigned)S) mbits[j5 >> 5] |= (1u << (j5 & 31));
                if ((unsigned)j6 < (unsigned)S) mbits[j6 >> 5] |= (1u << (j6 & 31));
                if ((unsigned)j7 < (unsigned)S) mbits[j7 >> 5] |= (1u << (j7 & 31));
            }
            for (; i < KTOP; ++i) {
                bc[0] = i; const int j0 = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                if ((unsigned)j0 < (unsigned)S) mbits[j0 >> 5] |= (1u << (j0 & 31));
            }
            #pragma loop_unroll(1)
            for (int s = 0; s < S; s += 128) {
                const int w0 = s >> 5;
                const unsigned int u0 = mbits[w0 + 0], u1 = mbits[w0 + 1];
                const unsigned int u2 = mbits[w0 + 2], u3 = mbits[w0 + 3];
                int5 mc = {s, t, 0, 0, 0};
                if ((u0 | u1 | u2 | u3) == 0u) {
                    v_bf16_st_tnsr(mc, mask, neg);
                } else if ((u0 & u1 & u2 & u3) == 0xffffffffu) {
                    v_bf16_st_tnsr(mc, mask, zero);
                } else {
                    ushort128 hv = (ushort128)(unsigned short)(u0 & 0xffffu);
                    hv = v_u16_sel_eq_u16_b(w_sel, (unsigned short)1, (ushort128)(unsigned short)(u0 >> 16),    hv);
                    hv = v_u16_sel_eq_u16_b(w_sel, (unsigned short)2, (ushort128)(unsigned short)(u1 & 0xffffu), hv);
                    hv = v_u16_sel_eq_u16_b(w_sel, (unsigned short)3, (ushort128)(unsigned short)(u1 >> 16),    hv);
                    hv = v_u16_sel_eq_u16_b(w_sel, (unsigned short)4, (ushort128)(unsigned short)(u2 & 0xffffu), hv);
                    hv = v_u16_sel_eq_u16_b(w_sel, (unsigned short)5, (ushort128)(unsigned short)(u2 >> 16),    hv);
                    hv = v_u16_sel_eq_u16_b(w_sel, (unsigned short)6, (ushort128)(unsigned short)(u3 & 0xffffu), hv);
                    hv = v_u16_sel_eq_u16_b(w_sel, (unsigned short)7, (ushort128)(unsigned short)(u3 >> 16),    hv);
                    v_bf16_st_tnsr(mc, mask, v_bf16_sel_neq_u16_b(hv & b_mask, (unsigned short)0, zero, neg));
                }
            }
        } else {
            for (int s = 0; s < S; s += 128) {
                int5 mc = {s, t, 0, 0, 0};
                v_bf16_st_tnsr(mc, mask, neg);
            }
            for (int i = 0; i < KTOP; ++i) {
                int5 bc = {i, t, 0, 0, 0};
                const int j = s_i32_ld_g((__global__ int*)gen_addr(bc, top_idx));
                if ((unsigned)j < (unsigned)S) {
                    int5 mc = {j, t, 0, 0, 0};
                    v_bf16_st_tnsr_partial(mc, mask, zero, 0, 0);
                }
            }
        }
    }
}
