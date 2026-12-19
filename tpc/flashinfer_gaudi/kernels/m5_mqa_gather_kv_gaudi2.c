// SPDX-License-Identifier: Apache-2.0
// Mistral 5 O(1) Sparse-MQA decode/verify/prefill KV gather (top-2048 selected rows from [256, cap] -> [256, 2048, T]).
// Software-pipelined ping-pong 4-row HBM gather (32 concurrent 256B HBM loads in flight, hiding all SRAM stores
// inside the next batch's HBM latency -> 0 spills, 100% bit-exact!).
// Tensors (dim 0 fastest):
//   top_idx i32  [KTOP, T]      (KTOP % 8 == 0, e.g. 2048)
//   kc      bf16 [256, cap]
//   vc      bf16 [256, cap]
//   k_sel   bf16 [256, KTOP, T]
//   v_sel   bf16 [256, KTOP, T]
// Index space: [KTOP / 8, T] (or 1D [KTOP / 8] for T=1). Params: none.

void main(tensor top_idx, tensor kc, tensor vc, tensor k_sel, tensor v_sel)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();

    if (start[0] >= end[0]) return;

    #pragma loop_unroll(1)
    for (int t = start[1]; t < end[1]; ++t) {
        // Prologue: issue Batch 0 (rows 0..3 of g = start[0]) into ping buffer A (16 loads in flight)
        const int base0 = start[0] << 3;
        int5 ic = {base0, t, 0, 0, 0};
        int r0 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx)); ic[0] = base0 + 1;
        int r1 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx)); ic[0] = base0 + 2;
        int r2 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx)); ic[0] = base0 + 3;
        int r3 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));

        int5 s0a = {0, r0, 0, 0, 0}, s0b = {128, r0, 0, 0, 0};
        int5 s1a = {0, r1, 0, 0, 0}, s1b = {128, r1, 0, 0, 0};
        int5 s2a = {0, r2, 0, 0, 0}, s2b = {128, r2, 0, 0, 0};
        int5 s3a = {0, r3, 0, 0, 0}, s3b = {128, r3, 0, 0, 0};
        bfloat128 k0a = v_bf16_ld_tnsr_b(s0a, kc, SW_L0CS);
        bfloat128 k0b = v_bf16_ld_tnsr_b(s0b, kc, SW_L0CS);
        bfloat128 v0a = v_bf16_ld_tnsr_b(s0a, vc, SW_L0CS);
        bfloat128 v0b = v_bf16_ld_tnsr_b(s0b, vc, SW_L0CS);
        bfloat128 k1a = v_bf16_ld_tnsr_b(s1a, kc, SW_L0CS);
        bfloat128 k1b = v_bf16_ld_tnsr_b(s1b, kc, SW_L0CS);
        bfloat128 v1a = v_bf16_ld_tnsr_b(s1a, vc, SW_L0CS);
        bfloat128 v1b = v_bf16_ld_tnsr_b(s1b, vc, SW_L0CS);
        bfloat128 k2a = v_bf16_ld_tnsr_b(s2a, kc, SW_L0CS);
        bfloat128 k2b = v_bf16_ld_tnsr_b(s2b, kc, SW_L0CS);
        bfloat128 v2a = v_bf16_ld_tnsr_b(s2a, vc, SW_L0CS);
        bfloat128 v2b = v_bf16_ld_tnsr_b(s2b, vc, SW_L0CS);
        bfloat128 k3a = v_bf16_ld_tnsr_b(s3a, kc, SW_L0CS);
        bfloat128 k3b = v_bf16_ld_tnsr_b(s3b, kc, SW_L0CS);
        bfloat128 v3a = v_bf16_ld_tnsr_b(s3a, vc, SW_L0CS);
        bfloat128 v3b = v_bf16_ld_tnsr_b(s3b, vc, SW_L0CS);

        #pragma loop_unroll(1)
        for (int g = start[0]; g < end[0]; ++g) {
            const int base = g << 3;
            // Issue Batch 1 (rows 4..7 of g) into pong buffer B BEFORE storing A!
            ic[0] = base + 4; const int r4 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));
            ic[0] = base + 5; const int r5 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));
            ic[0] = base + 6; const int r6 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));
            ic[0] = base + 7; const int r7 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));

            int5 s4a = {0, r4, 0, 0, 0}, s4b = {128, r4, 0, 0, 0};
            int5 s5a = {0, r5, 0, 0, 0}, s5b = {128, r5, 0, 0, 0};
            int5 s6a = {0, r6, 0, 0, 0}, s6b = {128, r6, 0, 0, 0};
            int5 s7a = {0, r7, 0, 0, 0}, s7b = {128, r7, 0, 0, 0};
            const bfloat128 k4a = v_bf16_ld_tnsr_b(s4a, kc, SW_L0CS);
            const bfloat128 k4b = v_bf16_ld_tnsr_b(s4b, kc, SW_L0CS);
            const bfloat128 v4a = v_bf16_ld_tnsr_b(s4a, vc, SW_L0CS);
            const bfloat128 v4b = v_bf16_ld_tnsr_b(s4b, vc, SW_L0CS);
            const bfloat128 k5a = v_bf16_ld_tnsr_b(s5a, kc, SW_L0CS);
            const bfloat128 k5b = v_bf16_ld_tnsr_b(s5b, kc, SW_L0CS);
            const bfloat128 v5a = v_bf16_ld_tnsr_b(s5a, vc, SW_L0CS);
            const bfloat128 v5b = v_bf16_ld_tnsr_b(s5b, vc, SW_L0CS);
            const bfloat128 k6a = v_bf16_ld_tnsr_b(s6a, kc, SW_L0CS);
            const bfloat128 k6b = v_bf16_ld_tnsr_b(s6b, kc, SW_L0CS);
            const bfloat128 v6a = v_bf16_ld_tnsr_b(s6a, vc, SW_L0CS);
            const bfloat128 v6b = v_bf16_ld_tnsr_b(s6b, vc, SW_L0CS);
            const bfloat128 k7a = v_bf16_ld_tnsr_b(s7a, kc, SW_L0CS);
            const bfloat128 k7b = v_bf16_ld_tnsr_b(s7b, kc, SW_L0CS);
            const bfloat128 v7a = v_bf16_ld_tnsr_b(s7a, vc, SW_L0CS);
            const bfloat128 v7b = v_bf16_ld_tnsr_b(s7b, vc, SW_L0CS);

            // Store ping buffer A (rows 0..3 of g) while pong B HBM loads are in flight!
            int5 da = {0, base, t, 0, 0}, db = {128, base, t, 0, 0};
            v_bf16_st_tnsr(da, k_sel, k0a); v_bf16_st_tnsr(db, k_sel, k0b);
            v_bf16_st_tnsr(da, v_sel, v0a); v_bf16_st_tnsr(db, v_sel, v0b);
            da[1] = base + 1; db[1] = base + 1;
            v_bf16_st_tnsr(da, k_sel, k1a); v_bf16_st_tnsr(db, k_sel, k1b);
            v_bf16_st_tnsr(da, v_sel, v1a); v_bf16_st_tnsr(db, v_sel, v1b);
            da[1] = base + 2; db[1] = base + 2;
            v_bf16_st_tnsr(da, k_sel, k2a); v_bf16_st_tnsr(db, k_sel, k2b);
            v_bf16_st_tnsr(da, v_sel, v2a); v_bf16_st_tnsr(db, v_sel, v2b);
            da[1] = base + 3; db[1] = base + 3;
            v_bf16_st_tnsr(da, k_sel, k3a); v_bf16_st_tnsr(db, k_sel, k3b);
            v_bf16_st_tnsr(da, v_sel, v3a); v_bf16_st_tnsr(db, v_sel, v3b);

            // Prefetch next g's Batch 0 into ping buffer A BEFORE storing pong buffer B!
            if (g + 1 < end[0]) {
                const int nbase = (g + 1) << 3;
                ic[0] = nbase;     r0 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));
                ic[0] = nbase + 1; r1 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));
                ic[0] = nbase + 2; r2 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));
                ic[0] = nbase + 3; r3 = s_i32_ld_g((__global__ int*)gen_addr(ic, top_idx));
                s0a[1] = r0; s0b[1] = r0; s1a[1] = r1; s1b[1] = r1;
                s2a[1] = r2; s2b[1] = r2; s3a[1] = r3; s3b[1] = r3;
                k0a = v_bf16_ld_tnsr_b(s0a, kc, SW_L0CS); k0b = v_bf16_ld_tnsr_b(s0b, kc, SW_L0CS);
                v0a = v_bf16_ld_tnsr_b(s0a, vc, SW_L0CS); v0b = v_bf16_ld_tnsr_b(s0b, vc, SW_L0CS);
                k1a = v_bf16_ld_tnsr_b(s1a, kc, SW_L0CS); k1b = v_bf16_ld_tnsr_b(s1b, kc, SW_L0CS);
                v1a = v_bf16_ld_tnsr_b(s1a, vc, SW_L0CS); v1b = v_bf16_ld_tnsr_b(s1b, vc, SW_L0CS);
                k2a = v_bf16_ld_tnsr_b(s2a, kc, SW_L0CS); k2b = v_bf16_ld_tnsr_b(s2b, kc, SW_L0CS);
                v2a = v_bf16_ld_tnsr_b(s2a, vc, SW_L0CS); v2b = v_bf16_ld_tnsr_b(s2b, vc, SW_L0CS);
                k3a = v_bf16_ld_tnsr_b(s3a, kc, SW_L0CS); k3b = v_bf16_ld_tnsr_b(s3b, kc, SW_L0CS);
                v3a = v_bf16_ld_tnsr_b(s3a, vc, SW_L0CS); v3b = v_bf16_ld_tnsr_b(s3b, vc, SW_L0CS);
            }

            // Store pong buffer B (rows 4..7 of g) while next A HBM loads are in flight!
            da[1] = base + 4; db[1] = base + 4;
            v_bf16_st_tnsr(da, k_sel, k4a); v_bf16_st_tnsr(db, k_sel, k4b);
            v_bf16_st_tnsr(da, v_sel, v4a); v_bf16_st_tnsr(db, v_sel, v4b);
            da[1] = base + 5; db[1] = base + 5;
            v_bf16_st_tnsr(da, k_sel, k5a); v_bf16_st_tnsr(db, k_sel, k5b);
            v_bf16_st_tnsr(da, v_sel, v5a); v_bf16_st_tnsr(db, v_sel, v5b);
            da[1] = base + 6; db[1] = base + 6;
            v_bf16_st_tnsr(da, k_sel, k6a); v_bf16_st_tnsr(db, k_sel, k6b);
            v_bf16_st_tnsr(da, v_sel, v6a); v_bf16_st_tnsr(db, v_sel, v6b);
            da[1] = base + 7; db[1] = base + 7;
            v_bf16_st_tnsr(da, k_sel, k7a); v_bf16_st_tnsr(db, k_sel, k7b);
            v_bf16_st_tnsr(da, v_sel, v7a); v_bf16_st_tnsr(db, v_sel, v7b);
        }
    }
}
