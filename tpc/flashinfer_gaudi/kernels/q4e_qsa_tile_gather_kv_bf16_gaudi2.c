// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp QSA Tile-Union KV Gather: gathers M_sel blocks (4 * M_sel rows) per tile into contiguous [256, 4*M_sel, N_TILES]!
// Branchless 256B-aligned coalesced 4-row block copies for BOTH KV heads simultaneously!
// Tensors (dim 0 fastest):
//   sel_blks i32  [M_sel, N_TILES]   (M_sel % 8 == 0)
//   k_cache  bf16 [256, cap, 2]
//   v_cache  bf16 [256, cap, 2]
//   k_u0     bf16 [256, 4 * M_sel, N_TILES]
//   k_u1     bf16 [256, 4 * M_sel, N_TILES]
//   v_u0     bf16 [256, 4 * M_sel, N_TILES]
//   v_u1     bf16 [256, 4 * M_sel, N_TILES]
// Index space: [M_sel / 8, N_TILES]. Params: none.

void main(tensor sel_blks, tensor k_cache, tensor v_cache, tensor k_u0, tensor k_u1, tensor v_u0, tensor v_u1)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    #pragma loop_unroll(1)
    for (int u = start[1]; u < end[1]; ++u) {
        #pragma loop_unroll(1)
        for (int mg = start[0]; mg < end[0]; ++mg) {
            const int m0 = mg << 3;
            // Batch-prefetch all 8 block IDs upfront (hides HBM scalar latency 8x!)
            int5 sc0 = {m0 + 0, u, 0, 0, 0}, sc1 = {m0 + 1, u, 0, 0, 0};
            int5 sc2 = {m0 + 2, u, 0, 0, 0}, sc3 = {m0 + 3, u, 0, 0, 0};
            int5 sc4 = {m0 + 4, u, 0, 0, 0}, sc5 = {m0 + 5, u, 0, 0, 0};
            int5 sc6 = {m0 + 6, u, 0, 0, 0}, sc7 = {m0 + 7, u, 0, 0, 0};
            int b[8];
            b[0] = s_i32_ld_g((__global__ int*)gen_addr(sc0, sel_blks));
            b[1] = s_i32_ld_g((__global__ int*)gen_addr(sc1, sel_blks));
            b[2] = s_i32_ld_g((__global__ int*)gen_addr(sc2, sel_blks));
            b[3] = s_i32_ld_g((__global__ int*)gen_addr(sc3, sel_blks));
            b[4] = s_i32_ld_g((__global__ int*)gen_addr(sc4, sel_blks));
            b[5] = s_i32_ld_g((__global__ int*)gen_addr(sc5, sel_blks));
            b[6] = s_i32_ld_g((__global__ int*)gen_addr(sc6, sel_blks));
            b[7] = s_i32_ld_g((__global__ int*)gen_addr(sc7, sel_blks));
            for (int k = 0; k < 8; ++k) if (b[k] < 0) b[k] = 0;

            // Software-pipelined 1-row-ahead gather across all 32 rows (8 blocks x 4 rows):
            // overlaps next row's 8 HBM loads with current row's 8 HBM stores (16 VRF, 0 spills!)
            int cs = b[0] << 2;
            int cd = m0 << 2;
            int5 k0a = {0, cs, 0, 0, 0}, k0b = {128, cs, 0, 0, 0};
            int5 k1a = {0, cs, 1, 0, 0}, k1b = {128, cs, 1, 0, 0};
            bfloat128 rk0a = v_bf16_ld_tnsr_b(k0a, k_cache, SW_L0CS);
            bfloat128 rk0b = v_bf16_ld_tnsr_b(k0b, k_cache, SW_L0CS);
            bfloat128 rk1a = v_bf16_ld_tnsr_b(k1a, k_cache, SW_L0CS);
            bfloat128 rk1b = v_bf16_ld_tnsr_b(k1b, k_cache, SW_L0CS);
            bfloat128 rv0a = v_bf16_ld_tnsr_b(k0a, v_cache, SW_L0CS);
            bfloat128 rv0b = v_bf16_ld_tnsr_b(k0b, v_cache, SW_L0CS);
            bfloat128 rv1a = v_bf16_ld_tnsr_b(k1a, v_cache, SW_L0CS);
            bfloat128 rv1b = v_bf16_ld_tnsr_b(k1b, v_cache, SW_L0CS);

            #pragma loop_unroll(1)
            for (int r = 0; r < 31; ++r) {
                const int nr = r + 1;
                const int ns = (b[nr >> 2] << 2) + (nr & 3);
                int5 n0a = {0, ns, 0, 0, 0}, n0b = {128, ns, 0, 0, 0};
                int5 n1a = {0, ns, 1, 0, 0}, n1b = {128, ns, 1, 0, 0};
                const bfloat128 nk0a = v_bf16_ld_tnsr_b(n0a, k_cache, SW_L0CS);
                const bfloat128 nk0b = v_bf16_ld_tnsr_b(n0b, k_cache, SW_L0CS);
                const bfloat128 nk1a = v_bf16_ld_tnsr_b(n1a, k_cache, SW_L0CS);
                const bfloat128 nk1b = v_bf16_ld_tnsr_b(n1b, k_cache, SW_L0CS);
                const bfloat128 nv0a = v_bf16_ld_tnsr_b(n0a, v_cache, SW_L0CS);
                const bfloat128 nv0b = v_bf16_ld_tnsr_b(n0b, v_cache, SW_L0CS);
                const bfloat128 nv1a = v_bf16_ld_tnsr_b(n1a, v_cache, SW_L0CS);
                const bfloat128 nv1b = v_bf16_ld_tnsr_b(n1b, v_cache, SW_L0CS);

                int5 da = {0, cd + r, u, 0, 0}, db = {128, cd + r, u, 0, 0};
                v_bf16_st_tnsr(da, k_u0, rk0a); v_bf16_st_tnsr(db, k_u0, rk0b);
                v_bf16_st_tnsr(da, k_u1, rk1a); v_bf16_st_tnsr(db, k_u1, rk1b);
                v_bf16_st_tnsr(da, v_u0, rv0a); v_bf16_st_tnsr(db, v_u0, rv0b);
                v_bf16_st_tnsr(da, v_u1, rv1a); v_bf16_st_tnsr(db, v_u1, rv1b);

                rk0a = nk0a; rk0b = nk0b; rk1a = nk1a; rk1b = nk1b;
                rv0a = nv0a; rv0b = nv0b; rv1a = nv1a; rv1b = nv1b;
            }
            int5 da = {0, cd + 31, u, 0, 0}, db = {128, cd + 31, u, 0, 0};
            v_bf16_st_tnsr(da, k_u0, rk0a); v_bf16_st_tnsr(db, k_u0, rk0b);
            v_bf16_st_tnsr(da, k_u1, rk1a); v_bf16_st_tnsr(db, k_u1, rk1b);
            v_bf16_st_tnsr(da, v_u0, rv0a); v_bf16_st_tnsr(db, v_u0, rv0b);
            v_bf16_st_tnsr(da, v_u1, rv1a); v_bf16_st_tnsr(db, v_u1, rv1b);
        }
    }
}
