// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) O(1) MoE Expert Deduplicator & 3-Queue Chunk Planner (m1 / m2 / m4).
// Uses a 512-entry SLM hash table (ZERO O(U*N) linear search!) and s_i32_st_tnsr_s (NO cache_flush!).
// Tensors (dim 0 fastest):
//   idx     i32 [J*T]        (80 for T=8, 160 for T=16)
//   u_exp   i32 [MAX_U+1]    (81 for T=8, 161 for T=16; u_exp[MAX_U] = U)
//   u_tok   i32 [MAX_M, MAX_U] ([8, 80] or [16, 160])
//   u_slot  i32 [MAX_M, MAX_U] ([8, 80] or [16, 160])
//   u_m1    i32 [MAX_U+1]    (cnt==1 chunks; u_m1[MAX_U] = c1)
//   u_m2    i32 [MAX_U+1]    (cnt==2 chunks; u_m2[MAX_U] = c2)
//   u_m4    i32 [MAX_U+1]    (cnt==3,4 chunks; u_m4[MAX_U] = c4)
// Chunk code format: (u << u_sh) | (ii << 2) | (cnt - 1), where u_sh = (T <= 8) ? 5 : 6.
// Index space: [1] (1 TPC). Params: none.

__local__ int slm_e2u[512];
__local__ int slm_exp[160];
__local__ int slm_cnt[160];

void main(tensor idx, tensor u_exp, tensor u_tok, tensor u_slot, tensor u_m1, tensor u_m2, tensor u_m4)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int N     = get_dim_size(idx, 0);
    const int JJ    = 10;
    const int T     = N / 10;
    const int MAX_U = (T <= 8) ? 80 : 160;
    const int u_sh  = (T <= 8) ? 5 : 6;

    #pragma loop_unroll(8)
    for (int i = 0; i < 512; ++i) slm_e2u[i] = -1;

    int U = 0;
    for (int t = 0; t < T; ++t) {
        const int base = t * JJ;
        for (int j = 0; j < JJ; ++j) {
            int5 ic = {base + j, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            if (e < 0 || e >= 512) continue;
            int u = slm_e2u[e];
            if (u < 0) {
                u = U++;
                slm_e2u[e] = u;
                slm_exp[u] = e;
                slm_cnt[u] = 0;
            }
            const int m = slm_cnt[u];
            int5 tc = {m, u, 0, 0, 0};
            s_i32_st_tnsr_s(tc, u_tok, t);
            s_i32_st_tnsr_s(tc, u_slot, j);
            slm_cnt[u] = m + 1;
        }
    }

    int c1 = 0, c2 = 0, c4 = 0;
    for (int u = 0; u < U; ++u) {
        int5 uc = {u, 0, 0, 0, 0};
        s_i32_st_tnsr_s(uc, u_exp, slm_exp[u]);
        const int m = slm_cnt[u];
        int ii = 0;
        while (ii + 4 <= m) {
            int5 mc = {c4++, 0, 0, 0, 0};
            s_i32_st_tnsr_s(mc, u_m4, (u << u_sh) | (ii << 2) | 3);
            ii += 4;
        }
        const int rem = m - ii;
        if (rem == 3) {
            int5 mc = {c4++, 0, 0, 0, 0};
            s_i32_st_tnsr_s(mc, u_m4, (u << u_sh) | (ii << 2) | 2);
        } else if (rem == 2) {
            int5 mc = {c2++, 0, 0, 0, 0};
            s_i32_st_tnsr_s(mc, u_m2, (u << u_sh) | (ii << 2) | 1);
        } else if (rem == 1) {
            int5 mc = {c1++, 0, 0, 0, 0};
            s_i32_st_tnsr_s(mc, u_m1, (u << u_sh) | (ii << 2) | 0);
        }
    }

    int5 endc = {MAX_U, 0, 0, 0, 0};
    s_i32_st_tnsr_s(endc, u_exp, U);
    s_i32_st_tnsr_s(endc, u_m1, c1);
    s_i32_st_tnsr_s(endc, u_m2, c2);
    s_i32_st_tnsr_s(endc, u_m4, c4);
}
