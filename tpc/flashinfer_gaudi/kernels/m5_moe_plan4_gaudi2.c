// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL T=4 Shared-Expert Deduplication & LPT Planner (1 TPC core, ~0.5 us!).
// Groups 40 (t, j) routing pairs into U <= 40 unique experts sorted descending by count (4, 3, 2, 1)
// so shared MXFP4 weights are loaded & unpacked ONCE across all matching tokens in T=4 Verify!
// Tensors (dim 0 fastest):
//   idx    i32 [J=10, T=4]
//   u_exp  i32 [41]        (u_exp[0..U-1] = expert ids, u_exp[40] = U)
//   u_cnt  i32 [40]        (1..4 tokens per unique expert)
//   u_tok  i32 [4, 40]     (token id 0..3 for m=0..cnt-1)
//   u_slot i32 [4, 40]     (slot id 0..9 for m=0..cnt-1)
// Index space: [1]. Params: none.

__local__ int m5p_exp[40];
__local__ int m5p_cnt[40];
__local__ int m5p_tok[160];
__local__ int m5p_slot[160];

void main(tensor idx, tensor u_exp, tensor u_cnt, tensor u_tok, tensor u_slot)
{
    const int J = get_dim_size(idx, 0);
    const int T = get_dim_size(idx, 1);
    int U = 0;

    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < J; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            if (e < 0) continue;
            int found = -1;
            for (int u = 0; u < U; ++u) {
                if (m5p_exp[u] == e) { found = u; break; }
            }
            if (found < 0) {
                found = U++;
                m5p_exp[found] = e;
                m5p_cnt[found] = 0;
            }
            const int m = m5p_cnt[found];
            if (m < 4) {
                m5p_tok[(found << 2) + m] = t;
                m5p_slot[(found << 2) + m] = j;
                m5p_cnt[found] = m + 1;
            }
        }
    }

    // Emit sorted descending by count (4, 3, 2, 1) for LPT load balancing across 24 TPCs!
    int out_u = 0;
    for (int target_c = 4; target_c >= 1; --target_c) {
        for (int u = 0; u < U; ++u) {
            if (m5p_cnt[u] != target_c) continue;
            int5 ec = {out_u, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(ec, u_exp), m5p_exp[u]);
            s_i32_st_g((__global__ int*)gen_addr(ec, u_cnt), target_c);
            int packed = 0;
            for (int m = 0; m < target_c; ++m) {
                const int b = ((m5p_tok[(u << 2) + m] & 3) << 4) | (m5p_slot[(u << 2) + m] & 15);
                packed |= (b << (m << 3));
            }
            int5 mc = {0, out_u, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(mc, u_tok), packed);
            s_i32_st_g((__global__ int*)gen_addr(mc, u_slot), 0);
            ++out_u;
        }
    }
    int5 uc = {40, 0, 0, 0, 0};
    s_i32_st_g((__global__ int*)gen_addr(uc, u_exp), out_u);
    cache_flush();
}
