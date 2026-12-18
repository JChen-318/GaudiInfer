// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL General T<=32 Shared-Expert Deduplication & LPT Planner (1 TPC core, O(T*J + E)).
// Groups up to 320 (t, j) routing pairs into U <= 320 unique (expert, cnt<=4) groups sorted descending
// by count (4, 3, 2, 1) so shared MXFP4 weights are loaded & unpacked ONCE across all matching tokens
// across ALL concurrent batch slots & MTP speculative tokens!
// Tensors (dim 0 fastest):
//   idx    i32 [J=10, T]     (T <= 32; tokens >= T_valid can have idx < 0 to skip!)
//   u_exp  i32 [321]         (u_exp[0..U-1] = expert ids, u_exp[320] = U)
//   u_cnt  i32 [320]         (1..4 tokens per group)
//   u_tok  i32 [320]         (4 packed bytes: byte m = t in 0..31)
//   u_slot i32 [320]         (4 packed bytes: byte m = j in 0..9)
// Scalar param (SRF 0): T_valid (int: valid token count <= T; 0 means use T).
// Index space: [1].

__local__ int m5pn_head[512];
__local__ int m5pn_cnt[512];
__local__ int m5pn_next[320];
__local__ int m5pn_tok[320];
__local__ int m5pn_slot[320];
__local__ int m5pn_act_e[320];

__local__ int m5pn_g_exp[320];
__local__ int m5pn_g_cnt[320];
__local__ int m5pn_g_tok[320];
__local__ int m5pn_g_slot[320];

void main(tensor idx, tensor u_exp, tensor u_cnt, tensor u_tok, tensor u_slot, int T_valid)
{
    const int J = get_dim_size(idx, 0);
    int T = get_dim_size(idx, 1);
    if (T_valid > 0 && T_valid < T) T = T_valid;
    if (T > 32) T = 32;

    for (int e = 0; e < 512; ++e) {
        m5pn_head[e] = -1;
        m5pn_cnt[e]  = 0;
    }

    int n_nodes = 0;
    int n_act   = 0;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < J; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            if (e < 0 || e >= 512) continue;
            if (m5pn_cnt[e] == 0) {
                m5pn_act_e[n_act++] = e;
            }
            const int id = n_nodes++;
            m5pn_tok[id]  = t;
            m5pn_slot[id] = j;
            m5pn_next[id] = m5pn_head[e];
            m5pn_head[e]  = id;
            m5pn_cnt[e]  += 1;
        }
    }

    // Partition each active expert's assignments into groups of <= 4 tokens
    int n_grp = 0;
    for (int a = 0; a < n_act; ++a) {
        const int e = m5pn_act_e[a];
        int cur = m5pn_head[e];
        while (cur >= 0) {
            int c = 0;
            int pt = 0, pj = 0;
            while (cur >= 0 && c < 4) {
                pt |= ((m5pn_tok[cur]  & 0xFF) << (c << 3));
                pj |= ((m5pn_slot[cur] & 0xFF) << (c << 3));
                cur = m5pn_next[cur];
                ++c;
            }
            m5pn_g_exp[n_grp]  = e;
            m5pn_g_cnt[n_grp]  = c;
            m5pn_g_tok[n_grp]  = pt;
            m5pn_g_slot[n_grp] = pj;
            ++n_grp;
        }
    }

    // Emit sorted descending by group size (4, 3, 2, 1) for LPT load balancing across 24 TPCs!
    int out_u = 0;
    for (int target_c = 4; target_c >= 1; --target_c) {
        for (int g = 0; g < n_grp; ++g) {
            if (m5pn_g_cnt[g] != target_c) continue;
            int5 ec = {out_u, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(ec, u_exp),  m5pn_g_exp[g]);
            s_i32_st_g((__global__ int*)gen_addr(ec, u_cnt),  target_c);
            s_i32_st_g((__global__ int*)gen_addr(ec, u_tok),  m5pn_g_tok[g]);
            s_i32_st_g((__global__ int*)gen_addr(ec, u_slot), m5pn_g_slot[g]);
            ++out_u;
        }
    }
    int5 uc = {320, 0, 0, 0, 0};
    s_i32_st_g((__global__ int*)gen_addr(uc, u_exp), out_u);
    cache_flush();
}
