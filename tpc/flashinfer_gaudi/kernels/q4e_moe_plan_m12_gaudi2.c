// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Unified Hybrid-MME + Dual-Queue LPT MoE Planner (T=8 or T=16, HMAX <= 36).
// Places top <=h_max experts with cnt >= h_min into Heavy-MME slots (h_exp/h_cnt/h_tok/h_slot) sorted by descending cnt,
// and packs ALL remaining experts into TWO LPT-ordered queues via vector v_i32_st_tnsr (zero cache_flush!):
//   - u_m12: LPT m4+m2+m1 (quads/triples -> pairs -> singles) for W13 Up (large K=2560, halves HBM weight reads!)
//   - u_m21: LPT m2+m1    (pairs -> singles)                  for W2 Down (smaller K=640, zero VLM-fold overhead!)
// Tensors (dim 0 fastest):
//   idx    i32 [T * 10]
//   h_exp  i32 [HMAX_CAP]      (36)
//   h_cnt  i32 [HMAX_CAP]
//   h_tok  i32 [T, HMAX_CAP]
//   h_slot i32 [T, HMAX_CAP]
//   u_exp  i32 [MAX_U + 1]     ([MAX_U] = lu)
//   u_tok  i32 [T, MAX_U]
//   u_slot i32 [T, MAX_U]
//   u_m12  i32 [MAX_U + 1]     ([MAX_U] = q421; code = (u << u_sh) | (k0 << 2) | (cnt - 1))
//   u_m21  i32 [MAX_U + 1]     ([MAX_U] = q21;  code = (u << u_sh) | (k0 << 2) | (cnt - 1))
// Index space: [1]. Params: h_max (i32 <= 36), h_min (i32 >= 1).

__local__ int pm12_e2u[512];
__local__ int pm12_exp[160];
__local__ int pm12_cnt[160];
__local__ int pm12_head[160];
__local__ int pm12_next[160];
__local__ int pm12_tok[160];
__local__ int pm12_slot[160];
__local__ int pm12_bhead[17];
__local__ int pm12_bnext[160];
__local__ int pm12_q4[160];
__local__ int pm12_q2[160];
__local__ int pm12_q1[160];
__local__ int pm12_d2[160];
__local__ int pm12_d1[160];
__local__ int pm12_uexp[161];
__local__ int pm12_um12[161];
__local__ int pm12_um21[161];

void main(tensor idx,
          tensor h_exp, tensor h_cnt, tensor h_tok, tensor h_slot,
          tensor u_exp, tensor u_tok, tensor u_slot,
          tensor u_m12, tensor u_m21,
          int h_max, int h_min)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int N     = get_dim_size(idx, 0);
    const int T     = N / 10;
    const int MAX_U = (T <= 8) ? 80 : 160;
    const int u_sh  = (T <= 8) ? 5 : 6;
    const int HMAX  = (h_max > 36) ? 36 : (h_max < 0 ? 0 : h_max);
    const int HMIN  = (h_min < 1) ? 1 : h_min;
    const int64 ilanes = (int64)read_lane_id_4b_b();

    #pragma loop_unroll(8)
    for (int i = 0; i < 512; ++i) pm12_e2u[i] = -1;
    #pragma loop_unroll(4)
    for (int c = 0; c <= 16; ++c) pm12_bhead[c] = -1;

    int U = 0, node_i = 0;
    #pragma loop_unroll(1)
    for (int t = 0; t < T; ++t) {
        const int base = t * 10;
        #pragma loop_unroll(1)
        for (int j = 0; j < 10; ++j) {
            int5 ic = {base + j, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            if (e < 0 || e >= 512) continue;
            int u = pm12_e2u[e];
            if (u < 0) {
                u = U++;
                pm12_e2u[e]  = u;
                pm12_exp[u]  = e;
                pm12_cnt[u]  = 0;
                pm12_head[u] = -1;
            }
            const int ni = node_i++;
            pm12_tok[ni]  = t;
            pm12_slot[ni] = j;
            pm12_next[ni] = pm12_head[u];
            pm12_head[u]  = ni;
            pm12_cnt[u]   = pm12_cnt[u] + 1;
        }
    }
    #pragma loop_unroll(1)
    for (int u = 0; u < U; ++u) {
        int c = pm12_cnt[u];
        if (c > 16) c = 16;
        pm12_bnext[u] = pm12_bhead[c];
        pm12_bhead[c] = u;
    }

    int h = 0, lu = 0, c4 = 0, c2 = 0, c1 = 0, d2 = 0, d1 = 0;
    int64 v_hexp = -1, v_hcnt = 0;

    // Buckets c = 16 down to 3 (multi-token hot experts, ~10-20% of U)
    #pragma loop_unroll(1)
    for (int c = 16; c >= 3; --c) {
        for (int u = pm12_bhead[c]; u >= 0; u = pm12_bnext[u]) {
            const int m = pm12_cnt[u];
            int64 vt = 0, vs = 0;
            int k = 0;
            for (int ni = pm12_head[u]; ni >= 0; ni = pm12_next[ni]) {
                vt = v_i32_sel_eq_i32_b(ilanes, k, pm12_tok[ni],  vt);
                vs = v_i32_sel_eq_i32_b(ilanes, k, pm12_slot[ni], vs);
                ++k;
            }
            if (c >= HMIN && h < HMAX) {
                v_hexp = v_i32_sel_eq_i32_b(ilanes, h, pm12_exp[u], v_hexp);
                v_hcnt = v_i32_sel_eq_i32_b(ilanes, h, m,           v_hcnt);
                int5 mc = {0, h, 0, 0, 0};
                v_i32_st_tnsr(mc, h_tok,  vt);
                v_i32_st_tnsr(mc, h_slot, vs);
                ++h;
            } else {
                const int cur_u = lu++;
                pm12_uexp[cur_u] = pm12_exp[u];
                int5 tc = {0, cur_u, 0, 0, 0};
                v_i32_st_tnsr(tc, u_tok,  vt);
                v_i32_st_tnsr(tc, u_slot, vs);

                // Queue 1 (u_m12): m4+m2+m1 for W13 Up
                int ii = 0;
                while (ii + 4 <= m) {
                    pm12_q4[c4++] = (cur_u << u_sh) | (ii << 2) | 3;
                    ii += 4;
                }
                const int rem = m - ii;
                if      (rem == 3) pm12_q4[c4++] = (cur_u << u_sh) | (ii << 2) | 2;
                else if (rem == 2) pm12_q2[c2++] = (cur_u << u_sh) | (ii << 2) | 1;
                else if (rem == 1) pm12_q1[c1++] = (cur_u << u_sh) | (ii << 2) | 0;

                // Queue 2 (u_m21): m2+m1 for W2 Down
                int jj = 0;
                while (jj + 2 <= m) {
                    pm12_d2[d2++] = (cur_u << u_sh) | (jj << 2) | 1;
                    jj += 2;
                }
                if (jj < m) pm12_d1[d1++] = (cur_u << u_sh) | (jj << 2) | 0;
            }
        }
    }

    // Fast path for c == 2 (pairs: ZERO while-loops, 1 sel_eq!)
    #pragma loop_unroll(1)
    for (int u = pm12_bhead[2]; u >= 0; u = pm12_bnext[u]) {
        const int n0 = pm12_head[u];
        const int n1 = pm12_next[n0];
        const int64 vt = v_i32_sel_eq_i32_b(ilanes, 1, pm12_tok[n1],  (int64)pm12_tok[n0]);
        const int64 vs = v_i32_sel_eq_i32_b(ilanes, 1, pm12_slot[n1], (int64)pm12_slot[n0]);
        if (2 >= HMIN && h < HMAX) {
            v_hexp = v_i32_sel_eq_i32_b(ilanes, h, pm12_exp[u], v_hexp);
            v_hcnt = v_i32_sel_eq_i32_b(ilanes, h, 2,           v_hcnt);
            int5 mc = {0, h, 0, 0, 0};
            v_i32_st_tnsr(mc, h_tok,  vt);
            v_i32_st_tnsr(mc, h_slot, vs);
            ++h;
        } else {
            const int cur_u = lu++;
            pm12_uexp[cur_u] = pm12_exp[u];
            int5 tc = {0, cur_u, 0, 0, 0};
            v_i32_st_tnsr(tc, u_tok,  vt);
            v_i32_st_tnsr(tc, u_slot, vs);
            const int code2 = (cur_u << u_sh) | 1;
            pm12_q2[c2++] = code2;
            pm12_d2[d2++] = code2;
        }
    }

    // Ultra-fast path for c == 1 (singles: ~65-75% of U! ZERO while-loops, ZERO sel_eq!)
    int u_c1 = pm12_bhead[1];
    if (1 >= HMIN && h < HMAX) {
        for (; u_c1 >= 0 && h < HMAX; u_c1 = pm12_bnext[u_c1]) {
            const int n0 = pm12_head[u_c1];
            v_hexp = v_i32_sel_eq_i32_b(ilanes, h, pm12_exp[u_c1], v_hexp);
            v_hcnt = v_i32_sel_eq_i32_b(ilanes, h, 1,              v_hcnt);
            int5 mc = {0, h, 0, 0, 0};
            v_i32_st_tnsr(mc, h_tok,  (int64)pm12_tok[n0]);
            v_i32_st_tnsr(mc, h_slot, (int64)pm12_slot[n0]);
            ++h;
        }
    }
    #pragma loop_unroll(1)
    for (; u_c1 >= 0; u_c1 = pm12_bnext[u_c1]) {
        const int n0 = pm12_head[u_c1];
        const int cur_u = lu++;
        pm12_uexp[cur_u] = pm12_exp[u_c1];
        int5 tc = {0, cur_u, 0, 0, 0};
        v_i32_st_tnsr(tc, u_tok,  (int64)pm12_tok[n0]);
        v_i32_st_tnsr(tc, u_slot, (int64)pm12_slot[n0]);
        const int code1 = cur_u << u_sh;
        pm12_q1[c1++] = code1;
        pm12_d1[d1++] = code1;
    }

    if (HMAX > 0) {
        int5 hc = {0, 0, 0, 0, 0};
        v_i32_st_tnsr(hc, h_exp, v_hexp);
        v_i32_st_tnsr(hc, h_cnt, v_hcnt);
    }

    int q421 = 0;
    for (int i = 0; i < c4; ++i) pm12_um12[q421++] = pm12_q4[i];
    for (int i = 0; i < c2; ++i) pm12_um12[q421++] = pm12_q2[i];
    for (int i = 0; i < c1; ++i) pm12_um12[q421++] = pm12_q1[i];
    int q21 = 0;
    for (int i = 0; i < d2; ++i) pm12_um21[q21++] = pm12_d2[i];
    for (int i = 0; i < d1; ++i) pm12_um21[q21++] = pm12_d1[i];

    pm12_uexp[MAX_U] = lu;
    pm12_um12[MAX_U] = q421;
    pm12_um21[MAX_U] = q21;

    // 2-way interleaved independent accumulators -> hides 4-cycle VPU latency!
    const int n_tot = MAX_U + 1;
    for (int base = 0; base < n_tot; base += 64) {
        int lim = n_tot - base;
        if (lim > 64) lim = 64;
        int64 ve0 = 0, ve1 = 0, vm0 = 0, vm1 = 0, vd0 = 0, vd1 = 0;
        int i = 0;
        #pragma loop_unroll(1)
        for (; i + 1 < lim; i += 2) {
            ve0 = v_i32_sel_eq_i32_b(ilanes, i,     pm12_uexp[base + i],     ve0);
            ve1 = v_i32_sel_eq_i32_b(ilanes, i + 1, pm12_uexp[base + i + 1], ve1);
            vm0 = v_i32_sel_eq_i32_b(ilanes, i,     pm12_um12[base + i],     vm0);
            vm1 = v_i32_sel_eq_i32_b(ilanes, i + 1, pm12_um12[base + i + 1], vm1);
            vd0 = v_i32_sel_eq_i32_b(ilanes, i,     pm12_um21[base + i],     vd0);
            vd1 = v_i32_sel_eq_i32_b(ilanes, i + 1, pm12_um21[base + i + 1], vd1);
        }
        if (i < lim) {
            ve0 = v_i32_sel_eq_i32_b(ilanes, i, pm12_uexp[base + i], ve0);
            vm0 = v_i32_sel_eq_i32_b(ilanes, i, pm12_um12[base + i], vm0);
            vd0 = v_i32_sel_eq_i32_b(ilanes, i, pm12_um21[base + i], vd0);
        }
        int5 oc = {base, 0, 0, 0, 0};
        v_i32_st_tnsr(oc, u_exp, ve0 | ve1);
        v_i32_st_tnsr(oc, u_m12, vm0 | vm1);
        v_i32_st_tnsr(oc, u_m21, vd0 | vd1);
    }
}
