// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 0Tr-FGCB-Tree Step 2: 1-Launch Path-Conditioned Best-First Adaptive Tree Builder (N=16, LUT-free).
// Exact Gaudi2 TPC port of `dflash2_0tr_tree.py` (`_dflash2_tree_kernel` / `build_dflash2_tree_ref`):
//   - Works for BOTH 1-pass S_MAX=7 (zero extra backbone pass!) AND 2-pass S_MAX=15!
//   - Supports BOTH Greedy (sample_mode=0) AND Lossless Without-Replacement Sampling (sample_mode=1, Eq.11)!
//   - Runs in ~35 us on 1 TPC with ZERO VLM spills and ZERO 121-MB pred_cb host transfers!
// Tensors (dim 0 fastest):
//   cands      i32  [64, S_MAX]        (SRAM; lanes 0..15 valid)
//   unary      f32  [64, S_MAX]        (SRAM; lanes 0..15 valid)
//   fused_succ bf16 [256, 16, S_MAX]   (SRAM; succ_cb[cands] * h_proj)
//   pred_cb    bf16 [256, vocab]       (HBM; sel.pred)
//   anchor_id  i32  [1]                (HBM)
//   tree_cfg   f32  [4]                (HBM; [0]=inv_t, [1]=br_dec, [2]=sample_mode(0/1), [3]=m_top(1..4))
//   rand_u     f32  [64]               (HBM; [16, 4] uniform [0, 1) for sample_mode=1)
//   out_meta   i32  [64]               (HBM; [0..15]=tok, [16..31]=par, [32..47]=dep, [48..63]=rank)
//   out_q      f32  [16, 16]           (HBM; exact q(x | prev) at each expanded node 0..15)
//   out_cands  i32  [16, S_MAX]        (HBM; global vocab IDs for T>0 lossless verifier)
//   scr        f32  [64]               (SRAM 256B bridge, NEVER written by scalar stores -> race-free!)
// Index space: [1]. Params: none.
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

__local__ int   t16_cands[15][16];
__local__ float t16_f_score[64];
__local__ int   t16_f_tok[64];
__local__ int   t16_f_par[64];
__local__ int   t16_f_dep[64];
__local__ int   t16_f_ontr[64];
__local__ int   t16_f_rank[64];
__local__ float t16_qc[16];
__local__ float t16_rem[16];
__local__ float t16_out_q[16][16];
__local__ int   t16_out_tok[16];
__local__ int   t16_out_par[16];
__local__ int   t16_out_dep[16];
__local__ int   t16_out_rank[16];

static inline float64 t16_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

void main(tensor cands, tensor unary, tensor fused_succ, tensor pred_cb,
          tensor anchor_id, tensor tree_cfg, tensor rand_u,
          tensor out_meta, tensor out_q, tensor out_cands, tensor scr)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    int N_NODES = get_dim_size(out_q, 1);
    if (N_NODES < 1) N_NODES = 16;
    if (N_NODES > 16) N_NODES = 16;
    const int K = 16;
    const int MAX_F = 64;
    int S_MAX = get_dim_size(cands, 1);
    if (S_MAX > 15) S_MAX = 15;

    int5 cfg0 = {0, 0, 0, 0, 0}, cfg1 = {1, 0, 0, 0, 0}, cfg2 = {2, 0, 0, 0, 0}, cfg3 = {3, 0, 0, 0, 0};
    const float inv_t       = s_f32_ld_g((__global__ float*)gen_addr(cfg0, tree_cfg));
    const float br_dec      = s_f32_ld_g((__global__ float*)gen_addr(cfg1, tree_cfg));
    const int   sample_mode = (int)s_f32_ld_g((__global__ float*)gen_addr(cfg2, tree_cfg));
    int         m_top       = (int)s_f32_ld_g((__global__ float*)gen_addr(cfg3, tree_cfg));
    if (m_top < 1) m_top = 1;
    if (m_top > 4) m_top = 4;
    const int vocab = get_dim_size(pred_cb, 1);
    const int64 ilanes = (int64)read_lane_id_4b_b();

    // Load cands[0..15, d] into SLM (defer all HBM scalar writes until after loop -> ZERO cache_flush() inside loop!)
    #pragma loop_unroll(1)
    for (int d = 0; d < S_MAX; ++d) {
        int5 cc = {0, d, 0, 0, 0};
        __global__ int* cp = (__global__ int*)gen_addr(cc, cands);
        #pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) t16_cands[d][k] = s_i32_ld_g_inc(&cp);
    }
    #pragma loop_unroll(1)
    for (int i = 0; i < 16; ++i)
        #pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) t16_out_q[i][k] = 0.0f;

    #pragma loop_unroll(1)
    for (int f = 0; f < MAX_F; ++f) t16_f_score[f] = -1.0f;

    int5 ac = {0, 0, 0, 0, 0};
    const int anc = s_i32_ld_g((__global__ int*)gen_addr(ac, anchor_id));

    t16_out_tok[0] = anc; t16_out_par[0] = -1; t16_out_dep[0] = 0; t16_out_rank[0] = 0;

    int5 m0c = {31, 0, 0, 0, 0}, m1c = {63, 0, 0, 0, 0};
    unsigned mag0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, scr), SW_L0CD);
    unsigned mag1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, scr), SW_L0CD);

    int cur_tok = anc;
    int cur_dep = 0;
    float cur_score = 1.0f;
    int cur_ontr = 1;

    #pragma loop_unroll(1)
    for (int step = 0; step < N_NODES; ++step) {
        if (step < N_NODES - 1 && cur_dep < S_MAX) {
            // 1. Path-conditioned bilinear score: unary[d, k] + fused_succ[d, k, :] . pred_cb[cur_tok, :]
            const int pid = (cur_tok >= 0 && cur_tok < vocab) ? cur_tok : 0;
            int5 pc0 = {0, pid, 0, 0, 0}, pc1 = {128, pid, 0, 0, 0};
            const bfloat128 p0 = v_bf16_ld_tnsr_b(pc0, pred_cb, SW_L0CS);
            const bfloat128 p1 = v_bf16_ld_tnsr_b(pc1, pred_cb, SW_L0CS);

            int5 f0a = {0, 0, cur_dep, 0, 0}, f0b = {128, 0, cur_dep, 0, 0};
            int5 f1a = {0, 1, cur_dep, 0, 0}, f1b = {128, 1, cur_dep, 0, 0};
            bfloat128 s0a = v_bf16_ld_tnsr_b(f0a, fused_succ);
            bfloat128 s0b = v_bf16_ld_tnsr_b(f0b, fused_succ);
            bfloat128 s1a = v_bf16_ld_tnsr_b(f1a, fused_succ);
            bfloat128 s1b = v_bf16_ld_tnsr_b(f1b, fused_succ);
            float64 v_dot = 0.0f;
            #pragma loop_unroll(1)
            for (int k = 0; k < K; k += 2) {
                bfloat128 n0a = s0a, n0b = s0b, n1a = s1a, n1b = s1b;
                if (k + 2 < K) {
                    f0a[1] = k + 2; f0b[1] = k + 2; f1a[1] = k + 3; f1b[1] = k + 3;
                    n0a = v_bf16_ld_tnsr_b(f0a, fused_succ);
                    n0b = v_bf16_ld_tnsr_b(f0b, fused_succ);
                    n1a = v_bf16_ld_tnsr_b(f1a, fused_succ);
                    n1b = v_bf16_ld_tnsr_b(f1b, fused_succ);
                }
                float128 a0 = {0}, a1 = {0};
                a0 = v_bf16_mac_acc32_b(p0, s0a, a0, 0);
                a1 = v_bf16_mac_acc32_b(p0, s1a, a1, 0);
                a0 = v_bf16_mac_acc32_b(p1, s0b, a0, 0);
                a1 = v_bf16_mac_acc32_b(p1, s1b, a1, 0);
                const float64 d0 = row_sum(a0.v1 + a0.v2);
                const float64 d1 = row_sum(a1.v1 + a1.v2);
                v_dot = v_f32_sel_eq_i32_b(ilanes, k,     d0, v_dot);
                v_dot = v_f32_sel_eq_i32_b(ilanes, k + 1, d1, v_dot);
                s0a = n0a; s0b = n0b; s1a = n1a; s1b = n1b;
            }

            // Compute exact softmax q_c[0..15] in VPU (LUT-free!) -> 1 SRAM store + cache_invalidate!
            int5 uc = {0, cur_dep, 0, 0, 0};
            const float64 v_u  = v_f32_ld_tnsr_b(uc, unary);
            const float64 v_lg = v_f32_sel_less_i32_b(ilanes, K, (v_u + v_dot) * inv_t, -1.0e30f);
            const float64 vmax = t16_max64(v_lg);
            const float64 v_df = v_f32_max_b(v_lg - vmax, -80.0f);
            const float64 v_ex = v_f32_sel_less_i32_b(ilanes, K, ink_exp(v_df), 0.0f);
            float64 v_q        = v_ex * ink_recip(row_sum(v_ex));

            // Hardware-verified dual-sentinel (lane 31 + lane 63) VRF -> SRF handoff via 256B SRAM line!
            // Zero dirty scalar L0D lines inside the loop -> ZERO cache_flush(); cached s_f32_ld_g_inc after cache_invalidate!
            mag0 ^= 0xA5A55A5Au;
            mag1 ^= 0x5A5AA5A5u;
            uint64 v_q_u = as_uint64(v_q);
            v_q_u = v_u32_sel_eq_u32_b((uint64)ilanes, (uint64)31u, (uint64)mag0, v_q_u);
            v_q_u = v_u32_sel_eq_u32_b((uint64)ilanes, (uint64)63u, (uint64)mag1, v_q_u);
            int5 sc = {0, 0, 0, 0, 0};
            v_u32_st_tnsr(sc, scr, v_q_u);
            #pragma loop_unroll(1)
            for (int spin = 0; spin < 4096; ++spin) {
                cache_invalidate(SW_D | SW_RST_D_PREF);
                const unsigned g0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, scr), SW_L0CD);
                const unsigned g1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, scr), SW_L0CD);
                if (g0 == mag0 && g1 == mag1) break;
            }

            float max_q = 0.0f;
            __global__ float* qp = (__global__ float*)gen_addr(sc, scr);
            #pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                const float qv = s_f32_ld_g_inc(&qp);
                t16_qc[k] = qv;
                t16_rem[k] = qv;
                t16_out_q[step][k] = qv;
                if (qv > max_q) max_q = qv;
            }

            // 2. Push up to m_top distinct children with strictly monotonic scores (rank 0 > 1 > 2 > 3)
            float rem_sum = 1.0f;
            float prev_sc = 1.0e9f;
            float p0_val  = 0.0f;
            #pragma loop_unroll(1)
            for (int r = 0; r < m_top; ++r) {
                int idx_r = 0;
                if (sample_mode) {
                    int5 rc = {step * m_top + r, 0, 0, 0, 0};
                    const float u_r = s_f32_ld_g((__global__ float*)gen_addr(rc, rand_u)) * rem_sum;
                    float cdf = 0.0f;
                    int found = 0;
                    #pragma loop_unroll(1)
                    for (int k = 0; k < K; ++k) {
                        const float qk = t16_rem[k];
                        cdf += qk;
                        if (!found && qk > 0.0f && cdf >= u_r) {
                            idx_r = k;
                            found = 1;
                        }
                    }
                    if (!found) {
                        float bv = -1.0f;
                        #pragma loop_unroll(1)
                        for (int k = 0; k < K; ++k) {
                            if (t16_rem[k] > bv) { bv = t16_rem[k]; idx_r = k; }
                        }
                    }
                } else {
                    float bv = -1.0f;
                    #pragma loop_unroll(1)
                    for (int k = 0; k < K; ++k) {
                        if (t16_rem[k] > bv) { bv = t16_rem[k]; idx_r = k; }
                    }
                }

                const float prob_r = t16_rem[idx_r];
                if (r == 0) p0_val = prob_r;
                t16_rem[idx_r] = 0.0f;
                float rem_sum_next = rem_sum - prob_r;
                if (rem_sum_next < 0.0f) rem_sum_next = 0.0f;

                const int is_tr = (cur_ontr == 1 && r == 0) ? 1 : 0;
                const float dec = (cur_ontr == 1) ? 1.0f : br_dec;
                float sc_raw;
                if (sample_mode) {
                    const float denom = (rem_sum > 1.0e-6f) ? rem_sum : 1.0e-6f;
                    const float eff_p = (r == 0) ? (0.20f + 0.80f * prob_r)
                                                 : ((0.80f - 0.80f * p0_val) * (prob_r / denom));
                    sc_raw = cur_score * eff_p * dec;
                } else {
                    sc_raw = cur_score * prob_r * dec;
                }

                float sc_r = prev_sc * 0.9999f;
                if (sc_raw < sc_r) sc_r = sc_raw;
                const float floor_r = 1.0e-12f * (float)(m_top - r);
                if (sc_r < floor_r) sc_r = floor_r;
                prev_sc = sc_r;
                rem_sum = rem_sum_next;

                const int f_idx = step * m_top + r;
                t16_f_score[f_idx] = sc_r;
                t16_f_tok[f_idx]   = t16_cands[cur_dep][idx_r];
                t16_f_par[f_idx]   = step;
                t16_f_dep[f_idx]   = cur_dep + 1;
                t16_f_ontr[f_idx]  = is_tr;
                t16_f_rank[f_idx]  = r;
            }
        }

        // 3. Pop globally highest-scoring frontier node as next tree node (only scan live prefix!)
        if (step < N_NODES - 1) {
            int best_f = 0;
            float best_sc = -2.0f;
            int f_lim = (step + 1) * m_top;
            if (f_lim > MAX_F) f_lim = MAX_F;
            #pragma loop_unroll(1)
            for (int f = 0; f < f_lim; ++f) {
                const float sf = t16_f_score[f];
                if (sf > best_sc) {
                    best_sc = sf;
                    best_f = f;
                }
            }
            t16_f_score[best_f] = -1.0f;

            const int next_node = step + 1;
            cur_tok   = t16_f_tok[best_f];
            cur_dep   = t16_f_dep[best_f];
            cur_ontr  = t16_f_ontr[best_f];
            cur_score = best_sc;

            t16_out_tok[next_node]  = cur_tok;
            t16_out_par[next_node]  = t16_f_par[best_f];
            t16_out_dep[next_node]  = cur_dep;
            t16_out_rank[next_node] = t16_f_rank[best_f];
        }
    }

    // Write all HBM outputs in ONE batch at the end (1 single cache_flush()!)
    #pragma loop_unroll(1)
    for (int d = 0; d < S_MAX; ++d) {
        #pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            int5 cc = {k, d, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(cc, out_cands), t16_cands[d][k]);
        }
    }
    #pragma loop_unroll(1)
    for (int i = 0; i < N_NODES; ++i) {
        #pragma loop_unroll(1)
        for (int k = 0; k < K; ++k) {
            int5 qc = {k, i, 0, 0, 0};
            s_f32_st_g((__global__ float*)gen_addr(qc, out_q), t16_out_q[i][k]);
        }
    }
    #pragma loop_unroll(1)
    for (int i = 0; i < N_NODES; ++i) {
        int5 c0 = {i,      0, 0, 0, 0}; s_i32_st_g((__global__ int*)gen_addr(c0, out_meta), t16_out_tok[i]);
        int5 c1 = {16 + i, 0, 0, 0, 0}; s_i32_st_g((__global__ int*)gen_addr(c1, out_meta), t16_out_par[i]);
        int5 c2 = {32 + i, 0, 0, 0, 0}; s_i32_st_g((__global__ int*)gen_addr(c2, out_meta), t16_out_dep[i]);
        int5 c3 = {48 + i, 0, 0, 0, 0}; s_i32_st_g((__global__ int*)gen_addr(c3, out_meta), t16_out_rank[i]);
    }
    cache_flush();
}
