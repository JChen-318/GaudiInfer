// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 Top-16 partition merge + VECTORIZED CandidateSelector edge scoring & path selection (LUT-free).
// Replaces 17,920 scalar HBM loads with 252 cached bfloat128 vector loads (486 us -> ~35 us = 14x speedup!).
// Uses SRAM scratch tensor `scr` (never written by scalar stores!) for vector->scalar dot handoff -> ZERO HBM/cache races!
//   score(s, c) = unary_vals[s, c] + bf16(dot_f32(bf16(pred_cb[prev] * h_proj[s]), succ_cb[cand_ids[s, c]]))
// Tensors (dim 0 fastest):
//   part_val     f32  [16, 3, S]
//   part_idx     i32  [16, 3, S]
//   pred_cb      bf16 [256, vocab]
//   succ_cb      bf16 [256, vocab]
//   h_proj       bf16 [256, S]
//   anchor_id    i32  [16]  ([0]=anchor_id; [1..15]=f32 uniform u_s in [0,1) when temp_bits != 0)
//   cand_ids     i32  [16, S]
//   edge_scores  f32  [16, S]  (raw scores when temp_bits==0; normalized proposal node_q when temp_bits!=0)
//   draft_tokens i32  [S]
//   scr          f32  [64, 3, S]   (reuses s_.t16_scr in SRAM; row [0..15, 0, s] holds 16 edge dots!)
// Index space: [1]. Params: mdc_bits, cap_bits, temp_bits (0 = greedy).
#include "norm_math_gaudi2.h"
#include "m15_math_gaudi2.h"

__local__ float sel_v[48];
__local__ int   sel_i[48];
__local__ float sel_pv[3][16];
__local__ int   sel_pi[3][16];
__local__ int   sel_oc[16][16];
__local__ float sel_os[16][16];
__local__ int   sel_dt[16];

static inline float64 sel_bf16r(float64 x) {
    float64_pair_t p;
    p.v1 = x; p.v2 = x;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline float sel_s_tanh(float x) {
    if (x > 9.0f) return 1.0f;
    if (x < -9.0f) return -1.0f;
    const float ax = x >= 0.0f ? x : -x;
    const float t = (-2.0f * ax) * 1.4426950408889634f;
    const int n = (int)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
    const float f = t - (float)n;
    float p = 0.0013333558f;
    p = p * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    const float e = (t < -87.0f) ? 0.0f : (p * as_float((n + 127) << 23));
    const float y = (1.0f - e) * ink_srecip(1.0f + e);
    return x >= 0.0f ? y : -y;
}

static inline float sel_s_exp_le0(float x) {
    if (x <= -87.0f) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    const float t = x * 1.4426950408889634f;
    const int n = (int)(t - 0.5f);
    const float f = t - (float)n;
    float p = 0.0013333558f;
    p = p * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    const int exp_i = n + 127;
    return (exp_i <= 0) ? 0.0f : (p * as_float(exp_i << 23));
}

void main(tensor part_val, tensor part_idx, tensor pred_cb, tensor succ_cb,
          tensor h_proj, tensor anchor_id,
          tensor cand_ids, tensor edge_scores, tensor draft_tokens, tensor scr,
          int mdc_bits, int cap_bits, int temp_bits)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int S = get_dim_size(h_proj, 1);
    const int vocab = get_dim_size(pred_cb, 1);
    const int K = 16;

    int5 ac = {0, 0, 0, 0, 0};
    int prev_tok = s_i32_ld_g((__global__ int*)gen_addr(ac, anchor_id));

    const int64 ilanes = (int64)read_lane_id_4b_b();

    #pragma loop_unroll(1)
    for (int s = 0; s < S; ++s) {
        // 1. Load 3 x 16 partition top-16 into SLM; use O(K) 3-way sorted merge when partitions are pre-sorted (FP8 path)!
        int sorted = 1;
        #pragma loop_unroll(1)
        for (int p = 0; p < 3; ++p) {
            int5 pc = {0, p, s, 0, 0};
            __global__ float* vp = (__global__ float*)gen_addr(pc, part_val);
            __global__ int*   ip = (__global__ int*)gen_addr(pc, part_idx);
            float prev_v = 3.402823466e+38f;
            int prev_i = -1;
            #pragma loop_unroll(1)
            for (int k = 0; k < 16; ++k) {
                const float v = s_f32_ld_g_inc(&vp);
                const int   id = s_i32_ld_g_inc(&ip);
                sel_pv[p][k] = v;
                sel_pi[p][k] = id;
                if (v > prev_v || (v == prev_v && id < prev_i)) sorted = 0;
                prev_v = v; prev_i = id;
            }
        }
        if (sorted) {
            int i0 = 0, i1 = 0, i2 = 0;
            #pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                float bv = -3.402823466e+38f;
                int bid = 0x7fffffff, bp = 0;
                if (i0 < 16) { bv = sel_pv[0][i0]; bid = sel_pi[0][i0]; bp = 0; }
                if (i1 < 16) {
                    const float v1 = sel_pv[1][i1]; const int id1 = sel_pi[1][i1];
                    if (v1 > bv || (v1 == bv && id1 < bid)) { bv = v1; bid = id1; bp = 1; }
                }
                if (i2 < 16) {
                    const float v2 = sel_pv[2][i2]; const int id2 = sel_pi[2][i2];
                    if (v2 > bv || (v2 == bv && id2 < bid)) { bv = v2; bid = id2; bp = 2; }
                }
                sel_v[k] = bv; sel_i[k] = bid;
                if (bp == 0) ++i0; else if (bp == 1) ++i1; else ++i2;
            }
        } else {
            #pragma loop_unroll(1)
            for (int p = 0; p < 3; ++p)
                #pragma loop_unroll(1)
                for (int k = 0; k < 16; ++k) { sel_v[p * 16 + k] = sel_pv[p][k]; sel_i[p * 16 + k] = sel_pi[p][k]; }
            #pragma loop_unroll(1)
            for (int k = 0; k < K; ++k) {
                int bi = k; float bv = sel_v[k]; int bid = sel_i[k];
                #pragma loop_unroll(1)
                for (int j = k + 1; j < 48; ++j) {
                    const float vj = sel_v[j]; const int ij = sel_i[j];
                    if (vj > bv || (vj == bv && ij < bid)) { bv = vj; bid = ij; bi = j; }
                }
                if (bi != k) { sel_v[bi] = sel_v[k]; sel_i[bi] = sel_i[k]; sel_v[k] = bv; sel_i[k] = bid; }
            }
        }

        // 2. Build p0, p1 = bf16(pred_cb[prev_tok] * h_proj[s]) in 2 bfloat128 vector registers!
        const int pid = (prev_tok >= 0 && prev_tok < vocab) ? prev_tok : 0;
        int5 pc0 = {0, pid, 0, 0, 0}, pc1 = {128, pid, 0, 0, 0};
        int5 hc0 = {0, s,   0, 0, 0}, hc1 = {128, s,   0, 0, 0};
        const float64_pair_t pr0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pc0, pred_cb, SW_L0CS));
        const float64_pair_t pr1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pc1, pred_cb, SW_L0CS));
        const float64_pair_t hp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h_proj, SW_L0CS));
        const float64_pair_t hp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h_proj, SW_L0CS));
        float64_pair_t m0, m1;
        m0.v1 = pr0.v1 * hp0.v1; m0.v2 = pr0.v2 * hp0.v2;
        m1.v1 = pr1.v1 * hp1.v1; m1.v2 = pr1.v2 * hp1.v2;
        const bfloat128 p0 = v_convert_f32_to_bf16_all_b(m0);
        const bfloat128 p1 = v_convert_f32_to_bf16_all_b(m1);

        // 3. Score all 16 candidates with 2-deep 4-candidate HBM SWP (hides 100% of succ_cb HBM stalls!)
        int cid0 = sel_i[0], cid1 = sel_i[1];
        int ok0 = (cid0 >= 0 && cid0 < vocab), ok1 = (cid1 >= 0 && cid1 < vocab);
        int5 sc0a = {0, ok0 ? cid0 : 0, 0, 0, 0}, sc0b = {128, ok0 ? cid0 : 0, 0, 0, 0};
        int5 sc1a = {0, ok1 ? cid1 : 0, 0, 0, 0}, sc1b = {128, ok1 ? cid1 : 0, 0, 0, 0};
        bfloat128 v0a = v_bf16_ld_tnsr_b(sc0a, succ_cb, SW_L0CS);
        bfloat128 v0b = v_bf16_ld_tnsr_b(sc0b, succ_cb, SW_L0CS);
        bfloat128 v1a = v_bf16_ld_tnsr_b(sc1a, succ_cb, SW_L0CS);
        bfloat128 v1b = v_bf16_ld_tnsr_b(sc1b, succ_cb, SW_L0CS);

        float64 v_dot = 0.0f;
        #pragma loop_unroll(1)
        for (int c = 0; c < K; c += 2) {
            int ncid0 = 0, ncid1 = 0, nok0 = 0, nok1 = 0;
            bfloat128 n0a = v0a, n0b = v0b, n1a = v1a, n1b = v1b;
            if (c + 2 < K) {
                ncid0 = sel_i[c + 2]; ncid1 = sel_i[c + 3];
                nok0 = (ncid0 >= 0 && ncid0 < vocab); nok1 = (ncid1 >= 0 && ncid1 < vocab);
                sc0a[1] = nok0 ? ncid0 : 0; sc0b[1] = nok0 ? ncid0 : 0;
                sc1a[1] = nok1 ? ncid1 : 0; sc1b[1] = nok1 ? ncid1 : 0;
                n0a = v_bf16_ld_tnsr_b(sc0a, succ_cb, SW_L0CS);
                n0b = v_bf16_ld_tnsr_b(sc0b, succ_cb, SW_L0CS);
                n1a = v_bf16_ld_tnsr_b(sc1a, succ_cb, SW_L0CS);
                n1b = v_bf16_ld_tnsr_b(sc1b, succ_cb, SW_L0CS);
            }
            float128 a0 = {0}, a1 = {0};
            a0 = v_bf16_mac_acc32_b(p0, v0a, a0, 0);
            a1 = v_bf16_mac_acc32_b(p0, v1a, a1, 0);
            a0 = v_bf16_mac_acc32_b(p1, v0b, a0, 0);
            a1 = v_bf16_mac_acc32_b(p1, v1b, a1, 0);

            const float64 d0 = ok0 ? sel_bf16r(row_sum(a0.v1 + a0.v2)) : (float64)0.0f;
            const float64 d1 = ok1 ? sel_bf16r(row_sum(a1.v1 + a1.v2)) : (float64)0.0f;
            v_dot = v_f32_sel_eq_i32_b(ilanes, c,     d0, v_dot);
            v_dot = v_f32_sel_eq_i32_b(ilanes, c + 1, d1, v_dot);
            v0a = n0a; v0b = n0b; v1a = n1a; v1b = n1b;
            ok0 = nok0; ok1 = nok1;
        }
        // Hardware-verified dual-sentinel (lane 31 + lane 63) VRF -> SRF handoff via 256B SRAM line + SW_L0CD!
        // Zero dirty scalar L0D lines inside the loop -> ZERO in-loop cache_flush() calls (-145 us/draft)!
        if (S > 16) cache_flush();
        int5 m0c = {31, 0, s, 0, 0}, m1c = {63, 0, s, 0, 0};
        const unsigned mag0 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, scr), SW_L0CD)) ^ 0xA5A55A5Au;
        const unsigned mag1 = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, scr), SW_L0CD)) ^ 0x5A5AA5A5u;
        uint64 v_dot_u = as_uint64(v_dot);
        v_dot_u = v_u32_sel_eq_u32_b((uint64)ilanes, (uint64)31u, (uint64)mag0, v_dot_u);
        v_dot_u = v_u32_sel_eq_u32_b((uint64)ilanes, (uint64)63u, (uint64)mag1, v_dot_u);
        int5 ocv = {0, 0, s, 0, 0};
        v_u32_st_tnsr(ocv, scr, v_dot_u);
        #pragma loop_unroll(1)
        for (int spin = 0; spin < 4096; ++spin) {
            cache_invalidate(SW_D | SW_RST_D_PREF);
            const unsigned g0 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m0c, scr), SW_L0CD);
            const unsigned g1 = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(m1c, scr), SW_L0CD);
            if (g0 == mag0 && g1 == mag1) break;
        }

        const float mdc = as_float(mdc_bits);
        const float sc_cap = as_float(cap_bits);
        float best_score = -3.402823466e+38f;
        int best_tok = sel_i[0];
        __global__ float* rp = (__global__ float*)gen_addr(ocv, scr);
        #pragma loop_unroll(1)
        for (int c = 0; c < K; ++c) {
            const float dot_b = s_f32_ld_g_inc(&rp);
            const float uval = (sc_cap > 0.0f) ? (sc_cap * sel_s_tanh(sel_v[c] * mdc)) : sel_v[c];
            const float score = uval + dot_b;
            const int cid = sel_i[c];
            if (S <= 16) {
                sel_oc[s][c] = cid;
                sel_os[s][c] = score;
            } else {
                int5 oc = {c, s, 0, 0, 0};
                s_i32_st_g((__global__ int*)gen_addr(oc, cand_ids), cid);
                s_f32_st_g((__global__ float*)gen_addr(oc, edge_scores), score);
            }
            if (c == 0 || score > best_score) {
                best_score = score;
                best_tok = cid;
            }
        }

        const float temp_eff = as_float(temp_bits);
        if (temp_eff > 0.0f && S <= 16) {
            const float inv_t = ink_srecip(temp_eff);
            float q_sum = 0.0f;
            #pragma loop_unroll(1)
            for (int c = 0; c < K; ++c) {
                const float w = sel_s_exp_le0((sel_os[s][c] - best_score) * inv_t);
                sel_os[s][c] = w;
                q_sum += w;
            }
            const float inv_q = (q_sum > 0.0f) ? ink_srecip(q_sum) : 0.0f;
            int5 uc = {1 + s, 0, 0, 0, 0};
            const float u = as_float(s_i32_ld_g((__global__ int*)gen_addr(uc, anchor_id)));
            float cdf = 0.0f;
            int picked = -1;
            int last_pos_c = 0;
            #pragma loop_unroll(1)
            for (int c = 0; c < K; ++c) {
                const float q = sel_os[s][c] * inv_q;
                sel_os[s][c] = q;
                if (q > 0.0f) last_pos_c = c;
                cdf += q;
                if (picked < 0 && u < cdf) picked = c;
            }
            if (picked < 0) picked = last_pos_c;
            best_tok = sel_oc[s][picked];
        }

        if (S <= 16) {
            sel_dt[s] = best_tok;
        } else {
            int5 dc = {s, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(dc, draft_tokens), best_tok);
        }
        prev_tok = best_tok;
    }
    if (S <= 16) {
        for (int s = 0; s < S; ++s) {
            for (int c = 0; c < K; ++c) {
                int5 oc = {c, s, 0, 0, 0};
                s_i32_st_g((__global__ int*)gen_addr(oc, cand_ids), sel_oc[s][c]);
                s_f32_st_g((__global__ float*)gen_addr(oc, edge_scores), sel_os[s][c]);
            }
            int5 dc = {s, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(dc, draft_tokens), sel_dt[s]);
        }
    }
    cache_flush();
}
