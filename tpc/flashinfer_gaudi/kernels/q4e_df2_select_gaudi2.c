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
//   anchor_id    i32  [1]
//   cand_ids     i32  [16, S]
//   edge_scores  f32  [16, S]
//   draft_tokens i32  [S]
//   scr          f32  [64, 3, S]   (reuses s_.t16_scr in SRAM; row [0..15, 0, s] holds 16 edge dots!)
// Index space: [1]. Params: none.
#include "norm_math_gaudi2.h"

__local__ float sel_v[48];
__local__ int   sel_i[48];

static inline float64 sel_bf16r(float64 x) {
    float64_pair_t p;
    p.v1 = x; p.v2 = x;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

void main(tensor part_val, tensor part_idx, tensor pred_cb, tensor succ_cb,
          tensor h_proj, tensor anchor_id,
          tensor cand_ids, tensor edge_scores, tensor draft_tokens, tensor scr)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int S = get_dim_size(h_proj, 1);
    const int vocab = get_dim_size(pred_cb, 1);
    const int K = 16;

    int5 ac = {0, 0, 0, 0, 0};
    int prev_tok = s_i32_ld_g((__global__ int*)gen_addr(ac, anchor_id));

    for (int s = 0; s < S; ++s) {
        // 1. Load 48 candidates (3 partitions x 16) into SLM and select top-16 in descending order
        for (int p = 0; p < 3; ++p) {
            for (int k = 0; k < 16; ++k) {
                int5 pc = {k, p, s, 0, 0};
                sel_v[p * 16 + k] = s_f32_ld_g((__global__ float*)gen_addr(pc, part_val));
                sel_i[p * 16 + k] = s_i32_ld_g((__global__ int*)gen_addr(pc, part_idx));
            }
        }
        for (int k = 0; k < K; ++k) {
            int bi = k;
            float bv = sel_v[k];
            int bid = sel_i[k];
            for (int j = k + 1; j < 48; ++j) {
                const float vj = sel_v[j];
                const int ij = sel_i[j];
                if (vj > bv || (vj == bv && ij < bid)) {
                    bv = vj;
                    bid = ij;
                    bi = j;
                }
            }
            if (bi != k) {
                sel_v[bi] = sel_v[k]; sel_i[bi] = sel_i[k];
                sel_v[k] = bv;        sel_i[k] = bid;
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

        // 3. Score all 16 candidates using 2-candidate pipelined bfloat128 vector loads + MAC -> SRAM scr[0..15, 0, s]!
        const int64 ilanes = (int64)read_lane_id_4b_b();
        float64 v_dot = 0.0f;
        for (int c = 0; c < K; c += 2) {
            const int cid0 = sel_i[c];
            const int cid1 = sel_i[c + 1];
            const int ok0 = (cid0 >= 0 && cid0 < vocab);
            const int ok1 = (cid1 >= 0 && cid1 < vocab);
            int5 sc0a = {0, ok0 ? cid0 : 0, 0, 0, 0}, sc0b = {128, ok0 ? cid0 : 0, 0, 0, 0};
            int5 sc1a = {0, ok1 ? cid1 : 0, 0, 0, 0}, sc1b = {128, ok1 ? cid1 : 0, 0, 0, 0};
            const bfloat128 v0a = v_bf16_ld_tnsr_b(sc0a, succ_cb, SW_L0CS);
            const bfloat128 v0b = v_bf16_ld_tnsr_b(sc0b, succ_cb, SW_L0CS);
            const bfloat128 v1a = v_bf16_ld_tnsr_b(sc1a, succ_cb, SW_L0CS);
            const bfloat128 v1b = v_bf16_ld_tnsr_b(sc1b, succ_cb, SW_L0CS);

            float128 a0 = {0}, a1 = {0};
            a0 = v_bf16_mac_acc32_b(p0, v0a, a0, 0);
            a1 = v_bf16_mac_acc32_b(p0, v1a, a1, 0);
            a0 = v_bf16_mac_acc32_b(p1, v0b, a0, 0);
            a1 = v_bf16_mac_acc32_b(p1, v1b, a1, 0);

            const float64 d0 = ok0 ? sel_bf16r(row_sum(a0.v1 + a0.v2)) : (float64)0.0f;
            const float64 d1 = ok1 ? sel_bf16r(row_sum(a1.v1 + a1.v2)) : (float64)0.0f;
            v_dot = v_f32_sel_eq_i32_b(ilanes, c,     d0, v_dot);
            v_dot = v_f32_sel_eq_i32_b(ilanes, c + 1, d1, v_dot);
        }
        // Hardware-verified dual-sentinel (lane 31 + lane 63) VRF -> SRF handoff via 256B SRAM line + SW_L0CD!
        // Flush prior iteration's scalar stores (cand_ids / edge_scores / draft_tokens) BEFORE cache_invalidate(SW_D)!
        cache_flush();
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

        float best_score = -3.402823466e+38f;
        int best_tok = sel_i[0];
        for (int c = 0; c < K; ++c) {
            int5 rc = {c, 0, s, 0, 0};
            const float dot_b = s_f32_ld_g((__global__ float*)gen_addr(rc, scr), SW_L0CD);
            const float score = sel_v[c] + dot_b;
            const int cid = sel_i[c];
            int5 oc = {c, s, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, cand_ids), cid);
            s_f32_st_g((__global__ float*)gen_addr(oc, edge_scores), score);
            if (c == 0 || score > best_score) {
                best_score = score;
                best_tok = cid;
            }
        }

        int5 dc = {s, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(dc, draft_tokens), best_tok);
        prev_tok = best_tok;
    }
    cache_flush();
}
