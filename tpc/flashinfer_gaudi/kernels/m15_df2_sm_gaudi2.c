// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 fused non-causal block attention softmax + inline block self-attention (LUT-free, Direct safe):
// For each (kv in 0..7, row = b*4+g in 0..4*B-1):
//   1. Computes sc_blk[j] = dot(q[row, kv], k_blk[j, kv]) * (1/sqrt(128)) for j = 0..B-1 (B <= 8)
//   2. Loads MME context scores sc_ctx[0..S_ctx-1, row, kv], masks >= valid_ctx (from ctx_len[0] clamped to 2048)
//   3. Joint F32 softmax over [0..valid_ctx-1] U [blk 0..B-1]
//   4. Writes pr_ctx bf16 [S_ctx, 4*B, 8] (zero outside valid_ctx) for MME o_ctx = pr_ctx @ v_ctx
//   5. Computes o_blk = sum_{j=0..B-1} bf16(pr_blk[j]) * v_blk[j, kv] and stores o_blk bf16 [128, 4*B, 8]!
// Tensors (dim 0 fastest):
//   sc_ctx  bf16 [S_ctx, 4*B, 8]   (S_ctx in {128, 256, 512, 1024, 2048})
//   q_in    bf16 [128, 4*B, 8]
//   k_blk   bf16 [128, B, 8]
//   v_blk   bf16 [128, B, 8]
//   ctx_len i32  [1]               (number of valid context tokens in ring; clamped to <= 2048)
//   pr_ctx  bf16 [S_ctx, 4*B, 8]
//   o_blk   bf16 [128, 4*B, 8]
// Index space: [8, 4*B] (split dim 1 across 24 TPCs? Even better: [8 * 4 * B] flat -> 256 items across 24 TPCs!).
// Wait: [4*B, 8] split dim 0 or flat [32*B]: flat [8 * 4 * B] keeps KV head in outer loop? Better: [8, 4*B] split dim 1
// gives 24 TPCs x 8 kv heads when 4*B=32! Actually flat [32*B] with r = idx % (4*B), kv = idx / (4*B) balances 256/24!
#include "m15_math_gaudi2.h"

__local__ float64 df2_ev[16];  // up to 16 * 128 = 2048
__local__ float64 df2_od[16];
__local__ float64 df2_sb[16];  // up to B = 16 block keys
__local__ float64 df2_eb[16];

void main(tensor sc_ctx, tensor q_in, tensor k_blk, tensor v_blk, tensor ctx_len, tensor pr_ctx, tensor o_blk)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S_ctx = get_dim_size(sc_ctx, 0);
    const int nvec = S_ctx >> 7;
    const int R = get_dim_size(sc_ctx, 1);   // 4 * B
    const int B = get_dim_size(k_blk, 1);    // 4, 8, or 16
    const int64 ev_base = ((int64)read_lane_id_4b_b()) << 1;
    const int64 od_base = ev_base + 1;
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
    const float64 log2e = (float64)1.4426950408889634f;

    int5 lc = {0, 0, 0, 0, 0};
    int valid_ctx = s_i32_ld_g((__global__ int*)gen_addr(lc, ctx_len));
    if (valid_ctx > S_ctx) valid_ctx = S_ctx;
    if (valid_ctx < 0) valid_ctx = 0;

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int kv = idx / R;
        const int r  = idx - kv * R;

        // 1. Inline Q @ K_blk^T (B <= 16 block keys)
        int5 qc = {0, r, kv, 0, 0};
        const float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, q_in, SW_L0CS));
        float64 vmax = -1.0e30f;
        for (int j = 0; j < B; ++j) {
            int5 kc = {0, j, kv, 0, 0};
            const float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, k_blk));
            const float64 dot = v_f32_mac_b(qf.v1, kf.v1, qf.v2 * kf.v2);
            const float64 s = m5_r_sum64(dot) * scale;
            df2_sb[j] = s;
            vmax = v_f32_max_b(vmax, s);
        }

        // 2. Context scores max (4-way unrolled)
        if (valid_ctx > 0) {
            int i = 0;
            float64 mx0 = vmax, mx1 = (float64)(-1.0e30f);
            for (; i + 3 < nvec; i += 4) {
                const int s0 = i << 7;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){s0 + 0,   r, kv, 0, 0}, sc_ctx, SW_L0CS));
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){s0 + 128, r, kv, 0, 0}, sc_ctx, SW_L0CS));
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){s0 + 256, r, kv, 0, 0}, sc_ctx, SW_L0CS));
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){s0 + 384, r, kv, 0, 0}, sc_ctx, SW_L0CS));
                const float64 v0e = v_f32_sel_less_i32_b(ev_base + s0 + 0,   valid_ctx, f0.v1 * scale, -1.0e30f);
                const float64 v0o = v_f32_sel_less_i32_b(od_base + s0 + 0,   valid_ctx, f0.v2 * scale, -1.0e30f);
                const float64 v1e = v_f32_sel_less_i32_b(ev_base + s0 + 128, valid_ctx, f1.v1 * scale, -1.0e30f);
                const float64 v1o = v_f32_sel_less_i32_b(od_base + s0 + 128, valid_ctx, f1.v2 * scale, -1.0e30f);
                const float64 v2e = v_f32_sel_less_i32_b(ev_base + s0 + 256, valid_ctx, f2.v1 * scale, -1.0e30f);
                const float64 v2o = v_f32_sel_less_i32_b(od_base + s0 + 256, valid_ctx, f2.v2 * scale, -1.0e30f);
                const float64 v3e = v_f32_sel_less_i32_b(ev_base + s0 + 384, valid_ctx, f3.v1 * scale, -1.0e30f);
                const float64 v3o = v_f32_sel_less_i32_b(od_base + s0 + 384, valid_ctx, f3.v2 * scale, -1.0e30f);
                df2_ev[i + 0] = v0e; df2_od[i + 0] = v0o;
                df2_ev[i + 1] = v1e; df2_od[i + 1] = v1o;
                df2_ev[i + 2] = v2e; df2_od[i + 2] = v2o;
                df2_ev[i + 3] = v3e; df2_od[i + 3] = v3o;
                mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_max_b(v0e, v0o), v_f32_max_b(v1e, v1o)));
                mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_max_b(v2e, v2o), v_f32_max_b(v3e, v3o)));
            }
            for (; i < nvec; ++i) {
                const int s0 = i << 7;
                const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){s0, r, kv, 0, 0}, sc_ctx, SW_L0CS));
                const float64 ve = v_f32_sel_less_i32_b(ev_base + s0, valid_ctx, f.v1 * scale, -1.0e30f);
                const float64 vo = v_f32_sel_less_i32_b(od_base + s0, valid_ctx, f.v2 * scale, -1.0e30f);
                df2_ev[i] = ve; df2_od[i] = vo;
                mx0 = v_f32_max_b(mx0, v_f32_max_b(ve, vo));
            }
            vmax = m5_r_max64(v_f32_max_b(mx0, mx1));
        }

        // 3. Joint fast branchless exp2 & sum (4-way unrolled)
        const float64 neg_m_log2e = -(vmax * log2e);
        float64 esum = 0.0f;
        if (valid_ctx > 0) {
            float64 p0 = 0.0f, p1 = 0.0f;
            int i = 0;
            for (; i + 3 < nvec; i += 4) {
                const float64 e0e = m15_exp2_le0_64(v_f32_mac_b(df2_ev[i + 0], log2e, neg_m_log2e));
                const float64 e0o = m15_exp2_le0_64(v_f32_mac_b(df2_od[i + 0], log2e, neg_m_log2e));
                const float64 e1e = m15_exp2_le0_64(v_f32_mac_b(df2_ev[i + 1], log2e, neg_m_log2e));
                const float64 e1o = m15_exp2_le0_64(v_f32_mac_b(df2_od[i + 1], log2e, neg_m_log2e));
                const float64 e2e = m15_exp2_le0_64(v_f32_mac_b(df2_ev[i + 2], log2e, neg_m_log2e));
                const float64 e2o = m15_exp2_le0_64(v_f32_mac_b(df2_od[i + 2], log2e, neg_m_log2e));
                const float64 e3e = m15_exp2_le0_64(v_f32_mac_b(df2_ev[i + 3], log2e, neg_m_log2e));
                const float64 e3o = m15_exp2_le0_64(v_f32_mac_b(df2_od[i + 3], log2e, neg_m_log2e));
                df2_ev[i + 0] = e0e; df2_od[i + 0] = e0o;
                df2_ev[i + 1] = e1e; df2_od[i + 1] = e1o;
                df2_ev[i + 2] = e2e; df2_od[i + 2] = e2o;
                df2_ev[i + 3] = e3e; df2_od[i + 3] = e3o;
                p0 += (e0e + e0o) + (e1e + e1o);
                p1 += (e2e + e2o) + (e3e + e3o);
            }
            for (; i < nvec; ++i) {
                const float64 ee = m15_exp2_le0_64(v_f32_mac_b(df2_ev[i], log2e, neg_m_log2e));
                const float64 eo = m15_exp2_le0_64(v_f32_mac_b(df2_od[i], log2e, neg_m_log2e));
                df2_ev[i] = ee; df2_od[i] = eo;
                p0 += ee + eo;
            }
            esum = m5_r_sum64(p0 + p1);
        }
        for (int j = 0; j < B; ++j) {
            const float64 e = m15_exp2_le0_64(v_f32_mac_b(df2_sb[j], log2e, neg_m_log2e));
            df2_eb[j] = e;
            esum = esum + e;
        }
        const float64 inv_sum = m15_recip_fast64(v_f32_max_b(esum, (float64)1.0e-30f));

        // 4. Write pr_ctx (0 if valid_ctx == 0)
        if (valid_ctx > 0) {
            int i = 0;
            for (; i + 3 < nvec; i += 4) {
                const float64_pair_t p0 = {df2_ev[i + 0] * inv_sum, df2_od[i + 0] * inv_sum};
                const float64_pair_t p1 = {df2_ev[i + 1] * inv_sum, df2_od[i + 1] * inv_sum};
                const float64_pair_t p2 = {df2_ev[i + 2] * inv_sum, df2_od[i + 2] * inv_sum};
                const float64_pair_t p3 = {df2_ev[i + 3] * inv_sum, df2_od[i + 3] * inv_sum};
                v_bf16_st_tnsr((int5){(i + 0) << 7, r, kv, 0, 0}, pr_ctx, v_convert_f32_to_bf16_all_b(p0));
                v_bf16_st_tnsr((int5){(i + 1) << 7, r, kv, 0, 0}, pr_ctx, v_convert_f32_to_bf16_all_b(p1));
                v_bf16_st_tnsr((int5){(i + 2) << 7, r, kv, 0, 0}, pr_ctx, v_convert_f32_to_bf16_all_b(p2));
                v_bf16_st_tnsr((int5){(i + 3) << 7, r, kv, 0, 0}, pr_ctx, v_convert_f32_to_bf16_all_b(p3));
            }
            for (; i < nvec; ++i) {
                const float64_pair_t p0 = {df2_ev[i] * inv_sum, df2_od[i] * inv_sum};
                v_bf16_st_tnsr((int5){i << 7, r, kv, 0, 0}, pr_ctx, v_convert_f32_to_bf16_all_b(p0));
            }
        } else {
            for (int i = 0; i < nvec; ++i) v_bf16_st_tnsr((int5){i << 7, r, kv, 0, 0}, pr_ctx, (bfloat128)0);
        }

        // 5. Inline block PV: o_blk = sum_{j=0..B-1} bf16(pr_blk[j]) * v_blk[j, kv]
        float64 oe = 0.0f, oo = 0.0f;
        for (int j = 0; j < B; ++j) {
            float64_pair_t pp;
            pp.v1 = df2_eb[j] * inv_sum;
            pp.v2 = pp.v1;
            const float64 pb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(pp)).v1;
            int5 vc = {0, j, kv, 0, 0};
            const float64_pair_t vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(vc, v_blk));
            oe = v_f32_mac_b(pb, vf.v1, oe);
            oo = v_f32_mac_b(pb, vf.v2, oo);
        }
        float64_pair_t ob = {oe, oo};
        v_bf16_st_tnsr(qc, o_blk, v_convert_f32_to_bf16_all_b(ob));
    }
}
