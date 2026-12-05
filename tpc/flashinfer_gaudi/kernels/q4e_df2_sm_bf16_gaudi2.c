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
#include "norm_math_gaudi2.h"
#include "ink_math_gaudi2.h"

static inline float64 df2_max64(float64 x) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x80, 0, x), v_f32_shuffle_b(x, (uchar256)0x81, 0, x));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x82, 0, x), v_f32_shuffle_b(x, (uchar256)0x83, 0, x));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x84, 0, x), v_f32_shuffle_b(x, (uchar256)0x85, 0, x));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(x, (uchar256)0x86, 0, x), v_f32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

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

    int5 lc = {0, 0, 0, 0, 0};
    int valid_ctx = s_i32_ld_g((__global__ int*)gen_addr(lc, ctx_len));
    if (valid_ctx > S_ctx) valid_ctx = S_ctx;
    if (valid_ctx < 0) valid_ctx = 0;

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int kv = idx / R;
        const int r  = idx - kv * R;

        // 1. Inline Q @ K_blk^T (B <= 16 block keys)
        int5 qc = {0, r, kv, 0, 0};
        const float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, q_in));
        float64 vmax = -1.0e30f;
        for (int j = 0; j < B; ++j) {
            int5 kc = {0, j, kv, 0, 0};
            const float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, k_blk));
            const float64 dot = v_f32_mac_b(qf.v1, kf.v1, qf.v2 * kf.v2);
            const float64 s = row_sum(dot) * scale;
            df2_sb[j] = s;
            vmax = v_f32_max_b(vmax, s);
        }

        // 2. Context scores max
        if (valid_ctx > 0) {
            for (int i = 0; i < nvec; ++i) {
                const int s0 = i << 7;
                int5 sc = {s0, r, kv, 0, 0};
                const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sc_ctx));
                const float64 ve = v_f32_sel_less_i32_b(ev_base + s0, valid_ctx, f.v1 * scale, -1.0e30f);
                const float64 vo = v_f32_sel_less_i32_b(od_base + s0, valid_ctx, f.v2 * scale, -1.0e30f);
                df2_ev[i] = ve;
                df2_od[i] = vo;
                vmax = v_f32_max_b(vmax, v_f32_max_b(ve, vo));
            }
            vmax = df2_max64(vmax);
        }

        // 3. Joint exp & sum
        float64 esum = 0.0f;
        if (valid_ctx > 0) {
            for (int i = 0; i < nvec; ++i) {
                const float64 ee = ink_exp(df2_ev[i] - vmax);
                const float64 eo = ink_exp(df2_od[i] - vmax);
                df2_ev[i] = ee;
                df2_od[i] = eo;
                esum = esum + ee + eo;
            }
            esum = row_sum(esum);
        }
        for (int j = 0; j < B; ++j) {
            const float64 e = ink_exp(df2_sb[j] - vmax);
            df2_eb[j] = e;
            esum = esum + e;
        }
        const float64 inv_sum = ink_recip(esum);

        // 4. Write pr_ctx (0 if valid_ctx == 0)
        for (int i = 0; i < nvec; ++i) {
            int5 pc = {i << 7, r, kv, 0, 0};
            if (valid_ctx > 0) {
                float64_pair_t p;
                p.v1 = df2_ev[i] * inv_sum;
                p.v2 = df2_od[i] * inv_sum;
                v_bf16_st_tnsr(pc, pr_ctx, v_convert_f32_to_bf16_all_b(p));
            } else {
                v_bf16_st_tnsr(pc, pr_ctx, (bfloat128)0);
            }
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
        float64_pair_t ob;
        ob.v1 = oe;
        ob.v2 = oo;
        v_bf16_st_tnsr(qc, o_blk, v_convert_f32_to_bf16_all_b(ob));
    }
}
