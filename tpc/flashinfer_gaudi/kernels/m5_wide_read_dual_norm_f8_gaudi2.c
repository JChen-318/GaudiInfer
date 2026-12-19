// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused Dual Wide-Residual Read + RMSNorm + FP8 Quant + F32 Router Cast!
// Replaces 3 sequential kernels (wide_read_norm_f8[attn], wide_read_norm_f8[sc], bf16_to_f32[xsc])
// and eliminates 1 SOB barrier on all 28 MoE blocks!
//   - For T=1/4 decode/verify (1 wi per core): runs attn & sc in parallel across 2*T TPCs (zero latency regression).
//   - For prefill (consecutive even+odd wi pairs on each core): fuses both branches per token t, reading
//     streams[9216, t] ONCE instead of TWICE (halves HBM read traffic across all 28 MoE layers!), hoists
//     all 6 read-logit sigmoids + butterfly masks outside the loop, and keeps norm weights L0C-cached.
//   - 100% bit-exact!
// Tensors (dim 0 fastest):
//   streams   bf16 [3*H=9216, T]
//   attn_rl   f32  [3]
//   attn_nw   bf16 [H=3072]
//   sc_rl     f32  [3]
//   sc_nw     bf16 [H=3072]
//   x_bf      bf16 [H, T]
//   x_f8      f8   [H, T]
//   x_sc      f32  [1, T]
//   xsc_bf    bf16 [H, T]
//   xsc_f8    f8   [H, T]
//   xsc_sc    f32  [1, T]
//   xsc_f32   f32  [H, T]
// Scalar param (SRF 0): eps (float).
// Index space: [2 * T] (even wi = attn branch, odd wi = sc + f32 branch).
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_wrd_buf_a[24];
__local__ bfloat128 m5_wrd_buf_s[24];

static inline float64 m5_wrd_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, 0);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline float64 m5_wrd_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline void m5_wrd_finish_one(__local__ bfloat128* buf, tensor nw,
                                     tensor out_bf, tensor out_f8, tensor out_sc,
                                     tensor out_f32, int emit_f32, int t, float64 inv_rms,
                                     uchar256 c4, uchar256 c2, uchar256 c1)
{
    const int NB = 24, NP = 12;
    bfloat128 mx = (bfloat128)(bf16)0.0f;
    #pragma loop_unroll(1)
    for (int b = 0; b < NB; ++b) {
        const int d = b << 7;
        int5 wc = {d, 0, 0, 0, 0};
        const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, nw, 0));
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(buf[b]);
        float64_pair_t op;
        op.v1 = (mf.v1 * inv_rms) * wf.v1;
        op.v2 = (mf.v2 * inv_rms) * wf.v2;
        const bfloat128 yb = v_convert_f32_to_bf16_all_b(op);
        buf[b] = yb;
        mx = v_bf16_max_b(mx, v_bf16_abs_b(yb));
        int5 oc = {d, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, out_bf, yb);
        if (emit_f32) {
            const float64_pair_t lin = m5_bf16_to_f32_linear(yb);
            v_f32_st_tnsr(oc, out_f32, lin.v1);
            oc[0] = d + 64;
            v_f32_st_tnsr(oc, out_f32, lin.v2);
        }
    }

    const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
    const float64 mx64 = m5_wrd_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
    const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
    const float64 inv_v = m5_recip64(sc_v);
    const float64_pair_t invp = {inv_v, inv_v};
    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);

    int5 scc = {0, t, 0, 0, 0};
    v_f32_st_tnsr(scc, out_sc, sc_v);

    #pragma loop_unroll(1)
    for (int p = 0; p < NP; ++p) {
        int5 oc = {p << 8, t, 0, 0, 0};
        v_f8_st_tnsr(oc, out_f8, m5_pack_f8_pair256(buf[p * 2] * inv_b, buf[p * 2 + 1] * inv_b));
    }
}

static inline void m5_wrd_one(tensor streams, float64 vf0, float64 vf1, float64 vf2, tensor nw,
                              tensor out_bf, tensor out_f8, tensor out_sc,
                              tensor out_f32, int emit_f32, int t, float eps,
                              uchar256 c4, uchar256 c2, uchar256 c1)
{
    const int H = 3072, NB = 24;
    const float inv_h = 1.0f / 3072.0f;
    float64 sq = 0.0f;
    #pragma loop_unroll(1)
    for (int b = 0; b < NB; ++b) {
        const int d = b << 7;
        int5 c0 = {d, t, 0, 0, 0}, c1c = {d + H, t, 0, 0, 0}, c2c = {d + 2 * H, t, 0, 0, 0};
        const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0,  streams, SW_L0CS));
        const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, streams, SW_L0CS));
        const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2c, streams, SW_L0CS));
        float64_pair_t mp;
        mp.v1 = v_f32_mac_b(x2.v1, vf2, v_f32_mac_b(x1.v1, vf1, x0.v1 * vf0));
        mp.v2 = v_f32_mac_b(x2.v2, vf2, v_f32_mac_b(x1.v2, vf1, x0.v2 * vf0));
        const bfloat128 mb = v_convert_f32_to_bf16_all_b(mp);
        m5_wrd_buf_a[b] = mb;
        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mb);
        sq = v_f32_mac_b(mf.v1, mf.v1, sq);
        sq = v_f32_mac_b(mf.v2, mf.v2, sq);
    }
    const float64 inv_rms = m5_rsqrt64(m5_wrd_sum64(sq, c4, c2, c1) * inv_h + eps);
    m5_wrd_finish_one(m5_wrd_buf_a, nw, out_bf, out_f8, out_sc, out_f32, emit_f32, t, inv_rms, c4, c2, c1);
}

void main(tensor streams, tensor attn_rl, tensor attn_nw, tensor sc_rl, tensor sc_nw,
          tensor x_bf, tensor x_f8, tensor x_sc,
          tensor xsc_bf, tensor xsc_f8, tensor xsc_sc, tensor xsc_f32, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int H = 3072, NB = 24;
    const float inv_h = 1.0f / 3072.0f;

    int5 lc = {0, 0, 0, 0, 0};
    const float64 af0 = (float64)m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, attn_rl))));
    const float64 sf0 = (float64)m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, sc_rl))));
    lc[0] = 1;
    const float64 af1 = (float64)m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, attn_rl))));
    const float64 sf1 = (float64)m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, sc_rl))));
    lc[0] = 2;
    const float64 af2 = (float64)m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, attn_rl))));
    const float64 sf2 = (float64)m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, sc_rl))));

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    int wi = start[0];
    if (wi < end[0] && (wi & 1) != 0) {
        m5_wrd_one(streams, sf0, sf1, sf2, sc_nw, xsc_bf, xsc_f8, xsc_sc, xsc_f32, 1, wi >> 1, eps, c4, c2, c1);
        ++wi;
    }

    // Fused prefill path: reads streams[9216, t] ONCE for both attn & sc branches!
    #pragma loop_unroll(1)
    for (; wi + 1 < end[0]; wi += 2) {
        const int t = wi >> 1;
        float64 sqa = 0.0f, sqs = 0.0f;
        #pragma loop_unroll(1)
        for (int b = 0; b < NB; ++b) {
            const int d = b << 7;
            int5 c0 = {d, t, 0, 0, 0}, c1c = {d + H, t, 0, 0, 0}, c2c = {d + 2 * H, t, 0, 0, 0};
            const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0,  streams, SW_L0CS));
            const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, streams, SW_L0CS));
            const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2c, streams, SW_L0CS));

            float64_pair_t mpa, mps;
            mpa.v1 = v_f32_mac_b(x2.v1, af2, v_f32_mac_b(x1.v1, af1, x0.v1 * af0));
            mpa.v2 = v_f32_mac_b(x2.v2, af2, v_f32_mac_b(x1.v2, af1, x0.v2 * af0));
            mps.v1 = v_f32_mac_b(x2.v1, sf2, v_f32_mac_b(x1.v1, sf1, x0.v1 * sf0));
            mps.v2 = v_f32_mac_b(x2.v2, sf2, v_f32_mac_b(x1.v2, sf1, x0.v2 * sf0));

            const bfloat128 mba = v_convert_f32_to_bf16_all_b(mpa);
            const bfloat128 mbs = v_convert_f32_to_bf16_all_b(mps);
            m5_wrd_buf_a[b] = mba;
            m5_wrd_buf_s[b] = mbs;

            const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mba);
            const float64_pair_t mfs = v_convert_bf16_to_f32_all_b(mbs);
            sqa = v_f32_mac_b(mfa.v1, mfa.v1, sqa);
            sqa = v_f32_mac_b(mfa.v2, mfa.v2, sqa);
            sqs = v_f32_mac_b(mfs.v1, mfs.v1, sqs);
            sqs = v_f32_mac_b(mfs.v2, mfs.v2, sqs);
        }

        // 2-way interleaved sum + rsqrt for both branches
        const float64 sa = m5_wrd_sum64(sqa, c4, c2, c1) * inv_h + eps;
        const float64 ss = m5_wrd_sum64(sqs, c4, c2, c1) * inv_h + eps;
        const float64 ha = sa * 0.5f, hs = ss * 0.5f;
        float64 ra = as_float64((int64)0x5f3759df - (as_int64(sa) >> 1));
        float64 rs = as_float64((int64)0x5f3759df - (as_int64(ss) >> 1));
        for (int it = 0; it < 3; ++it) {
            ra = ra * (1.5f - ha * (ra * ra));
            rs = rs * (1.5f - hs * (rs * rs));
        }

        m5_wrd_finish_one(m5_wrd_buf_a, attn_nw, x_bf,   x_f8,   x_sc,   xsc_f32, 0, t, ra, c4, c2, c1);
        m5_wrd_finish_one(m5_wrd_buf_s, sc_nw,   xsc_bf, xsc_f8, xsc_sc, xsc_f32, 1, t, rs, c4, c2, c1);
    }

    if (wi < end[0]) {
        m5_wrd_one(streams, af0, af1, af2, attn_nw, x_bf, x_f8, x_sc, xsc_f32, 0, wi >> 1, eps, c4, c2, c1);
    }
}
