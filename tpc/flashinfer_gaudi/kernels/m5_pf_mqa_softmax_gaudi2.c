// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Prefill Single-Read VLM-Cached 4-Way-Exp2 Scaled Causal / Sparse-Tile-Causal MQA Softmax
// (D=256, LUT-free).
//   - Pass 1 reads SRAM scores ONCE, pre-scales by (scale * log2(e)), caches in 8 KiB VLM, and finds row max.
//   - Pass 2 computes 4-way interleaved LUT-free exp2 directly from VLM (zero SRAM re-reads, zero VPU RAW stalls!).
//   - Pass 3 normalizes from VLM (2x unrolled) and writes BF16 probabilities.
//   - For sparse tiles (is_sparse=1): 11-step binary search on first token + monotonic forward scan on subsequent
//     tokens over strictly ascending top_idx [2048].
//
// Tensors (dim 0 fastest):
//   scores  bf16 [S, 16*QT]    (S <= 2048, S % 128 == 0, QT in {16, 32})
//   pos0    i32  [1]
//   top_idx i32  [2048]        (only read when is_sparse != 0; strictly ascending)
//   probs   bf16 [S, 16*QT]    (may alias scores in-place!)
// Scalar params:
//   SRF 0: scale     (float, 0.0625f)
//   SRF 1: t_off     (int, starting token offset of tile within chunk)
//   SRF 2: is_sparse (int, 0=dense causal, 1=sparse causal via top_idx)
// Index space: [16*QT].
#include "m5_math_gaudi2.h"

__local__ float64 m5_pfsm_buf[32];  // up to S=2048 (8 KiB VLM)

static inline float64 m5_pfsm_rmax64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 m5_pfsm_rsum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, 0);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

// 4-way interleaved LUT-free 2^t for t <= 0 (exact same degree-5 minimax poly as ink_exp, ~1e-7 accuracy!).
#define M5_PFSM_EXP2_X4(T0, T1, T2, T3, E0, E1, E2, E3) do { \
        const float64 _tc0 = v_f32_max_b((T0), -125.5f); \
        const float64 _tc1 = v_f32_max_b((T1), -125.5f); \
        const float64 _tc2 = v_f32_max_b((T2), -125.5f); \
        const float64 _tc3 = v_f32_max_b((T3), -125.5f); \
        const int64 _n0 = v_convert_f32_to_i32_b(_tc0, SW_RHNE); \
        const int64 _n1 = v_convert_f32_to_i32_b(_tc1, SW_RHNE); \
        const int64 _n2 = v_convert_f32_to_i32_b(_tc2, SW_RHNE); \
        const int64 _n3 = v_convert_f32_to_i32_b(_tc3, SW_RHNE); \
        const float64 _f0 = _tc0 - v_convert_i32_to_f32_b(_n0, 0); \
        const float64 _f1 = _tc1 - v_convert_i32_to_f32_b(_n1, 0); \
        const float64 _f2 = _tc2 - v_convert_i32_to_f32_b(_n2, 0); \
        const float64 _f3 = _tc3 - v_convert_i32_to_f32_b(_n3, 0); \
        float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f, _p2 = 0.0013333558f, _p3 = 0.0013333558f; \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
        _p2 = v_f32_mac_b(_p2, _f2, 0.0096181291f); _p3 = v_f32_mac_b(_p3, _f3, 0.0096181291f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
        _p2 = v_f32_mac_b(_p2, _f2, 0.0555041087f); _p3 = v_f32_mac_b(_p3, _f3, 0.0555041087f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
        _p2 = v_f32_mac_b(_p2, _f2, 0.2402265070f); _p3 = v_f32_mac_b(_p3, _f3, 0.2402265070f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
        _p2 = v_f32_mac_b(_p2, _f2, 0.6931471806f); _p3 = v_f32_mac_b(_p3, _f3, 0.6931471806f); \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
        _p2 = v_f32_mac_b(_p2, _f2, 1.0f);          _p3 = v_f32_mac_b(_p3, _f3, 1.0f); \
        (E0) = _p0 * as_float64((_n0 + 127) << 23); \
        (E1) = _p1 * as_float64((_n1 + 127) << 23); \
        (E2) = _p2 * as_float64((_n2 + 127) << 23); \
        (E3) = _p3 * as_float64((_n3 + 127) << 23); \
    } while (0)

#define M5_PFSM_EXP2_X2(T0, T1, E0, E1) do { \
        const float64 _tc0 = v_f32_max_b((T0), -125.5f); \
        const float64 _tc1 = v_f32_max_b((T1), -125.5f); \
        const int64 _n0 = v_convert_f32_to_i32_b(_tc0, SW_RHNE); \
        const int64 _n1 = v_convert_f32_to_i32_b(_tc1, SW_RHNE); \
        const float64 _f0 = _tc0 - v_convert_i32_to_f32_b(_n0, 0); \
        const float64 _f1 = _tc1 - v_convert_i32_to_f32_b(_n1, 0); \
        float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f; \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
        _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
        _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
        (E0) = _p0 * as_float64((_n0 + 127) << 23); \
        (E1) = _p1 * as_float64((_n1 + 127) << 23); \
    } while (0)

void main(tensor scores, tensor pos0, tensor top_idx, tensor probs, float scale, int t_off, int is_sparse)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S      = get_dim_size(scores, 0);
    int5 pc  = {0, 0, 0, 0, 0};
    int5 pca = {15, 0, 0, 0, 0};
    const int p0    = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0), SW_L0CD);
    const int avail = s_i32_ld_g((__global__ int*)gen_addr(pca, pos0), SW_L0CD);

    const uint64 ulanes  = read_lane_id_4b_b();
    const int64  lanes   = (int64)ulanes;
    const int64 even_off = lanes << 1;
    const int64 odd_off  = even_off + 1;
    const uint64 l8      = ulanes & 7u;
    const uint64 c4u     = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u     = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u     = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4    = *((uchar256*)&c4u);
    const uchar256 c2    = *((uchar256*)&c2u);
    const uchar256 c1    = *((uchar256*)&c1u);

    const float64 vsc_l2e = (float64)(scale * 1.4426950408889634f);
    const float64 neg_inf = (float64)(-1.0e30f);
    const bfloat128 zb    = (bfloat128)0;

    int cached_t = -1;
    int cached_lim = S;

    #pragma loop_unroll(1)
    for (int row = start[0]; row < end[0]; ++row) {
        const int t = row >> 4;
        int lim = cached_lim;
        if (t != cached_t) {
            int caus_lim = p0 + t_off + t + 1;
            if (caus_lim > avail) caus_lim = avail;
            if (is_sparse) {
                if (cached_t >= 0 && t == cached_t + 1) {
                    // top_idx is strictly ascending unique ints, so caus_lim + 1 advances lim by at most 1!
                    lim = cached_lim;
                    if (lim < S) {
                        int5 tc = {lim, 0, 0, 0, 0};
                        const int v = s_i32_ld_g((__global__ int*)gen_addr(tc, top_idx));
                        lim = (v < caus_lim) ? (lim + 1) : lim;
                    }
                } else {
                    int lo = 0, hi = S;
                    #pragma loop_unroll(1)
                    for (int it = 0; it < 11; ++it) {
                        const int mid = (lo + hi) >> 1;
                        if (lo < hi) {
                            int5 tc = {mid, 0, 0, 0, 0};
                            const int v = s_i32_ld_g((__global__ int*)gen_addr(tc, top_idx));
                            lo = (v < caus_lim) ? (mid + 1) : lo;
                            hi = (v < caus_lim) ? hi : mid;
                        }
                    }
                    lim = lo;
                }
            } else {
                lim = (caus_lim < S) ? caus_lim : S;
            }
            cached_t = t;
            cached_lim = lim;
        }

        const int n_full  = lim >> 7;
        const int n_full2 = n_full & ~1;
        const int tail    = lim & 127;

        // Pass 1: single SRAM read -> pre-scale by (scale * log2(e)) -> cache in VLM + find row max (2x unrolled!)
        float64 vmax0 = neg_inf, vmax1 = neg_inf;
        #pragma loop_unroll(1)
        for (int b = 0; b < n_full2; b += 2) {
            int5 c0  = {b << 7,       row, 0, 0, 0};
            int5 c1c = {(b + 1) << 7, row, 0, 0, 0};
            const bfloat128 r0 = v_bf16_ld_tnsr_b(c0,  scores, SW_L0CS);
            const bfloat128 r1 = v_bf16_ld_tnsr_b(c1c, scores, SW_L0CS);
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(r0);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(r1);
            const float64 a0 = f0.v1 * vsc_l2e;
            const float64 a1 = f0.v2 * vsc_l2e;
            const float64 a2 = f1.v1 * vsc_l2e;
            const float64 a3 = f1.v2 * vsc_l2e;
            m5_pfsm_buf[b * 2 + 0] = a0;
            m5_pfsm_buf[b * 2 + 1] = a1;
            m5_pfsm_buf[b * 2 + 2] = a2;
            m5_pfsm_buf[b * 2 + 3] = a3;
            vmax0 = v_f32_max_b(vmax0, v_f32_max_b(a0, a1));
            vmax1 = v_f32_max_b(vmax1, v_f32_max_b(a2, a3));
        }
        if ((n_full & 1) != 0) {
            int5 c0 = {n_full2 << 7, row, 0, 0, 0};
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, scores, SW_L0CS));
            const float64 a0 = f0.v1 * vsc_l2e;
            const float64 a1 = f0.v2 * vsc_l2e;
            m5_pfsm_buf[n_full2 * 2 + 0] = a0;
            m5_pfsm_buf[n_full2 * 2 + 1] = a1;
            vmax0 = v_f32_max_b(vmax0, v_f32_max_b(a0, a1));
        }
        if (tail > 0) {
            const int j = n_full << 7;
            int5 c0 = {j, row, 0, 0, 0};
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, scores, SW_L0CS));
            const float64 a0 = v_f32_sel_less_i32_b(even_off + j, lim, f0.v1 * vsc_l2e, neg_inf);
            const float64 a1 = v_f32_sel_less_i32_b(odd_off  + j, lim, f0.v2 * vsc_l2e, neg_inf);
            m5_pfsm_buf[n_full * 2 + 0] = a0;
            m5_pfsm_buf[n_full * 2 + 1] = a1;
            vmax0 = v_f32_max_b(vmax0, v_f32_max_b(a0, a1));
        }
        const float64 rmax = m5_pfsm_rmax64(v_f32_max_b(vmax0, vmax1), c4, c2, c1);

        // Pass 2: 4-way interleaved LUT-free exp2 purely from VLM (zero SRAM reads, zero VPU stalls!)
        float64 vsum0 = 0.0f, vsum1 = 0.0f;
        #pragma loop_unroll(1)
        for (int b = 0; b < n_full2; b += 2) {
            const float64 t0 = m5_pfsm_buf[b * 2 + 0] - rmax;
            const float64 t1 = m5_pfsm_buf[b * 2 + 1] - rmax;
            const float64 t2 = m5_pfsm_buf[b * 2 + 2] - rmax;
            const float64 t3 = m5_pfsm_buf[b * 2 + 3] - rmax;
            float64 e0, e1, e2, e3;
            M5_PFSM_EXP2_X4(t0, t1, t2, t3, e0, e1, e2, e3);
            m5_pfsm_buf[b * 2 + 0] = e0;
            m5_pfsm_buf[b * 2 + 1] = e1;
            m5_pfsm_buf[b * 2 + 2] = e2;
            m5_pfsm_buf[b * 2 + 3] = e3;
            vsum0 = vsum0 + e0 + e1;
            vsum1 = vsum1 + e2 + e3;
        }
        if ((n_full & 1) != 0) {
            const float64 t0 = m5_pfsm_buf[n_full2 * 2 + 0] - rmax;
            const float64 t1 = m5_pfsm_buf[n_full2 * 2 + 1] - rmax;
            float64 e0, e1;
            M5_PFSM_EXP2_X2(t0, t1, e0, e1);
            m5_pfsm_buf[n_full2 * 2 + 0] = e0;
            m5_pfsm_buf[n_full2 * 2 + 1] = e1;
            vsum0 = vsum0 + e0 + e1;
        }
        if (tail > 0) {
            const int j = n_full << 7;
            const float64 t0 = m5_pfsm_buf[n_full * 2 + 0] - rmax;
            const float64 t1 = m5_pfsm_buf[n_full * 2 + 1] - rmax;
            float64 e0, e1;
            M5_PFSM_EXP2_X2(t0, t1, e0, e1);
            e0 = v_f32_sel_less_i32_b(even_off + j, lim, e0, 0.0f);
            e1 = v_f32_sel_less_i32_b(odd_off  + j, lim, e1, 0.0f);
            m5_pfsm_buf[n_full * 2 + 0] = e0;
            m5_pfsm_buf[n_full * 2 + 1] = e1;
            vsum0 = vsum0 + e0 + e1;
        }
        const float64 inv_sum = m5_recip64(m5_pfsm_rsum64(vsum0 + vsum1, c4, c2, c1) + 1.0e-30f);

        // Pass 3: normalize from VLM (2x unrolled) and store BF16 probabilities
        #pragma loop_unroll(1)
        for (int b = 0; b < n_full2; b += 2) {
            float64_pair_t op0, op1;
            op0.v1 = m5_pfsm_buf[b * 2 + 0] * inv_sum;
            op0.v2 = m5_pfsm_buf[b * 2 + 1] * inv_sum;
            op1.v1 = m5_pfsm_buf[b * 2 + 2] * inv_sum;
            op1.v2 = m5_pfsm_buf[b * 2 + 3] * inv_sum;
            int5 c0  = {b << 7,       row, 0, 0, 0};
            int5 c1c = {(b + 1) << 7, row, 0, 0, 0};
            v_bf16_st_tnsr(c0,  probs, v_convert_f32_to_bf16_all_b(op0));
            v_bf16_st_tnsr(c1c, probs, v_convert_f32_to_bf16_all_b(op1));
        }
        if ((n_full & 1) != 0) {
            float64_pair_t op0;
            op0.v1 = m5_pfsm_buf[n_full2 * 2 + 0] * inv_sum;
            op0.v2 = m5_pfsm_buf[n_full2 * 2 + 1] * inv_sum;
            int5 c0 = {n_full2 << 7, row, 0, 0, 0};
            v_bf16_st_tnsr(c0, probs, v_convert_f32_to_bf16_all_b(op0));
        }
        int zj = n_full << 7;
        if (tail > 0) {
            float64_pair_t op0;
            op0.v1 = m5_pfsm_buf[n_full * 2 + 0] * inv_sum;
            op0.v2 = m5_pfsm_buf[n_full * 2 + 1] * inv_sum;
            int5 c0 = {zj, row, 0, 0, 0};
            v_bf16_st_tnsr(c0, probs, v_convert_f32_to_bf16_all_b(op0));
            zj += 128;
        }
        #pragma loop_unroll(1)
        for (int j = zj; j < S; j += 128) {
            int5 c0 = {j, row, 0, 0, 0};
            v_bf16_st_tnsr(c0, probs, zb);
        }
    }
}
