// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct T=1 Compact 1-Stage Fully-Fused Hyper-Connection Read (V15g!):
//   Fuses ALL 3 stages (hc_down_inj_f8 + MME d_hc_up + hc_mix_q8_bf16) + 2 SOB handoffs into ONE 24-TPC kernel:
//     - Phase 1: 2-deep 8-weight SWP + cross-tile prefetch + HW OOB-padded zero-peeled-tail + 1-vector exact FP32 silu(0.25*x)
//     - 4-line (1 KiB) packed atomic SRAM sync with strictly monotonic +1 epoch + direct 8B partial tile stores
//     - Phase 2: 2-deep contiguous 512B-stride W_up_f8_T x exact BF16 d1 + BF16_SIG4_LUT_QTR + 1-line Barrier 2!
// Tensors (dim 0 fastest):
//   0:  hn_f8     f8   [8192, 1]
//   1:  hn_sc     f32  [64, 1]
//   2:  w_down_f8 f8   [8192, 256]
//   3:  w_down_s  f32  [256]
//   4:  hn_bf16   bf16 [8192, 1]
//   5:  w_inj     bf16 [8192, 4]
//   6:  w_up_f8_t f8   [256, 2, 16, 256]
//   7:  w_up_s    bf16 [8192]
//   8:  hc_sync   i32  [64, 4]
//   9:  inj_raw   bf16 [4, 1]
//   10: x_in      bf16 [2048, 1]
//   11: xq_f8     f8   [2048, 1]
//   12: xq_sc     f32  [64, 1]
// Index space: [24] (24 TPCs). Params: with_inj (i32), write_bf16 (i32).
#include "bf16_sig_lut_gaudi2.h"

__local__ minifloat256 q4hcf_x[32];    // 8 KiB VLM: entire hn_f8 [8192] loaded ONCE!
__local__ uchar256     q4hcf_sh[3];    // 768 B VLM: shuffle masks
__local__ unsigned int q4hcf_d1[128];  // 512 B SLM: 256 packed BF16 hc_d1 values

#define Q4HCF_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                      SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline bf16 q4hcf_u16_to_bf16(unsigned int u) {
    unsigned short s = (unsigned short)u;
    return *((bf16*)&s);
}

static inline float64 q4hcf_max64(float64 x) {
    const uchar256 c4 = q4hcf_sh[0], c2 = q4hcf_sh[1], c1 = q4hcf_sh[2];
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4HCF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4HCF_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 q4hcf_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

static inline float64 q4hcf_sum64(float64 x) {
    const uchar256 c4 = q4hcf_sh[0], c2 = q4hcf_sh[1], c1 = q4hcf_sh[2];
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, Q4HCF_ALL_DG, x);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, Q4HCF_ALL_DG, x);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, x);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

#define Q4HCF_STEP4(W0, W1, W2, W3, XV) do {                                                        \
    wc0[0] += 256; wc1[0] += 256; wc2[0] += 256; wc3[0] += 256;                                     \
    a0 = v_f8_mac_acc32_b((XV), (W0), a0, 0); (W0) = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS);       \
    a1 = v_f8_mac_acc32_b((XV), (W1), a1, 0); (W1) = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);       \
    a2 = v_f8_mac_acc32_b((XV), (W2), a2, 0); (W2) = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS);       \
    a3 = v_f8_mac_acc32_b((XV), (W3), a3, 0); (W3) = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);       \
} while (0)

#define Q4HCF_UP_STEP(WA, WB, DK) do {                                                              \
    const bfloat128_pair_t _pA = v_convert_f8_to_bf16_all_b((WA));                                  \
    (WA) = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] += 1;                                    \
    const bfloat128_pair_t _pB = v_convert_f8_to_bf16_all_b((WB));                                  \
    (WB) = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] += 1;                                    \
    u0 = v_bf16_mac_acc32_b(_pA.v1, (DK), u0, 0);                                                   \
    u1 = v_bf16_mac_acc32_b(_pA.v2, (DK), u1, 0);                                                   \
    u2 = v_bf16_mac_acc32_b(_pB.v1, (DK), u2, 0);                                                   \
    u3 = v_bf16_mac_acc32_b(_pB.v2, (DK), u3, 0);                                                   \
} while (0)

void main(tensor hn_f8, tensor hn_sc, tensor w_down_f8, tensor w_down_s,
          tensor hn_bf16, tensor w_inj, tensor w_up_f8_t, tensor w_up_s,
          tensor hc_sync, tensor inj_raw, tensor x_in, tensor xq_f8, tensor xq_sc,
          int with_inj, int write_bf16)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 24) return;

    cache_invalidate(SW_D | SW_RST_D_PREF);
    const int my_off = (tid & 7) << 3;
    const int my_row = tid >> 3;
    int5 my_c = {my_off + 7, my_row, 0, 0, 0};
    const int mag = s_i32_ld_g((__global__ int*)gen_addr(my_c, hc_sync)) + 1;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8    = lanes & 7u;
    const uint64 c4u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    q4hcf_sh[0] = *((uchar256*)&c4u);
    q4hcf_sh[1] = *((uchar256*)&c2u);
    q4hcf_sh[2] = *((uchar256*)&c1u);
    const int64 ilanes = (int64)lanes;

    // ---- tid==23 (with_inj!=0): compact SRAM w_inj GEMV (~2 us << 4.5 us w_down!) + flip slot 23 ----
    if (with_inj && tid == 23) {
        int5 wc0 = {0, 0, 0, 0, 0}, wc1 = {0, 1, 0, 0, 0}, wc2 = {0, 2, 0, 0, 0}, wc3 = {0, 3, 0, 0, 0};
        int5 xc = {0, 0, 0, 0, 0};
        float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        #pragma loop_unroll(1)
        for (int k = 0; k < 8192; k += 128) {
            xc[0] = k; wc0[0] = k; wc1[0] = k; wc2[0] = k; wc3[0] = k;
            const bfloat128 x = v_bf16_ld_tnsr_b(xc, hn_bf16);
            a0 = v_bf16_mac_acc32_b(x, v_bf16_ld_tnsr_b(wc0, w_inj, SW_L0CS), a0, 0);
            a1 = v_bf16_mac_acc32_b(x, v_bf16_ld_tnsr_b(wc1, w_inj, SW_L0CS), a1, 0);
            a2 = v_bf16_mac_acc32_b(x, v_bf16_ld_tnsr_b(wc2, w_inj, SW_L0CS), a2, 0);
            a3 = v_bf16_mac_acc32_b(x, v_bf16_ld_tnsr_b(wc3, w_inj, SW_L0CS), a3, 0);
        }
        const float64 s0 = q4hcf_sum64(a0.v1 + a0.v2), s1 = q4hcf_sum64(a1.v1 + a1.v2);
        const float64 s2 = q4hcf_sum64(a2.v1 + a2.v2), s3 = q4hcf_sum64(a3.v1 + a3.v2);
        float64_pair_t p;
        p.v1 = v_f32_sel_eq_i32_b(ilanes, 0, s0, s2);
        p.v2 = v_f32_sel_eq_i32_b(ilanes, 0, s1, s3);
        int5 oc = {0, 0, 0, 0, 0};
        v_bf16_st_tnsr_partial(oc, inj_raw, v_convert_f32_to_bf16_all_b(p), 3, 0);
        v_i32_st_tnsr_partial(my_c, hc_sync, (int64)mag, 0, 0);
        return;
    }

    // ---- Phase 1: 2-deep SWP FP8 hc_down + cross-tile prefetch + 1-vector EXACT FP32 silu(0.25*x) ----
    int5 scc = {0, 0, 0, 0, 0};
    const float hsc_q = s_f32_ld_g((__global__ float*)gen_addr(scc, hn_sc)) * 0.25f;

    int q0, q_end;
    if (with_inj) {
        if (tid < 18) { q0 = tid * 3;             q_end = q0 + 3; }
        else          { q0 = 54 + (tid - 18) * 2; q_end = q0 + 2; }
    } else {
        if (tid < 16) { q0 = tid * 3;             q_end = q0 + 3; }
        else          { q0 = 48 + (tid - 16) * 2; q_end = q0 + 2; }
    }

    int r0_cur = q0 << 2;
    int5 wc0 = {0, r0_cur + 0, 0, 0, 0}, wc1 = {0, r0_cur + 1, 0, 0, 0};
    int5 wc2 = {0, r0_cur + 2, 0, 0, 0}, wc3 = {0, r0_cur + 3, 0, 0, 0};
    minifloat256 w0a = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1a = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
    minifloat256 w2a = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3a = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
    wc0[0] = 256; wc1[0] = 256; wc2[0] = 256; wc3[0] = 256;
    minifloat256 w0b = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS), w1b = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
    minifloat256 w2b = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS), w3b = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);

    #pragma loop_unroll(1)
    for (int i = 0; i < 32; ++i) {
        int5 xc = {i << 8, 0, 0, 0, 0};
        q4hcf_x[i] = v_f8_ld_tnsr_b(xc, hn_f8);
    }

    #pragma loop_unroll(1)
    for (int q = q0; q < q_end; ++q) {
        const int r0 = q << 2;
        const int ti = (q - q0) << 1;
        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        #pragma loop_unroll(1)
        for (int i = 0; i < 32; i += 2) {
            const minifloat256 xv0 = q4hcf_x[i + 0]; Q4HCF_STEP4(w0a, w1a, w2a, w3a, xv0);
            const minifloat256 xv1 = q4hcf_x[i + 1]; Q4HCF_STEP4(w0b, w1b, w2b, w3b, xv1);
        }

        float64 s0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4);
        float64 s1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
        float64 s2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4);
        float64 s3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);

        if (q + 1 < q_end) {
            const int rn = (q + 1) << 2;
            wc0[0] = 0;   wc0[1] = rn + 0; wc1[0] = 0;   wc1[1] = rn + 1;
            wc2[0] = 0;   wc2[1] = rn + 2; wc3[0] = 0;   wc3[1] = rn + 3;
            w0a = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); w1a = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
            w2a = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); w3a = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
            wc0[0] = 256; wc1[0] = 256; wc2[0] = 256; wc3[0] = 256;
            w0b = v_f8_ld_tnsr_b(wc0, w_down_f8, SW_L0CS); w1b = v_f8_ld_tnsr_b(wc1, w_down_f8, SW_L0CS);
            w2b = v_f8_ld_tnsr_b(wc2, w_down_f8, SW_L0CS); w3b = v_f8_ld_tnsr_b(wc3, w_down_f8, SW_L0CS);
        }

        s0 = q4hcf_sum64(s0); s1 = q4hcf_sum64(s1);
        s2 = q4hcf_sum64(s2); s3 = q4hcf_sum64(s3);

        int5 ws0 = {r0, 0, 0, 0, 0};
        __global__ float* wsp = (__global__ float*)gen_addr(ws0, w_down_s);
        s0 *= (float64)(s_f32_ld_g_inc(&wsp) * hsc_q);
        s1 *= (float64)(s_f32_ld_g_inc(&wsp) * hsc_q);
        s2 *= (float64)(s_f32_ld_g_inc(&wsp) * hsc_q);
        s3 *= (float64)(s_f32_ld_g_inc(&wsp) * hsc_q);

        // Pack 4 scalars into ONE float64 {s0, s2, s1, s3} -> single-vector exact FP32 silu(0.25*x)!
        float64 qv = v_f32_sel_eq_i32_b(ilanes, 0, s0, s2);
        qv = v_f32_sel_eq_i32_b(ilanes, 2, s1, qv);
        qv = v_f32_sel_eq_i32_b(ilanes, 3, s3, qv);
        const float64 _c = v_f32_max_b(-v_f32_abs_b(qv), -87.0f);
        const float64 _t = _c * 1.4426950408889634f;
        const int64   _n = v_convert_f32_to_i32_b(_t, SW_RHNE);
        const float64 _f = _t - v_convert_i32_to_f32_b(_n, 0);
        float64 _g = v_f32_mac_b(0.0013333558f, _f, 0.0096181291f);
        _g = v_f32_mac_b(_g, _f, 0.0555041087f);
        _g = v_f32_mac_b(_g, _f, 0.2402265070f);
        _g = v_f32_mac_b(_g, _f, 0.6931471806f);
        _g = v_f32_mac_b(_g, _f, 1.0f);
        const float64 _e = _g * as_float64((_n + 127) << 23);
        const float64 _d = 1.0f + _e;
        float64 _r = as_float64((int64)0x7ef311c3 - as_int64(_d));
        _r = _r * (2.0f - _d * _r);
        _r = _r * (2.0f - _d * _r);
        _r = _r * (2.0f - _d * _r);
        const float64 sv = qv * v_f32_sel_less_f32_b(qv, 0.0f, _e * _r, _r);

        const float64 sv_hi = v_f32_shuffle_b(sv, q4hcf_sh[1], 0, sv);
        const float64_pair_t sp2 = {sv, sv_hi};
        const bfloat128 b128 = v_convert_f32_to_bf16_all_b(sp2);
        int5 st_q = {my_off + ti, my_row, 0, 0, 0};
        v_i32_st_tnsr_partial(st_q, hc_sync, *((int64*)&b128), 1, 0);
    }
    v_i32_st_tnsr_partial(my_c, hc_sync, (int64)mag, 0, 0);
    if (tid >= 16) return;

    // ---- Barrier 1 (3 lines) + Pre-Issue 2-deep Contiguous W_up_f8_T ----
    const int cg = tid;
    int5 upA = {0, 0, cg, 0, 0}, upB = {0, 1, cg, 0, 0};
    minifloat256 wA0 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 1;
    minifloat256 wB0 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 1;
    minifloat256 wA1 = v_f8_ld_tnsr_b(upA, w_up_f8_t, SW_L0CS); upA[3] = 2;
    minifloat256 wB1 = v_f8_ld_tnsr_b(upB, w_up_f8_t, SW_L0CS); upB[3] = 2;

    const int n_p1 = with_inj ? 23 : 24;
    const int n3   = with_inj ? 18 : 16;
    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 pr0 = {0, 0, 0, 0, 0}, pr1 = {0, 1, 0, 0, 0}, pr2 = {0, 2, 0, 0, 0};
    prefetch((__global__ void*)gen_addr(pr0, hc_sync));
    prefetch((__global__ void*)gen_addr(pr1, hc_sync));
    prefetch((__global__ void*)gen_addr(pr2, hc_sync));

    int dst_i = 0;
    #pragma loop_unroll(1)
    for (int row = 0; row < 3; ++row) {
        const int p_base = row << 3;
        int p_cnt = n_p1 - p_base;
        if (p_cnt > 8) p_cnt = 8;
        int5 rc = {0, row, 0, 0, 0};
        __global__ int* rbase = (__global__ int*)gen_addr(rc, hc_sync);
        #pragma loop_unroll(1)
        for (int poll = 0; poll < 65536; ++poll) {
            __global__ int* sp = rbase;
            int di = dst_i;
            int ok = 1;
            #pragma loop_unroll(1)
            for (int j = 0; j < p_cnt; ++j) {
                const unsigned int v0 = (unsigned int)s_i32_ld_g_inc(&sp);
                const unsigned int v1 = (unsigned int)s_i32_ld_g_inc(&sp);
                const unsigned int v2 = (unsigned int)s_i32_ld_g_inc(&sp);
                const unsigned int v3 = (unsigned int)s_i32_ld_g_inc(&sp);
                const unsigned int v4 = (unsigned int)s_i32_ld_g_inc(&sp);
                const unsigned int v5 = (unsigned int)s_i32_ld_g_inc(&sp);
                (void)s_i32_ld_g_inc(&sp);
                const int fl = s_i32_ld_g_inc(&sp);
                if (fl != mag) { ok = 0; break; }
                q4hcf_d1[di + 0] = v0; q4hcf_d1[di + 1] = v1;
                q4hcf_d1[di + 2] = v2; q4hcf_d1[di + 3] = v3;
                if (p_base + j < n3) { q4hcf_d1[di + 4] = v4; q4hcf_d1[di + 5] = v5; di += 6; }
                else                 { di += 4; }
            }
            if (ok) { dst_i = di; break; }
            cache_invalidate(SW_D | SW_RST_D_PREF);
        }
    }

    // ---- Phase 2: 2-deep W_up_f8_T x exact BF16 d1[0..255] (zero peeled tail via HW OOB padding!) ----
    float128 u0 = {0}, u1 = {0}, u2 = {0}, u3 = {0};
    #pragma loop_unroll(1)
    for (int kp = 0; kp < 128; ++kp) {
        const unsigned int pk = q4hcf_d1[kp];
        Q4HCF_UP_STEP(wA0, wB0, q4hcf_u16_to_bf16(pk));
        Q4HCF_UP_STEP(wA1, wB1, q4hcf_u16_to_bf16(pk >> 16));
    }

    const int col = cg << 7;
    int5 c0 = {col,        0, 0, 0, 0}, c1 = {2048 + col, 0, 0, 0, 0};
    int5 c2 = {4096 + col, 0, 0, 0, 0}, c3 = {6144 + col, 0, 0, 0, 0};
    const float64_pair_t ws0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, w_up_s, SW_L0CS));
    const float64_pair_t ws1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, w_up_s, SW_L0CS));
    const float64_pair_t ws2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, w_up_s, SW_L0CS));
    const float64_pair_t ws3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3, w_up_s, SW_L0CS));
    const bfloat128 h0 = v_bf16_ld_tnsr_b(c0, hn_bf16, SW_L0CS);
    const bfloat128 h1 = v_bf16_ld_tnsr_b(c1, hn_bf16, SW_L0CS);
    const bfloat128 h2 = v_bf16_ld_tnsr_b(c2, hn_bf16, SW_L0CS);
    const bfloat128 h3 = v_bf16_ld_tnsr_b(c3, hn_bf16, SW_L0CS);

    const float64_pair_t f0 = {u0.v1 * ws0.v1, u0.v2 * ws0.v2};
    const float64_pair_t f1 = {u1.v1 * ws1.v1, u1.v2 * ws1.v2};
    const float64_pair_t f2 = {u2.v1 * ws2.v1, u2.v2 * ws2.v2};
    const float64_pair_t f3 = {u3.v1 * ws3.v1, u3.v2 * ws3.v2};
    const bfloat128 ub0 = v_convert_f32_to_bf16_all_b(f0);
    const bfloat128 ub1 = v_convert_f32_to_bf16_all_b(f1);
    const bfloat128 ub2 = v_convert_f32_to_bf16_all_b(f2);
    const bfloat128 ub3 = v_convert_f32_to_bf16_all_b(f3);

    bfloat128 qtab0, qtab1;
    bf16_sig_lut_qtr_init(&qtab0, &qtab1);
    bfloat128 sg0, sg1, sg2, sg3;
    BF16_SIG4_LUT_QTR(ub0, ub1, ub2, ub3, qtab0, qtab1, sg0, sg1, sg2, sg3);

    float128 pa0 = {0}, pa1 = {0};
    pa0 = v_bf16_mac_acc32_b(sg0, h0, pa0, 0);
    pa1 = v_bf16_mac_acc32_b(sg1, h1, pa1, 0);
    pa0 = v_bf16_mac_acc32_b(sg2, h2, pa0, 0);
    pa1 = v_bf16_mac_acc32_b(sg3, h3, pa1, 0);
    const float64_pair_t pf = {pa0.v1 + pa1.v1, pa0.v2 + pa1.v2};
    const bfloat128 xb = v_convert_f32_to_bf16_all_b(pf);
    if (write_bf16) v_bf16_st_tnsr(c0, x_in, xb);

    // ---- Barrier 2 (1 single 256B line!) + Exact 3-Newton FP8 Quant ----
    const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(xb));
    const float64 lm = q4hcf_max64(v_f32_max_b(mxf.v1, mxf.v2));
    const int64 b2 = v_i32_sel_eq_i32_b(ilanes, 0, as_int64(lm), (int64)mag);
    int5 st2 = {cg << 1, 3, 0, 0, 0};
    v_i32_st_tnsr_partial(st2, hc_sync, b2, 1, 0);

    int5 r3c = {0, 3, 0, 0, 0};
    __global__ int* r3base = (__global__ int*)gen_addr(r3c, hc_sync);
    cache_invalidate(SW_D | SW_RST_D_PREF);
    float gmx = 0.0f;
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 65536; ++poll) {
        __global__ int* fp = r3base;
        float mx_try = 0.0f;
        int ok = 1;
        #pragma loop_unroll(1)
        for (int p = 0; p < 16; ++p) {
            const int lm_b = s_i32_ld_g_inc(&fp);
            const int flg  = s_i32_ld_g_inc(&fp);
            if (flg != mag) { ok = 0; break; }
            const float v = *((float*)&lm_b);
            if (v > mx_try) mx_try = v;
        }
        if (ok) { gmx = mx_try; break; }
        cache_invalidate(SW_D | SW_RST_D_PREF);
    }

    const float64 sc_v = ((float64)gmx + 1e-8f) * (1.0f / 240.0f);
    float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
    inv_v = inv_v * (2.0f - sc_v * inv_v);
    inv_v = inv_v * (2.0f - sc_v * inv_v);
    inv_v = inv_v * (2.0f - sc_v * inv_v);
    const float64_pair_t invp = {inv_v, inv_v};
    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
    if (cg == 0) {
        int5 scc_o = {0, 0, 0, 0, 0};
        v_f32_st_tnsr(scc_o, xq_sc, sc_v);
    }
    v_f8_st_tnsr_partial(c0, xq_f8, q4hcf_lo128(xb * inv_b), 127, 0);
}
