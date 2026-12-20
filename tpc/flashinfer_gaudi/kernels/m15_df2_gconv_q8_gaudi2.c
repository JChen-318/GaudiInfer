// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 DFlash2 Unified Dynamic 2-Tap Grouped Conv (group_size=16, H=6656, NG=416, B<=16):
//   flags bit 0: stage (0 = prepare, 1 = finish + residual add)
//   flags bit 1: use_fp8_in (rescale x_raw by x_sc * w_sint)
//   flags bit 2: do_next_norm (after residual add, apply standard RMSNorm using norm_w & eps)
//   flags bit 3: emit_bf16 (write final output to out_bf16)
//   flags bit 4: emit_q8   (write final output to out_f8 + out_sc)
// Note: when stage==1 and use_fp8_in==1, x_raw[b-1] is also rescaled using x_sc[b-1] * w_sint!
// SLM: 52 * 256 B = 13,312 B (fits Gaudi2 SmallVLM!).
// Tensors (dim 0 fastest):
//   0: x_raw    bf16 [H, B]
//   1: x_sc     f32  [64, B]      (read if use_fp8_in)
//   2: w_sint   f32  [H]          (read if use_fp8_in)
//   3: coeff    bf16 [4*NG, B]    (NG = H / 16 = 416)
//   4: base     bf16 [H, 2, 2]    (base[col, tap, stage])
//   5: res      bf16 [H, B]       (read if stage==1; written with updated residual if stage==1)
//   6: norm_w   bf16 [H]          (read if do_next_norm)
//   7: out_bf16 bf16 [H, B]       (written if emit_bf16)
//   8: out_f8   f8   [H, B]       (written if emit_q8)
//   9: out_sc   f32  [64, B]      (written if emit_q8)
// Scalars: eps_bits (f32 bits), flags (i32).
// Index space: [B].
#include "m15_math_gaudi2.h"

__local__ bfloat128 m15_dgc_buf[52];
__local__ float m15_dgc_c0[416];
__local__ float m15_dgc_c1[416];

static inline void m15_dgc_load_coeff(tensor coeff, int coff, int b, __local__ float* dst) {
    // 416 bf16 = 208 u32 (832 B); unrolled 4x L0C loads into 1-cycle SLM.
    #pragma loop_unroll(4)
    for (int i = 0; i < 208; ++i) {
        const unsigned u = s_u32_ld_g((__global__ unsigned*)gen_addr((int5){coff + (i << 1), b, 0, 0, 0}, coeff));
        dst[i * 2 + 0] = as_float((int)(u << 16));
        dst[i * 2 + 1] = as_float((int)(u & 0xffff0000u));
    }
}

static inline float64 m15_dgc_bcast8_l(const __local__ float* src, int g0, uint64 gid) {
    float64 v = (float64)0.0f;
    #pragma loop_unroll(8)
    for (int i = 0; i < 8; ++i) {
        v = v_f32_sel_eq_u32_b(gid, (unsigned)i, src[g0 + i], v);
    }
    return v;
}

void main(tensor x_raw, tensor x_sc, tensor w_sint, tensor coeff, tensor base,
          tensor res, tensor norm_w, tensor out_bf16, tensor out_f8, tensor out_sc,
          int eps_bits, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int H      = get_dim_size(x_raw, 0);
    const int NV     = H >> 7;   // 52
    const int NG     = H >> 4;   // 416
    const float eps  = as_float(eps_bits);
    const float inv_h = ink_srecip((float)H);
    const int stage        = flags & 1;
    const int use_fp8_in   = (flags >> 1) & 1;
    const int do_next_norm = (flags >> 2) & 1;
    const int emit_bf16    = (flags >> 3) & 1;
    const int emit_q8      = (flags >> 4) & 1;
    const int coff0 = stage * (NG << 1);
    const int coff1 = coff0 + NG;
    const uint64 gid = read_lane_id_4b_b() >> 3;

    for (int b = start[0]; b < end[0]; ++b) {
        float64 xs_cur = (float64)1.0f;
        float64 xs_prv = (float64)1.0f;
        if (use_fp8_in) {
            int5 sc0 = {0, b, 0, 0, 0};
            xs_cur = v_broadcast_element_f32(v_f32_ld_tnsr_b(sc0, x_sc, SW_L0CS), 0);
            if (b > 0) {
                int5 scp = {0, b - 1, 0, 0, 0};
                xs_prv = v_broadcast_element_f32(v_f32_ld_tnsr_b(scp, x_sc, SW_L0CS), 0);
            }
        }
        float64 sq = (float64)0.0f;
        float64 amax = (float64)0.0f;
        m15_dgc_load_coeff(coeff, coff0, b, m15_dgc_c0);
        if (b > 0) m15_dgc_load_coeff(coeff, coff1, b, m15_dgc_c1);
        #pragma loop_unroll(1)
        for (int cg = 0; cg < NV; ++cg) {
            const int col = cg << 7;
            const int g0  = cg << 3;
            int5 bc0 = {col, 0, stage, 0, 0}, xc = {col, b, 0, 0, 0};
            const float64_pair_t bk0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc0, base, SW_L0CS));
            float64_pair_t cur = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_raw, SW_L0CS));
            float64 ws0 = (float64)1.0f, ws1 = (float64)1.0f;
            if (use_fp8_in) {
                int5 wc0 = {col, 0, 0, 0, 0}, wc1 = {col + 64, 0, 0, 0, 0};
                ws0 = v_f32_ld_tnsr_b(wc0, w_sint, SW_L0CS);
                ws1 = v_f32_ld_tnsr_b(wc1, w_sint, SW_L0CS);
                cur.v1 = cur.v1 * (ws0 * xs_cur);
                cur.v2 = cur.v2 * (ws1 * xs_cur);
                cur = m15_bf16r_pair(cur);
            }
            const float64 d0 = m15_dgc_bcast8_l(m15_dgc_c0, g0, gid);
            float64_pair_t y = {(bk0.v1 + d0) * cur.v1, (bk0.v2 + d0) * cur.v2};
            if (b > 0) {
                int5 bc1 = {col, 1, stage, 0, 0}, xp = {col, b - 1, 0, 0, 0};
                const float64_pair_t bk1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc1, base, SW_L0CS));
                float64_pair_t prv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xp, x_raw, SW_L0CS));
                if (use_fp8_in) {
                    prv.v1 = prv.v1 * (ws0 * xs_prv);
                    prv.v2 = prv.v2 * (ws1 * xs_prv);
                    prv = m15_bf16r_pair(prv);
                }
                const float64 d1 = m15_dgc_bcast8_l(m15_dgc_c1, g0, gid);
                y.v1 = v_f32_mac_b(bk1.v1 + d1, prv.v1, y.v1);
                y.v2 = v_f32_mac_b(bk1.v2 + d1, prv.v2, y.v2);
            }
            if (stage) {
                const float64_pair_t yb = m15_bf16r_pair(y);
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, res, SW_L0CS));
                y.v1 = rf.v1 + yb.v1;
                y.v2 = rf.v2 + yb.v2;
            }
            const bfloat128 ob = v_convert_f32_to_bf16_all_b(y);
            if (stage) {
                // Save updated residual h into res (note: caller MUST pass separate out_res or alias safely per row!)
                v_bf16_st_tnsr(xc, res, ob);
            }
            if (do_next_norm) {
                m15_dgc_buf[cg] = ob;
                const float64_pair_t of = v_convert_bf16_to_f32_all_b(ob);
                sq = v_f32_mac_b(of.v1, of.v1, v_f32_mac_b(of.v2, of.v2, sq));
            } else {
                if (emit_bf16) v_bf16_st_tnsr(xc, out_bf16, ob);
                if (emit_q8) {
                    m15_dgc_buf[cg] = ob;
                    const float64_pair_t of = v_convert_bf16_to_f32_all_b(ob);
                    amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(of.v1), v_f32_abs_b(of.v2)));
                }
            }
        }
        if (do_next_norm) {
            const float64 r = m5_rsqrt64(m5_r_sum64(sq) * inv_h + eps);
            amax = (float64)0.0f;
            #pragma loop_unroll(1)
            for (int cg = 0; cg < NV; ++cg) {
                const int col = cg << 7;
                int5 wc = {col, 0, 0, 0, 0};
                const float64_pair_t nw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w, SW_L0CS));
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(m15_dgc_buf[cg]);
                float64_pair_t yn = {xf.v1 * r * nw.v1, xf.v2 * r * nw.v2};
                const bfloat128 yb = v_convert_f32_to_bf16_all_b(yn);
                if (emit_bf16) {
                    int5 oc = {col, b, 0, 0, 0};
                    v_bf16_st_tnsr(oc, out_bf16, yb);
                }
                if (emit_q8) {
                    m15_dgc_buf[cg] = yb;
                    const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
                    amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(yf.v1), v_f32_abs_b(yf.v2)));
                }
            }
        }
        if (emit_q8) {
            const float64 sc_v = (m5_r_max64(amax) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_s = m15_recip_fast64(sc_v);
            int5 scc = {0, b, 0, 0, 0};
            v_f32_st_tnsr(scc, out_sc, sc_v);
            #pragma loop_unroll(1)
            for (int cg = 0; cg < NV; cg += 2) {
                const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(m15_dgc_buf[cg]);
                const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(m15_dgc_buf[cg + 1]);
                float64_pair_t q0 = {y0.v1 * inv_s, y0.v2 * inv_s};
                float64_pair_t q1 = {y1.v1 * inv_s, y1.v2 * inv_s};
                int5 oc = {cg << 7, b, 0, 0, 0};
                bfloat128_pair_t bp = {v_convert_f32_to_bf16_all_b(q0), v_convert_f32_to_bf16_all_b(q1)};
                v_f8_st_tnsr(oc, out_f8, v_convert_bf16_to_f8_all_b(bp, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            }
        }
    }
}
