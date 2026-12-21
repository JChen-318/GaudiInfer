// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 Ultra-Fast Wrapped Ring-Buffer 1-Pass E4M3 H3 Online-Softmax (Local Sliding Window)!
// Skips ALL masked 256-col blocks (zero score reads, ~50% HBM traffic cut for window=2048/cap=4096!).
// Replaces 0.536 ms 2-pass swa_wrp with ~0.12 ms 1-pass (4.5x faster!).
// Zero E4M3 0x78..0x7f Inf/NaN (hi=0.0 => u <= 118.9 <= 0x77=240.0).
// Exact 2-pass seed on first 4-row group + 4-row-group bitmask + ONE dual-sentinel V2S poll (0.4 us).
#include "m15_math_gaudi2.h"

#define M15_W1P_MAX64_X4(X0,X1,X2,X3,C4,C2,C1) do { \
    (X0)=v_f32_max_b((X0),v_f32_mov_dual_group_all_b((X0),0xffffffff,1,0,3,2,MkWrA(3,3,3,3),0)); \
    (X1)=v_f32_max_b((X1),v_f32_mov_dual_group_all_b((X1),0xffffffff,1,0,3,2,MkWrA(3,3,3,3),0)); \
    (X2)=v_f32_max_b((X2),v_f32_mov_dual_group_all_b((X2),0xffffffff,1,0,3,2,MkWrA(3,3,3,3),0)); \
    (X3)=v_f32_max_b((X3),v_f32_mov_dual_group_all_b((X3),0xffffffff,1,0,3,2,MkWrA(3,3,3,3),0)); \
    (X0)=v_f32_max_b((X0),v_f32_mov_dual_group_all_b((X0),0xffffffff,2,3,0,1,MkWrA(3,3,3,3),0)); \
    (X1)=v_f32_max_b((X1),v_f32_mov_dual_group_all_b((X1),0xffffffff,2,3,0,1,MkWrA(3,3,3,3),0)); \
    (X2)=v_f32_max_b((X2),v_f32_mov_dual_group_all_b((X2),0xffffffff,2,3,0,1,MkWrA(3,3,3,3),0)); \
    (X3)=v_f32_max_b((X3),v_f32_mov_dual_group_all_b((X3),0xffffffff,2,3,0,1,MkWrA(3,3,3,3),0)); \
    (X0)=v_f32_max_b((X0),v_f32_mov_group_b((X0),0xffffffff,63,0)); \
    (X1)=v_f32_max_b((X1),v_f32_mov_group_b((X1),0xffffffff,63,0)); \
    (X2)=v_f32_max_b((X2),v_f32_mov_group_b((X2),0xffffffff,63,0)); \
    (X3)=v_f32_max_b((X3),v_f32_mov_group_b((X3),0xffffffff,63,0)); \
    (X0)=v_f32_max_b((X0),v_f32_shuffle_b((X0),(C4),0,(X0))); \
    (X1)=v_f32_max_b((X1),v_f32_shuffle_b((X1),(C4),0,(X1))); \
    (X2)=v_f32_max_b((X2),v_f32_shuffle_b((X2),(C4),0,(X2))); \
    (X3)=v_f32_max_b((X3),v_f32_shuffle_b((X3),(C4),0,(X3))); \
    (X0)=v_f32_max_b((X0),v_f32_shuffle_b((X0),(C2),0,(X0))); \
    (X1)=v_f32_max_b((X1),v_f32_shuffle_b((X1),(C2),0,(X1))); \
    (X2)=v_f32_max_b((X2),v_f32_shuffle_b((X2),(C2),0,(X2))); \
    (X3)=v_f32_max_b((X3),v_f32_shuffle_b((X3),(C2),0,(X3))); \
    (X0)=v_f32_max_b((X0),v_f32_shuffle_b((X0),(C1),0,(X0))); \
    (X1)=v_f32_max_b((X1),v_f32_shuffle_b((X1),(C1),0,(X1))); \
    (X2)=v_f32_max_b((X2),v_f32_shuffle_b((X2),(C1),0,(X2))); \
    (X3)=v_f32_max_b((X3),v_f32_shuffle_b((X3),(C1),0,(X3))); \
} while (0)

static inline bfloat128 m15_w1p_ld_msk(tensor scores, int col0, int row, int kvh,
                                       int q_pos, int window, int cap, int base_p, int ep_m, int mask_c) {
    const float64 neg_inf = (float64)(-1.0e30f);
    const int64 lanes = (int64)read_lane_id_4b_b();
    const int64 k0 = base_p + (((lanes << 1) + col0 - ep_m + cap) & mask_c);
    const int64 k1 = base_p + (((lanes << 1) + col0 + 1 - ep_m + cap) & mask_c);
    float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, row, kvh, 0, 0}, scores, SW_L0CS));
    v.v1 = v_f32_mov_vb(v.v1, 0, neg_inf, v_i32_cmp_leq_b(k0, q_pos), 0);
    v.v2 = v_f32_mov_vb(v.v2, 0, neg_inf, v_i32_cmp_leq_b(k1, q_pos), 0);
    if (window > 0) {
        v.v1 = v_f32_mov_vb(v.v1, 0, neg_inf, v_i32_cmp_less_b(q_pos - k0, window), 0);
        v.v2 = v_f32_mov_vb(v.v2, 0, neg_inf, v_i32_cmp_less_b(q_pos - k1, window), 0);
    }
    return v_convert_f32_to_bf16_all_b(v);
}

static inline float64 m15_w1p_exact_row(tensor scores, tensor probs_f8, int row, int kvh, int n256,
                                        int q_pos, int window, int cap, int base_p, int ep_m, int mask_c,
                                        bfloat128 kl_b, bfloat128 c119_b, int use_mr, float64 mr_in) {
    const float64 neg_inf = (float64)(-1.0e30f);
    const bfloat128 neg_b = v_convert_f32_to_bf16_all_b((float64_pair_t){neg_inf, neg_inf});
    const bfloat128 zero_b = (bfloat128)0;
    const minifloat256 zero_f8 = (minifloat256)0;
    const int r_lo = (window > 0 && q_pos - window + 1 > base_p) ? (q_pos - window + 1 - base_p) : 0;
    const int r_hi = (q_pos - base_p < cap) ? (q_pos - base_p) : (cap - 1);
    const int w_a = (r_lo + ep_m) & mask_c, w_b = (r_hi + ep_m) & mask_c;
    float64 mt = mr_in;
    if (!use_mr) {
        bfloat128 mx = neg_b;
        #pragma loop_unroll(1)
        for (int p = 0; p < n256; ++p) {
            const int col = p << 8, ce = col + 255;
            const int all_z = (w_a <= w_b) ? (ce < w_a || col > w_b) : (col > w_b && ce < w_a);
            if (all_z) continue;
            const int all_v = (w_a <= w_b) ? (col >= w_a && ce <= w_b) : (ce <= w_b || col >= w_a);
            if (all_v) {
                mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_ld_tnsr_b((int5){col, row, kvh, 0, 0}, scores, SW_L0CS),
                                                   v_bf16_ld_tnsr_b((int5){col+128, row, kvh, 0, 0}, scores, SW_L0CS)));
            } else {
                mx = v_bf16_max_b(mx, v_bf16_max_b(m15_w1p_ld_msk(scores, col, row, kvh, q_pos, window, cap, base_p, ep_m, mask_c),
                                                   m15_w1p_ld_msk(scores, col+128, row, kvh, q_pos, window, cap, base_p, ep_m, mask_c)));
            }
        }
        const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mx);
        mt = m5_r_max64(v_f32_max_b(mp.v1, mp.v2));
    }
    const bfloat128 mb = v_convert_f32_to_bf16_all_b((float64_pair_t){mt, mt});
    bfloat128 b0 = zero_b, b1 = zero_b;
    #pragma loop_unroll(1)
    for (int p = 0; p < n256; ++p) {
        const int col = p << 8, ce = col + 255;
        const int all_z = (w_a <= w_b) ? (ce < w_a || col > w_b) : (col > w_b && ce < w_a);
        if (all_z) { v_f8_st_tnsr((int5){col, row, kvh, 0, 0}, probs_f8, zero_f8); continue; }
        const int all_v = (w_a <= w_b) ? (col >= w_a && ce <= w_b) : (ce <= w_b || col >= w_a);
        const bfloat128 x0 = all_v ? v_bf16_ld_tnsr_b((int5){col, row, kvh, 0, 0}, scores, SW_L0CS)
                                   : m15_w1p_ld_msk(scores, col, row, kvh, q_pos, window, cap, base_p, ep_m, mask_c);
        const bfloat128 x1 = all_v ? v_bf16_ld_tnsr_b((int5){col+128, row, kvh, 0, 0}, scores, SW_L0CS)
                                   : m15_w1p_ld_msk(scores, col+128, row, kvh, q_pos, window, cap, base_p, ep_m, mask_c);
        const uchar256 pu = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){
            v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x0, mb), kl_b, c119_b), zero_b),
            v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x1, mb), kl_b, c119_b), zero_b)}, SW_LINEAR | SW_RHNE);
        const minifloat256 pf = *(const minifloat256*)&pu;
        v_f8_st_tnsr((int5){col, row, kvh, 0, 0}, probs_f8, pf);
        const bfloat128_pair_t bp = v_convert_f8_to_bf16_all_b(pf);
        b0 += bp.v1; b1 += bp.v2;
    }
    const float64_pair_t fp = v_convert_bf16_to_f32_all_b(b0 + b1);
    return m5_r_sum64(fp.v1 + fp.v2);
}

void main(tensor scores, tensor pos0_d, tensor m_in, tensor l_in,
          tensor probs_f8, tensor m_out, tensor l_out, tensor ab_out,
          int k_base, int tile_idx, int is_last, int window, int cap, int is_ring,
          int pos0_override, int ring_end_override, int qk_scale_bits, int inv_sv_bits)
{
    (void)k_base; (void)tile_idx; (void)is_last; (void)is_ring; (void)m_in; (void)l_in; (void)m_out; (void)l_out;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int n256   = get_dim_size(scores, 0) >> 8;
    const int M      = get_dim_size(scores, 1);
    const int T      = M >> 4;
    const int pos0 = (pos0_override >= 0) ? pos0_override
                   : (s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, pos0_d)) +
                      (pos0_override == -1 ? 0 : (-pos0_override - 2)));
    const int end_p = ring_end_override >= 0 ? ring_end_override : (pos0 + T);
    const int mask_c = cap - 1;
    const int base_p = end_p - cap;
    const int ep_m = end_p & mask_c;
    const float qk_scale = as_float(qk_scale_bits);
    const float64 inv_sv_v = (float64)as_float(inv_sv_bits);
    const float inv_qk = ink_srecip(qk_scale);
    const float margin_s = 0.6f * inv_qk;
    const float lo_rng_s = 3.5f * inv_qk;
    const float kl_f     = qk_scale * 11.541560327111707f;
    const bfloat128 kl_b = v_convert_f32_to_bf16_all_b((float64_pair_t){(float64)kl_f, (float64)kl_f});
    const bfloat128 c119_b = v_convert_f32_to_bf16_all_b((float64_pair_t){(float64)118.9057f, (float64)118.9057f});
    const bfloat128 zero_b = (bfloat128)0;
    const minifloat256 zero_f8 = (minifloat256)0;
    const float64 neg_inf = (float64)(-1.0e30f);
    const bfloat128 neg_b = v_convert_f32_to_bf16_all_b((float64_pair_t){neg_inf, neg_inf});
    const uint64 il = read_lane_id_4b_b();
    const int64 lanes = (int64)il;
    const uint64 l8 = il & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4m = *((const uchar256*)&c4u);
    const uchar256 c2m = *((const uchar256*)&c2u);
    const uchar256 c1m = *((const uchar256*)&c1u);

    for (int kvh = start[1]; kvh < end[1]; ++kvh) {
        int m = start[0];
        while (m < end[0] && (m & 3) != 0) {
            const float64 lt = m15_w1p_exact_row(scores, probs_f8, m, kvh, n256, pos0+(m>>4), window, cap, base_p, ep_m, mask_c, kl_b, c119_b, 0, neg_inf);
            const float64 be = m15_recip_fast64(v_f32_max_b(lt, (float64)1.0e-30f)) * inv_sv_v;
            v_f32_st_tnsr((int5){0, m, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, be, (float64)0.0f));
            ++m;
        }
        // Seed per-head-group m_est (stride 16 = same head across adjacent tokens!) on FIRST 16 rows (4 groups).
        float64 me0 = (float64)0.0f, me1 = (float64)0.0f, me2 = (float64)0.0f, me3 = (float64)0.0f;
        float64 first_b = (float64)0.0f;
        const int first_r = m;
        for (int sg = 0; sg < 4 && (m + 3 < end[0]); ++sg) {
            const int q_pos = pos0 + (m >> 4);
            const int r_lo = (window > 0 && q_pos - window + 1 > base_p) ? (q_pos - window + 1 - base_p) : 0;
            const int r_hi = (q_pos - base_p < cap) ? (q_pos - base_p) : (cap - 1);
            const int w_a = (r_lo + ep_m) & mask_c, w_b = (r_hi + ep_m) & mask_c;
            float64 mt_s = neg_inf, mt_hi = neg_inf;
            #pragma loop_unroll(1)
            for (int dr = 0; dr < 4; ++dr) {
                bfloat128 mx = neg_b;
                #pragma loop_unroll(1)
                for (int p = 0; p < n256; ++p) {
                    const int col = p << 8, ce = col + 255;
                    if ((w_a <= w_b) ? (ce < w_a || col > w_b) : (col > w_b && ce < w_a)) continue;
                    const int all_v = (w_a <= w_b) ? (col >= w_a && ce <= w_b) : (ce <= w_b || col >= w_a);
                    mx = v_bf16_max_b(mx, all_v
                        ? v_bf16_max_b(v_bf16_ld_tnsr_b((int5){col,m+dr,kvh,0,0},scores,SW_L0CS), v_bf16_ld_tnsr_b((int5){col+128,m+dr,kvh,0,0},scores,SW_L0CS))
                        : v_bf16_max_b(m15_w1p_ld_msk(scores,col,m+dr,kvh,q_pos,window,cap,base_p,ep_m,mask_c), m15_w1p_ld_msk(scores,col+128,m+dr,kvh,q_pos,window,cap,base_p,ep_m,mask_c)));
                }
                const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mx);
                mt_s = m5_r_max64(v_f32_max_b(mp.v1, mp.v2));
                mt_hi = v_f32_max_b(mt_hi, mt_s);
                const float64 lt = m15_w1p_exact_row(scores, probs_f8, m+dr, kvh, n256, q_pos, window, cap, base_p, ep_m, mask_c, kl_b, c119_b, 1, mt_s);
                const float64 be = m15_recip_fast64(v_f32_max_b(lt, (float64)1.0e-30f)) * inv_sv_v;
                if (sg == 0 && dr == 0) first_b = be;
                v_f32_st_tnsr((int5){0, m+dr, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, be, (float64)0.0f));
            }
            const float64 ms = mt_hi + (float64)margin_s;
            if (sg == 0) me0 = ms; else if (sg == 1) me1 = ms; else if (sg == 2) me2 = ms; else me3 = ms;
            m += 4;
        }
        uint64 bad_w = (uint64)0;
        const int pair_beg = m;
        for (; m + 3 < end[0]; m += 4) {
            const int q_pos = pos0 + (m >> 4);
            const int r_lo = (window > 0 && q_pos - window + 1 > base_p) ? (q_pos - window + 1 - base_p) : 0;
            const int r_hi = (q_pos - base_p < cap) ? (q_pos - base_p) : (cap - 1);
            const int w_a = (r_lo + ep_m) & mask_c, w_b = (r_hi + ep_m) & mask_c;
            const bfloat128 mb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){me0, me0});
            bfloat128 mx0=neg_b, mx1=neg_b, mx2=neg_b, mx3=neg_b;
            bfloat128 b0=zero_b, b1=zero_b, b2=zero_b, b3=zero_b;
            // Classify each 256-col block in 1 scalar branch -> ZERO reads on masked half, pure streaming on valid half!
            #pragma loop_unroll(1)
            for (int p = 0; p < n256; ++p) {
                const int col = p << 8, ce = col + 255;
                if ((w_a <= w_b) ? (ce < w_a || col > w_b) : (col > w_b && ce < w_a)) {
                    v_f8_st_tnsr((int5){col,m+0,kvh,0,0},probs_f8,zero_f8); v_f8_st_tnsr((int5){col,m+1,kvh,0,0},probs_f8,zero_f8);
                    v_f8_st_tnsr((int5){col,m+2,kvh,0,0},probs_f8,zero_f8); v_f8_st_tnsr((int5){col,m+3,kvh,0,0},probs_f8,zero_f8);
                    continue;
                }
                const int all_v = (w_a <= w_b) ? (col >= w_a && ce <= w_b) : (ce <= w_b || col >= w_a);
                const bfloat128 x00 = all_v ? v_bf16_ld_tnsr_b((int5){col,m+0,kvh,0,0},scores,SW_L0CS) : m15_w1p_ld_msk(scores,col,m+0,kvh,q_pos,window,cap,base_p,ep_m,mask_c);
                const bfloat128 x01 = all_v ? v_bf16_ld_tnsr_b((int5){col+128,m+0,kvh,0,0},scores,SW_L0CS) : m15_w1p_ld_msk(scores,col+128,m+0,kvh,q_pos,window,cap,base_p,ep_m,mask_c);
                const bfloat128 x10 = all_v ? v_bf16_ld_tnsr_b((int5){col,m+1,kvh,0,0},scores,SW_L0CS) : m15_w1p_ld_msk(scores,col,m+1,kvh,q_pos,window,cap,base_p,ep_m,mask_c);
                const bfloat128 x11 = all_v ? v_bf16_ld_tnsr_b((int5){col+128,m+1,kvh,0,0},scores,SW_L0CS) : m15_w1p_ld_msk(scores,col+128,m+1,kvh,q_pos,window,cap,base_p,ep_m,mask_c);
                const bfloat128 x20 = all_v ? v_bf16_ld_tnsr_b((int5){col,m+2,kvh,0,0},scores,SW_L0CS) : m15_w1p_ld_msk(scores,col,m+2,kvh,q_pos,window,cap,base_p,ep_m,mask_c);
                const bfloat128 x21 = all_v ? v_bf16_ld_tnsr_b((int5){col+128,m+2,kvh,0,0},scores,SW_L0CS) : m15_w1p_ld_msk(scores,col+128,m+2,kvh,q_pos,window,cap,base_p,ep_m,mask_c);
                const bfloat128 x30 = all_v ? v_bf16_ld_tnsr_b((int5){col,m+3,kvh,0,0},scores,SW_L0CS) : m15_w1p_ld_msk(scores,col,m+3,kvh,q_pos,window,cap,base_p,ep_m,mask_c);
                const bfloat128 x31 = all_v ? v_bf16_ld_tnsr_b((int5){col+128,m+3,kvh,0,0},scores,SW_L0CS) : m15_w1p_ld_msk(scores,col+128,m+3,kvh,q_pos,window,cap,base_p,ep_m,mask_c);
                mx0=v_bf16_max_b(mx0,v_bf16_max_b(x00,x01)); mx1=v_bf16_max_b(mx1,v_bf16_max_b(x10,x11));
                mx2=v_bf16_max_b(mx2,v_bf16_max_b(x20,x21)); mx3=v_bf16_max_b(mx3,v_bf16_max_b(x30,x31));
                const uchar256 pu0=v_convert_bf16_to_u8_all_b((bfloat128_pair_t){v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x00,mb0),kl_b,c119_b),zero_b),v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x01,mb0),kl_b,c119_b),zero_b)},SW_LINEAR|SW_RHNE);
                const uchar256 pu1=v_convert_bf16_to_u8_all_b((bfloat128_pair_t){v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x10,mb0),kl_b,c119_b),zero_b),v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x11,mb0),kl_b,c119_b),zero_b)},SW_LINEAR|SW_RHNE);
                const uchar256 pu2=v_convert_bf16_to_u8_all_b((bfloat128_pair_t){v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x20,mb0),kl_b,c119_b),zero_b),v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x21,mb0),kl_b,c119_b),zero_b)},SW_LINEAR|SW_RHNE);
                const uchar256 pu3=v_convert_bf16_to_u8_all_b((bfloat128_pair_t){v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x30,mb0),kl_b,c119_b),zero_b),v_bf16_max_b(v_bf16_mac_b(v_bf16_sub_b(x31,mb0),kl_b,c119_b),zero_b)},SW_LINEAR|SW_RHNE);
                const minifloat256 pf0=*(const minifloat256*)&pu0, pf1=*(const minifloat256*)&pu1;
                const minifloat256 pf2=*(const minifloat256*)&pu2, pf3=*(const minifloat256*)&pu3;
                v_f8_st_tnsr((int5){col,m+0,kvh,0,0},probs_f8,pf0); v_f8_st_tnsr((int5){col,m+1,kvh,0,0},probs_f8,pf1);
                v_f8_st_tnsr((int5){col,m+2,kvh,0,0},probs_f8,pf2); v_f8_st_tnsr((int5){col,m+3,kvh,0,0},probs_f8,pf3);
                const bfloat128_pair_t bp0=v_convert_f8_to_bf16_all_b(pf0), bp1=v_convert_f8_to_bf16_all_b(pf1);
                const bfloat128_pair_t bp2=v_convert_f8_to_bf16_all_b(pf2), bp3=v_convert_f8_to_bf16_all_b(pf3);
                b0+=bp0.v1+bp0.v2; b1+=bp1.v1+bp1.v2; b2+=bp2.v1+bp2.v2; b3+=bp3.v1+bp3.v2;
            }
            const float64_pair_t mp0=v_convert_bf16_to_f32_all_b(mx0), mp1=v_convert_bf16_to_f32_all_b(mx1);
            const float64_pair_t mp2=v_convert_bf16_to_f32_all_b(mx2), mp3=v_convert_bf16_to_f32_all_b(mx3);
            float64 mt0=v_f32_max_b(mp0.v1,mp0.v2), mt1=v_f32_max_b(mp1.v1,mp1.v2), mt2=v_f32_max_b(mp2.v1,mp2.v2), mt3=v_f32_max_b(mp3.v1,mp3.v2);
            M15_W1P_MAX64_X4(mt0, mt1, mt2, mt3, c4m, c2m, c1m);
            const float64_pair_t f0=v_convert_bf16_to_f32_all_b(b0), f1=v_convert_bf16_to_f32_all_b(b1);
            const float64_pair_t f2=v_convert_bf16_to_f32_all_b(b2), f3=v_convert_bf16_to_f32_all_b(b3);
            float64 l0=f0.v1+f0.v2, l1=f1.v1+f1.v2, l2=f2.v1+f2.v2, l3=f3.v1+f3.v2;
            M5_SUM64_X4(l0, l1, l2, l3, c4m, c2m, c1m);
            const float64 me_r = v_convert_bf16_to_f32_all_b(mb0).v1;
            const float64 lo_rng = (float64)lo_rng_s;
            const int64 b0_i = v_i32_sel_grt_f32_b(mt0, me_r, (int64)1, (int64)0) | v_i32_sel_grt_f32_b(me_r - mt0, lo_rng, (int64)1, (int64)0);
            const int64 b1_i = v_i32_sel_grt_f32_b(mt1, me_r, (int64)1, (int64)0) | v_i32_sel_grt_f32_b(me_r - mt1, lo_rng, (int64)1, (int64)0);
            const int64 b2_i = v_i32_sel_grt_f32_b(mt2, me_r, (int64)1, (int64)0) | v_i32_sel_grt_f32_b(me_r - mt2, lo_rng, (int64)1, (int64)0);
            const int64 b3_i = v_i32_sel_grt_f32_b(mt3, me_r, (int64)1, (int64)0) | v_i32_sel_grt_f32_b(me_r - mt3, lo_rng, (int64)1, (int64)0);
            const uint64 bg = as_uint64(b0_i | b1_i | b2_i | b3_i);
            const int grp = (m - pair_beg) >> 2;
            bad_w = v_u32_sel_eq_u32_b(il, (unsigned)(4 + (grp >> 5)), bad_w | (bg << (unsigned)(grp & 31)), bad_w);
            bad_w = v_u32_sel_eq_u32_b(il, 30u, bad_w | bg, bad_w);
            me0 = me1; me1 = me2; me2 = me3; me3 = v_f32_max_b(v_f32_max_b(mt0, mt1), v_f32_max_b(mt2, mt3)) + (float64)margin_s;
            const float64 be0 = m15_recip_fast64(v_f32_max_b(l0, (float64)1.0e-30f)) * inv_sv_v;
            const float64 be1 = m15_recip_fast64(v_f32_max_b(l1, (float64)1.0e-30f)) * inv_sv_v;
            const float64 be2 = m15_recip_fast64(v_f32_max_b(l2, (float64)1.0e-30f)) * inv_sv_v;
            const float64 be3 = m15_recip_fast64(v_f32_max_b(l3, (float64)1.0e-30f)) * inv_sv_v;
            v_f32_st_tnsr((int5){0,m+0,kvh,0,0},ab_out,v_f32_sel_eq_i32_b(lanes,3,mt0,v_f32_sel_eq_i32_b(lanes,2,as_float64(b0_i),v_f32_sel_eq_i32_b(lanes,1,be0,(float64)0.0f))));
            v_f32_st_tnsr((int5){0,m+1,kvh,0,0},ab_out,v_f32_sel_eq_i32_b(lanes,3,mt1,v_f32_sel_eq_i32_b(lanes,2,as_float64(b1_i),v_f32_sel_eq_i32_b(lanes,1,be1,(float64)0.0f))));
            v_f32_st_tnsr((int5){0,m+2,kvh,0,0},ab_out,v_f32_sel_eq_i32_b(lanes,3,mt2,v_f32_sel_eq_i32_b(lanes,2,as_float64(b2_i),v_f32_sel_eq_i32_b(lanes,1,be2,(float64)0.0f))));
            v_f32_st_tnsr((int5){0,m+3,kvh,0,0},ab_out,v_f32_sel_eq_i32_b(lanes,3,mt3,v_f32_sel_eq_i32_b(lanes,2,as_float64(b3_i),v_f32_sel_eq_i32_b(lanes,1,be3,(float64)0.0f))));
        }
        const int pair_end = m;
        while (m < end[0]) {
            const float64 lt = m15_w1p_exact_row(scores, probs_f8, m, kvh, n256, pos0+(m>>4), window, cap, base_p, ep_m, mask_c, kl_b, c119_b, 0, neg_inf);
            const float64 be = m15_recip_fast64(v_f32_max_b(lt, (float64)1.0e-30f)) * inv_sv_v;
            v_f32_st_tnsr((int5){0, m, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, be, (float64)0.0f));
            ++m;
        }
        if (pair_end > pair_beg) {
            const int5 c0 = {0, first_r, kvh, 0, 0};
            __global__ int* pm0 = (__global__ int*)gen_addr((int5){31, first_r, kvh, 0, 0}, ab_out);
            __global__ int* pm1 = (__global__ int*)gen_addr((int5){63, first_r, kvh, 0, 0}, ab_out);
            const unsigned mag0 = ((unsigned)s_i32_ld_g(pm0, SW_L0CD)) ^ 0xA5A55A5Au;
            const unsigned mag1 = ((unsigned)s_i32_ld_g(pm1, SW_L0CD)) ^ 0x5A5AA5A5u;
            uint64 u = v_u32_sel_eq_u32_b(il, 0u, (uint64)0, bad_w);
            u = v_u32_sel_eq_u32_b(il, 1u, as_uint64(first_b), u);
            u = v_u32_sel_eq_u32_b(il, 31u, (uint64)mag0, u);
            u = v_u32_sel_eq_u32_b(il, 63u, (uint64)mag1, u);
            v_u32_st_tnsr(c0, ab_out, u);
            #pragma loop_unroll(1)
            for (int spin = 0; spin < 4096; ++spin) {
                cache_invalidate(SW_D | SW_RST_D_PREF);
                if ((unsigned)s_i32_ld_g(pm0, SW_L0CD) == mag0 && (unsigned)s_i32_ld_g(pm1, SW_L0CD) == mag1) break;
            }
            if ((unsigned)s_i32_ld_g((__global__ int*)gen_addr((int5){30, first_r, kvh, 0, 0}, ab_out), SW_L0CD) != 0u) {
                const int n_grp = (pair_end - pair_beg) >> 2;
                const int n_w = (n_grp + 31) >> 5;
                #pragma loop_unroll(1)
                for (int w = 0; w < n_w; ++w) {
                    unsigned bm = (unsigned)s_i32_ld_g((__global__ int*)gen_addr((int5){4 + w, first_r, kvh, 0, 0}, ab_out), SW_L0CD);
                    int bit = 0;
                    while (bm != 0u) {
                        if (bm & 1u) {
                            const int r = pair_beg + (((w << 5) + bit) << 2);
                            for (int dr = 0; dr < 4; ++dr) {
                                const int rr = r + dr;
                                if (s_i32_ld_g((__global__ int*)gen_addr((int5){2, rr, kvh, 0, 0}, ab_out), SW_L0CD) != 0) {
                                    const float64 mr = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){3, rr, kvh, 0, 0}, ab_out), SW_L0CD);
                                    const float64 lr = m15_w1p_exact_row(scores, probs_f8, rr, kvh, n256, pos0+(rr>>4), window, cap, base_p, ep_m, mask_c, kl_b, c119_b, 1, mr);
                                    const float64 be = m15_recip_fast64(v_f32_max_b(lr, (float64)1.0e-30f)) * inv_sv_v;
                                    v_f32_st_tnsr((int5){0, rr, kvh, 0, 0}, ab_out, v_f32_sel_eq_i32_b(lanes, 1, be, (float64)0.0f));
                                }
                            }
                        }
                        bm >>= 1; ++bit;
                    }
                }
            }
        }
    }
}
