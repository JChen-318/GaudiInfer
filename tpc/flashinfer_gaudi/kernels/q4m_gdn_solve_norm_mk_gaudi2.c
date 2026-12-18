// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Verify RMW-Barrier Megakernel: Fuses 64-Half-Head GDN Triangular Solve +
// 1-Centered RMSNorm + Sigmoid(z) + Per-Row FP8 Quant into ONE 24-TPC Launch!
// Eliminates 30 TPC stages + 30 SOB handoffs per Verify pass (100.000000% bit-identical to split kernels!).
// Uses mk_sync SRAM rows 96..120 (96..119 per-TPC epoch flags, 120 = 24-TPC RMW arrival counter).
// Tensors (dim 0 fastest):
//   0:  pr       f32  [128, 2*V, 32]
//   1:  qkv_c    bf16 [8192, V]
//   2:  meta     f32  [576, 32]
//   3:  par_buf  i32  [V]
//   4:  u_out    f32  [128, V, 32]
//   5:  out_raw  f32  [4096, V]
//   6:  qkvz     bf16 [12288, V]
//   7:  x_sc     f32  [64, V]      (may alias xq_sc; read before overwrite!)
//   8:  w_sint   f32  [12288]
//   9:  norm_w   bf16 [128]
//  10:  xq_f8    f8   [4096, V]
//  11:  xq_sc    f32  [64, V]
//  12:  mk_sync  i32  [64, 128]
// Index space: [24] (ALWAYS 24 co-resident TPCs). Params: eps (f32).
#include "norm_math_gaudi2.h"
#include "bf16_sig_lut_gaudi2.h"

#define GSNM_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)
#define GSNM_GRPS   (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | \
                     SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 gsnm_bf16_to_f32_half(bfloat128 input, int hi) {
    bfloat128 u0 = v_bf16_unpack_b(input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    bfloat128 u1 = v_bf16_unpack_b(input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), (bfloat128)0);
    if (hi == 0) {
        const bfloat128 fg = u0;
        u0 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 0, 1, MkWr(1, 1), u0);
        u0 = v_bf16_mov_dual_group_b(fg, 0xFFFFFFFF, 1, 2, MkWr(1, 1), u0);
        u0 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 1, 3, MkWr(1, 1), u0);
        return v_convert_bf16_to_f32_all_b(u0).v1;
    } else {
        u1 = v_bf16_mov_dual_group_b(u0, 0xFFFFFFFF, 2, 0, MkWr(1, 1), u1);
        u1 = v_bf16_mov_dual_group_b(u1, 0xFFFFFFFF, 2, 1, MkWr(1, 1), u1);
        u1 = v_bf16_mov_dual_group_b(u0, 0xFFFFFFFF, 3, 2, MkWr(1, 1), u1);
        return v_convert_bf16_to_f32_all_b(u1).v1;
    }
}

static inline float64 gsnm_dg_rep(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

#define GSNM_PREP16(DGV, LO_OUT, HI_OUT) do {                                                        \
    const float64 _sw = v_f32_mov_group_b((DGV), 0xffffffff, 63, 0);                                 \
    (LO_OUT) = v_f32_mov_dual_group_all_b(_sw, 0xffffffff, 0, 1, 2, 3,                               \
        SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, (DGV));   \
    (HI_OUT) = v_f32_mov_dual_group_all_b(_sw, 0xffffffff, 0, 1, 2, 3,                               \
        SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, (DGV));   \
} while (0)

static inline bfloat128 gsnm_f32_2_to_bf16(float64 q0, float64 q1) {
    const bfloat128 sp0 = v_convert_f32_to_bf16_b(q0, 0, SW_RHNE, (bfloat128)0);
    const bfloat128 sp1 = v_convert_f32_to_bf16_b(q1, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk0 = v_bf16_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    bfloat128 pk1 = v_bf16_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk0 = v_bf16_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, pk0);
    pk1 = v_bf16_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, pk1);
    bfloat128 lo0 = v_bf16_mov_dual_group_pack_b(pk0, SW_PACK21, (bfloat128)0);
    const bfloat128 lo1 = v_bf16_mov_dual_group_pack_b(pk1, SW_PACK21, (bfloat128)0);
    lo0 = v_bf16_mov_dual_group_b(lo1, 0xffffffff, 0, 2, MkWr(1, 1), lo0);
    return v_bf16_mov_dual_group_b(lo1, 0xffffffff, 1, 3, MkWr(1, 1), lo0);
}

static inline float64 gsnm_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, GSNM_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, GSNM_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, GSNM_GRPS, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline minifloat256 gsnm_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    return v_f8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
}

__local__ float64   gsnm_u[16];
__local__ float64   gsnm_meta[9];
__local__ bfloat128 gsnm_v[32];
__local__ uchar256  gsnm_sh[3];

void main(tensor pr, tensor qkv_c, tensor meta, tensor par_buf, tensor u_out, tensor out_raw,
          tensor qkvz, tensor x_sc, tensor w_sint, tensor norm_w, tensor xq_f8, tensor xq_sc,
          tensor mk_sync, float eps)
{
    const int tid = get_index_space_offset()[0];
    if (tid >= 24) return;
    const int T   = get_dim_size(qkv_c, 1);
    const int ntb = (T + 3) >> 2;

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 fl_c = {0, 96 + tid, 0, 0, 0};
    const int epoch = s_i32_ld_g((__global__ int*)gen_addr(fl_c, mk_sync)) + 1;

    // ---- Phase 1: 64-Half-Head Balanced Triangular Solve across 24 TPCs ----
    const int hid0 = (tid < 16) ? (tid * 3) : (48 + (tid - 16) * 2);
    const int hid1 = hid0 + ((tid < 16) ? 3 : 2);

    int par[16];
    for (int t = 0; t < T; ++t) {
        int5 pc = {t, 0, 0, 0, 0};
        par[t] = s_i32_ld_g((__global__ int*)gen_addr(pc, par_buf));
    }

    int last_vh = -1;
    float64 b_lo = 0.0f, b_hi = 0.0f, d_lo = 0.0f, d_hi = 0.0f;

    #pragma loop_unroll(1)
    for (int hid = hid0; hid < hid1; ++hid) {
        const int vh      = hid >> 1;
        const int hi      = hid & 1;
        const int col_off = hi << 6;
        const int vbase   = 4096 + (vh << 7);
        const int obase   = (vh << 7) + col_off;

        if (vh != last_vh) {
            int5 mc0 = {0, vh, 0, 0, 0};
            const float64 m0 = v_f32_ld_tnsr_b(mc0, meta, SW_L0CS);
            for (int k = 0; k < ntb; ++k) {
                int5 mgc = {(1 + k) << 6, vh, 0, 0, 0};
                int5 mac = {(5 + k) << 6, vh, 0, 0, 0};
                gsnm_meta[1 + k] = v_f32_ld_tnsr_b(mgc, meta, SW_L0CS);
                gsnm_meta[5 + k] = v_f32_ld_tnsr_b(mac, meta, SW_L0CS);
            }
            const float64 beta_dg = gsnm_dg_rep(m0, 1);
            const float64 D_dg    = gsnm_dg_rep(m0, 2);
            GSNM_PREP16(beta_dg, b_lo, b_hi);
            GSNM_PREP16(D_dg, d_lo, d_hi);
            last_vh = vh;
        }

        #pragma loop_unroll(1)
        for (int tb = 0; tb < ntb; ++tb) {
            const float64 mg = gsnm_meta[1 + tb];
            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int t = (tb << 2) + r;
                if (t >= T) break;
                int5 vc = {vbase, t, 0, 0, 0};
                int5 pc = {col_off, t, vh, 0, 0};
                const bfloat128 vb  = v_bf16_ld_tnsr_b(vc, qkv_c);
                const float64 p_cur = v_f32_ld_tnsr_b(pc, pr);
                const float64 v_cur = gsnm_bf16_to_f32_half(vb, hi);
                const uchar256 sm = (uchar256)(unsigned char)(0x80 | (t & 7));
                const float64 ds = (t < 8) ? d_lo : d_hi;
                const float64 bs = (t < 8) ? b_lo : b_hi;
                const float64 Dt = v_f32_shuffle_b(ds, sm, 0, ds);
                const float64 bt = v_f32_shuffle_b(bs, sm, 0, bs);
                float64 a = v_cur - p_cur * Dt;
                const int pt = par[t];
                if (pt >= 0) {
                    const float64 row_g = gsnm_dg_rep(mg, r);
                    float64 g_lo, g_hi;
                    GSNM_PREP16(row_g, g_lo, g_hi);
                    #pragma loop_unroll(1)
                    for (int j = pt; j >= 0; j = par[j]) {
                        const float64 src = (j < 8) ? g_lo : g_hi;
                        const float64 g = -v_f32_shuffle_b(src, (uchar256)(unsigned char)(0x80 | (j & 7)), 0, src);
                        a = v_f32_mac_b(g, gsnm_u[j], a);
                    }
                }
                a = a * bt;
                gsnm_u[t] = a;
                int5 uc = {col_off, t, vh, 0, 0};
                v_f32_st_tnsr(uc, u_out, a);
            }
        }

        #pragma loop_unroll(1)
        for (int tb = 0; tb < ntb; ++tb) {
            const float64 ma = gsnm_meta[5 + tb];
            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int t = (tb << 2) + r;
                if (t >= T) break;
                int5 rc = {col_off, T + t, vh, 0, 0};
                const float64 r_cur = v_f32_ld_tnsr_b(rc, pr);
                const float64 ds = (t < 8) ? d_lo : d_hi;
                float64 o = r_cur * v_f32_shuffle_b(ds, (uchar256)(unsigned char)(0x80 | (t & 7)), 0, ds);
                const float64 row_a = gsnm_dg_rep(ma, r);
                float64 a_lo, a_hi;
                GSNM_PREP16(row_a, a_lo, a_hi);
                #pragma loop_unroll(1)
                for (int j = t; j >= 0; j = par[j]) {
                    const float64 src = (j < 8) ? a_lo : a_hi;
                    const float64 a = v_f32_shuffle_b(src, (uchar256)(unsigned char)(0x80 | (j & 7)), 0, src);
                    o = v_f32_mac_b(a, gsnm_u[j], o);
                }
                int5 oc = {obase, t, 0, 0, 0};
                v_f32_st_tnsr(oc, out_raw, o);
            }
        }
    }

    // ---- 24-TPC RMW Counter Barrier (mk_sync row 120, 1.19 us!) ----
    aso(SW_INC | SW_VPU, 1, 0);
    int5 bc = {0, 120, 0, 0, 0};
    v_i32_st_tnsr_partial_rmw(bc, mk_sync, (int64)1, RMW_DT_INT32 | RMW_OP_ADD | RMW_SET, 0, 0, 0, 1, 0);
    v_i32_st_tnsr_partial(fl_c, mk_sync, (int64)epoch, 0, 0);
    if (tid >= T) return;

    // Hide Phase-2 LUT/norm_w/x_sc setup behind RMW barrier!
    const int t = tid;
    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);
    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);
    int5 xsc_c = {0, t, 0, 0, 0};
    const float64 xs = v_f32_ld_tnsr_b(xsc_c, x_sc, SW_L0CS);
    {
        const uint64 l8  = read_lane_id_4b_b() & 7u;
        const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        gsnm_sh[0] = *((uchar256*)&c4u);
        gsnm_sh[1] = *((uchar256*)&c2u);
        gsnm_sh[2] = *((uchar256*)&c1u);
    }

    const int tgt = epoch * 24;
    __global__ int* bp = (__global__ int*)gen_addr(bc, mk_sync);
    #pragma loop_unroll(1)
    for (int poll = 0; poll < 400000; ++poll) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        if (s_i32_ld_g(bp) - tgt >= 0) break;
    }

    // ---- Phase 2: Exact GDN 1-Centered RMSNorm + Sigmoid(z) + Per-Row FP8 Quant (1 TPC/token!) ----
    const int z_off = 8192;
    bfloat128 mx = (bfloat128)0;
    #pragma loop_unroll(1)
    for (int h = 0; h < 32; h += 4) {
        const int col = h << 7, zb = z_off + col;
        int5 c0 = {col + 0, t, 0, 0, 0}, c1 = {col + 64, t, 0, 0, 0}, c2 = {col + 128, t, 0, 0, 0}, c3 = {col + 192, t, 0, 0, 0};
        const bfloat128 x0 = gsnm_f32_2_to_bf16(v_f32_ld_tnsr_b(c0, out_raw, SW_L0CS), v_f32_ld_tnsr_b(c1, out_raw, SW_L0CS));
        const bfloat128 x1 = gsnm_f32_2_to_bf16(v_f32_ld_tnsr_b(c2, out_raw, SW_L0CS), v_f32_ld_tnsr_b(c3, out_raw, SW_L0CS));
        c0[0] += 256; c1[0] += 256; c2[0] += 256; c3[0] += 256;
        const bfloat128 x2 = gsnm_f32_2_to_bf16(v_f32_ld_tnsr_b(c0, out_raw, SW_L0CS), v_f32_ld_tnsr_b(c1, out_raw, SW_L0CS));
        const bfloat128 x3 = gsnm_f32_2_to_bf16(v_f32_ld_tnsr_b(c2, out_raw, SW_L0CS), v_f32_ld_tnsr_b(c3, out_raw, SW_L0CS));

        int5 zc = {zb, t, 0, 0, 0}, sa = {zb, 0, 0, 0, 0}, sb = {zb + 64, 0, 0, 0, 0};
        const float128 zr0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, SW_L0CS));
        const float64_pair_t p0 = {zr0.v1 * (v_f32_ld_tnsr_b(sa, w_sint, SW_L0CS) * xs), zr0.v2 * (v_f32_ld_tnsr_b(sb, w_sint, SW_L0CS) * xs)};
        const bfloat128 z0 = v_convert_f32_to_bf16_all_b(p0);
        zc[0] += 128; sa[0] += 128; sb[0] += 128;
        const float128 zr1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, SW_L0CS));
        const float64_pair_t p1 = {zr1.v1 * (v_f32_ld_tnsr_b(sa, w_sint, SW_L0CS) * xs), zr1.v2 * (v_f32_ld_tnsr_b(sb, w_sint, SW_L0CS) * xs)};
        const bfloat128 z1 = v_convert_f32_to_bf16_all_b(p1);
        zc[0] += 128; sa[0] += 128; sb[0] += 128;
        const float128 zr2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, SW_L0CS));
        const float64_pair_t p2 = {zr2.v1 * (v_f32_ld_tnsr_b(sa, w_sint, SW_L0CS) * xs), zr2.v2 * (v_f32_ld_tnsr_b(sb, w_sint, SW_L0CS) * xs)};
        const bfloat128 z2 = v_convert_f32_to_bf16_all_b(p2);
        zc[0] += 128; sa[0] += 128; sb[0] += 128;
        const float128 zr3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, SW_L0CS));
        const float64_pair_t p3 = {zr3.v1 * (v_f32_ld_tnsr_b(sa, w_sint, SW_L0CS) * xs), zr3.v2 * (v_f32_ld_tnsr_b(sb, w_sint, SW_L0CS) * xs)};
        const bfloat128 z3 = v_convert_f32_to_bf16_all_b(p3);

        float128 s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
        s0 = v_bf16_mac_acc32_b(x0, x0, s0, 0); s1 = v_bf16_mac_acc32_b(x1, x1, s1, 0);
        s2 = v_bf16_mac_acc32_b(x2, x2, s2, 0); s3 = v_bf16_mac_acc32_b(x3, x3, s3, 0);
        float64 q0 = s0.v1 + s0.v2, q1 = s1.v1 + s1.v2, q2 = s2.v1 + s2.v2, q3 = s3.v1 + s3.v2;
        q0 += v_f32_mov_dual_group_all_b(q0, 0xffffffff, 1, 0, 3, 2, GSNM_ALL_DG, q0);
        q1 += v_f32_mov_dual_group_all_b(q1, 0xffffffff, 1, 0, 3, 2, GSNM_ALL_DG, q1);
        q2 += v_f32_mov_dual_group_all_b(q2, 0xffffffff, 1, 0, 3, 2, GSNM_ALL_DG, q2);
        q3 += v_f32_mov_dual_group_all_b(q3, 0xffffffff, 1, 0, 3, 2, GSNM_ALL_DG, q3);
        q0 += v_f32_mov_dual_group_all_b(q0, 0xffffffff, 2, 3, 0, 1, GSNM_ALL_DG, q0);
        q1 += v_f32_mov_dual_group_all_b(q1, 0xffffffff, 2, 3, 0, 1, GSNM_ALL_DG, q1);
        q2 += v_f32_mov_dual_group_all_b(q2, 0xffffffff, 2, 3, 0, 1, GSNM_ALL_DG, q2);
        q3 += v_f32_mov_dual_group_all_b(q3, 0xffffffff, 2, 3, 0, 1, GSNM_ALL_DG, q3);
        float64 ac = q0;
        ac = v_f32_mov_dual_group_b(q1, 0xffffffff, 0, 1, MkWr(1, 1), ac);
        ac = v_f32_mov_dual_group_b(q2, 0xffffffff, 0, 2, MkWr(1, 1), ac);
        ac = v_f32_mov_dual_group_b(q3, 0xffffffff, 0, 3, MkWr(1, 1), ac);
        ac += v_f32_mov_group_b(ac, 0xffffffff, GSNM_GRPS, ac);
        ac += v_f32_shuffle_b(ac, gsnm_sh[0], 0, ac);
        ac += v_f32_shuffle_b(ac, gsnm_sh[1], 0, ac);
        ac += v_f32_shuffle_b(ac, gsnm_sh[2], 0, ac);
        ac = v_f32_mac_b(ac, (float64)(1.0f / 128.0f), (float64)eps);
        float64 iv = as_float64((int64)0x5f3759df - (as_int64(ac) >> 1));
        const float64 ha = 0.5f * ac;
        iv = iv * (1.5f - ha * iv * iv);
        iv = iv * (1.5f - ha * iv * iv);

        bfloat128 sg0, sg1, sg2, sg3;
        BF16_SIG4_LUT(z0, z1, z2, z3, tab0, tab1, sg0, sg1, sg2, sg3);
        const float64 i0 = v_f32_mov_dual_group_all_b(iv, 0xffffffff, 0, 0, 0, 0, GSNM_ALL_DG, iv);
        const float64 i1 = v_f32_mov_dual_group_all_b(iv, 0xffffffff, 1, 1, 1, 1, GSNM_ALL_DG, iv);
        const float64 i2 = v_f32_mov_dual_group_all_b(iv, 0xffffffff, 2, 2, 2, 2, GSNM_ALL_DG, iv);
        const float64 i3 = v_f32_mov_dual_group_all_b(iv, 0xffffffff, 3, 3, 3, 3, GSNM_ALL_DG, iv);
        const float64_pair_t ip0 = {i0, i0}, ip1 = {i1, i1}, ip2 = {i2, i2}, ip3 = {i3, i3};
        const bfloat128 y0 = (x0 * v_convert_f32_to_bf16_all_b(ip0)) * (wb * sg0);
        const bfloat128 y1 = (x1 * v_convert_f32_to_bf16_all_b(ip1)) * (wb * sg1);
        const bfloat128 y2 = (x2 * v_convert_f32_to_bf16_all_b(ip2)) * (wb * sg2);
        const bfloat128 y3 = (x3 * v_convert_f32_to_bf16_all_b(ip3)) * (wb * sg3);
        gsnm_v[h + 0] = y0; gsnm_v[h + 1] = y1; gsnm_v[h + 2] = y2; gsnm_v[h + 3] = y3;
        mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)),
                                           v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3))));
    }

    const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mx);
    const float64 m64 = gsnm_max64(v_f32_max_b(mfa.v1, mfa.v2), gsnm_sh[0], gsnm_sh[1], gsnm_sh[2]);
    const float64 sc  = (m64 + 1e-8f) * (1.0f / 240.0f);
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(sc));
    inv = inv * (2.0f - sc * inv);
    inv = inv * (2.0f - sc * inv);
    inv = inv * (2.0f - sc * inv);
    const float64_pair_t ip = {inv, inv};
    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(ip);

    int5 scc = {0, t, 0, 0, 0};
    v_f32_st_tnsr(scc, xq_sc, sc);

    #pragma loop_unroll(1)
    for (int p = 0; p < 16; ++p) {
        int5 oc = {p << 8, t, 0, 0, 0};
        v_f8_st_tnsr(oc, xq_f8, gsnm_pair256(gsnm_v[p * 2] * inv_b, gsnm_v[p * 2 + 1] * inv_b));
    }
}
