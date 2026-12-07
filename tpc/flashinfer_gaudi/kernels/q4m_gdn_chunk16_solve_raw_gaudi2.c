// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Direct Verify 64-Half-Head Balanced Chunkwise-16 GDN Triangular Solve (Raw F32 Out)!
// Compact ~7 KiB .text (0 spills!), pre-expanded D_lo/D_hi/b_lo/b_hi (1-cycle shuffle!), half-only bf16->f32 linear!
// Tensors (dim 0 fastest):
//   0: pr       f32  [128, 2*V, 32]
//   1: qkv_c    bf16 [8192, V]
//   2: meta     f32  [576, 32]
//   3: par_buf  i32  [V]
//   4: u_out    f32  [128, V, 32]
//   5: out_raw  f32  [4096, V]
// Index space: [64] (2 half-heads per head across 24 TPCs). Params: none.
#include "norm_math_gaudi2.h"

static inline float64 cs16r_bf16_to_f32_half(bfloat128 input, int hi) {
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

static inline float64 cs16r_dg_rep(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    return v_f32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

#define CS16R_PREP16(DGV, LO_OUT, HI_OUT) do {                                                      \
    const float64 _sw = v_f32_mov_group_b((DGV), 0xffffffff, 63, 0);                                \
    (LO_OUT) = v_f32_mov_dual_group_all_b(_sw, 0xffffffff, 0, 1, 2, 3,                              \
        SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, (DGV));  \
    (HI_OUT) = v_f32_mov_dual_group_all_b(_sw, 0xffffffff, 0, 1, 2, 3,                              \
        SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, (DGV));  \
} while (0)

__local__ float64 cs16r_u[16];
__local__ float64 cs16r_meta[9];

void main(tensor pr, tensor qkv_c, tensor meta, tensor par_buf, tensor u_out, tensor out_raw)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int T      = get_dim_size(qkv_c, 1);
    const int ntb    = (T + 3) >> 2;
    const int v_off  = 4096;

    int par[16];
    for (int t = 0; t < T; ++t) {
        int5 pc = {t, 0, 0, 0, 0};
        par[t] = s_i32_ld_g((__global__ int*)gen_addr(pc, par_buf));
    }

    int last_vh = -1;
    float64 b_lo = 0.0f, b_hi = 0.0f, d_lo = 0.0f, d_hi = 0.0f;

    #pragma loop_unroll(1)
    for (int hid = start[0]; hid < end[0]; ++hid) {
        const int vh      = hid >> 1;
        const int hi      = hid & 1;
        const int col_off = hi << 6;
        const int vbase   = v_off + (vh << 7);
        const int obase   = (vh << 7) + col_off;

        // Reuse meta + pre-expanded b_lo/b_hi/d_lo/d_hi across adjacent (lo, hi) half-heads of same vh!
        if (vh != last_vh) {
            int5 mc0 = {0, vh, 0, 0, 0};
            const float64 m0 = v_f32_ld_tnsr_b(mc0, meta, SW_L0CS);
            for (int k = 0; k < ntb; ++k) {
                int5 mgc = {(1 + k) << 6, vh, 0, 0, 0};
                int5 mac = {(5 + k) << 6, vh, 0, 0, 0};
                cs16r_meta[1 + k] = v_f32_ld_tnsr_b(mgc, meta, SW_L0CS);
                cs16r_meta[5 + k] = v_f32_ld_tnsr_b(mac, meta, SW_L0CS);
            }
            const float64 beta_dg = cs16r_dg_rep(m0, 1);
            const float64 D_dg    = cs16r_dg_rep(m0, 2);
            CS16R_PREP16(beta_dg, b_lo, b_hi);
            CS16R_PREP16(D_dg, d_lo, d_hi);
            last_vh = vh;
        }

        // Pass 1: Triangular solve for u_out[col_off..col_off+63, t, vh]
        #pragma loop_unroll(1)
        for (int tb = 0; tb < ntb; ++tb) {
            const float64 mg = cs16r_meta[1 + tb];
            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int t = (tb << 2) + r;
                if (t >= T) break;
                int5 vc = {vbase, t, 0, 0, 0};
                int5 pc = {col_off, t, vh, 0, 0};
                const bfloat128 vb  = v_bf16_ld_tnsr_b(vc, qkv_c);
                const float64 p_cur = v_f32_ld_tnsr_b(pc, pr);
                const float64 v_cur = cs16r_bf16_to_f32_half(vb, hi);
                const uchar256 sm = (uchar256)(unsigned char)(0x80 | (t & 7));
                const float64 ds = (t < 8) ? d_lo : d_hi;
                const float64 bs = (t < 8) ? b_lo : b_hi;
                const float64 Dt = v_f32_shuffle_b(ds, sm, 0, ds);
                const float64 bt = v_f32_shuffle_b(bs, sm, 0, bs);
                float64 a = v_cur - p_cur * Dt;
                const int pt = par[t];
                if (pt >= 0) {
                    const float64 row_g = cs16r_dg_rep(mg, r);
                    float64 g_lo, g_hi;
                    CS16R_PREP16(row_g, g_lo, g_hi);
                    #pragma loop_unroll(1)
                    for (int j = pt; j >= 0; j = par[j]) {
                        const float64 src = (j < 8) ? g_lo : g_hi;
                        const float64 g = -v_f32_shuffle_b(src, (uchar256)(unsigned char)(0x80 | (j & 7)), 0, src);
                        a = v_f32_mac_b(g, cs16r_u[j], a);
                    }
                }
                a = a * bt;
                cs16r_u[t] = a;
                int5 uc = {col_off, t, vh, 0, 0};
                v_f32_st_tnsr(uc, u_out, a);
            }
        }

        // Pass 2: Raw F32 output out_raw[obase..obase+63, t] (exact 256B cache line, ZERO RMW races!)
        #pragma loop_unroll(1)
        for (int tb = 0; tb < ntb; ++tb) {
            const float64 ma = cs16r_meta[5 + tb];
            #pragma loop_unroll(1)
            for (int r = 0; r < 4; ++r) {
                const int t = (tb << 2) + r;
                if (t >= T) break;
                int5 rc = {col_off, T + t, vh, 0, 0};
                const float64 r_cur = v_f32_ld_tnsr_b(rc, pr);
                const float64 ds = (t < 8) ? d_lo : d_hi;
                float64 o = r_cur * v_f32_shuffle_b(ds, (uchar256)(unsigned char)(0x80 | (t & 7)), 0, ds);
                const float64 row_a = cs16r_dg_rep(ma, r);
                float64 a_lo, a_hi;
                CS16R_PREP16(row_a, a_lo, a_hi);
                #pragma loop_unroll(1)
                for (int j = t; j >= 0; j = par[j]) {
                    const float64 src = (j < 8) ? a_lo : a_hi;
                    const float64 a = v_f32_shuffle_b(src, (uchar256)(unsigned char)(0x80 | (j & 7)), 0, src);
                    o = v_f32_mac_b(a, cs16r_u[j], o);
                }
                int5 oc = {obase, t, 0, 0, 0};
                v_f32_st_tnsr(oc, out_raw, o);
            }
        }
    }
}
