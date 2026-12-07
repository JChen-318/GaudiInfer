// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Fused GDN 1-Centered RMSNorm + Sigmoid(z) + Per-Row FP8 Quant (replaces row_quant_f8 at ZERO extra launch!).
// Single unified 4-head loop keeps .text <= 10 KiB (fits cleanly in 16 KiB TPC L0 I-Cache, ZERO spills!).
// Tensors (dim 0 fastest):
//   0: out_raw   bf16 [4096, 1] (mode 0) OR f32 [4096, V] (mode 1)
//   1: part_buf  bf16 [128, 3, 8]
//   2: qkvz      bf16 [12288, T]
//   3: x_sc      f32  [64, T]      (may alias xq_sc; read upfront before overwrite!)
//   4: w_sint    f32  [12288]
//   5: norm_w    bf16 [128]
//   6: xq_f8     f8   [4096, T]
//   7: xq_sc     f32  [64, T]
// Index space: [T]. Params: eps (f32), mode (i32: 0=T1, 1=Verify).
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 gnsq_v[32];    // 8 KiB VLM (32 heads x 128 BF16)
__local__ uchar256  gnsq_sh[3];    // 768 B VLM (frees 3 VRF regs -> 0 spills!)

#define GNSQ_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)
#define GNSQ_GRPS   (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | \
                     SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline bfloat128 gnsq_f32_2_to_bf16(float64 q0, float64 q1) {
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

static inline float64 gnsq_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1) {
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, GNSQ_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, GNSQ_ALL_DG, x));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, GNSQ_GRPS, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline bfloat128 gnsq_or3_bf16(bfloat128 a, bfloat128 b, bfloat128 c) {
    const ushort128 ua = *((const ushort128*)&a);
    const ushort128 ub = *((const ushort128*)&b);
    const ushort128 uc = *((const ushort128*)&c);
    const ushort128 um = (ua | ub) | uc;
    return *((const bfloat128*)&um);
}

static inline minifloat256 gnsq_pair256(bfloat128 a, bfloat128 b) {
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

void main(tensor out_raw, tensor part_buf, tensor qkvz, tensor x_sc, tensor w_sint,
          tensor norm_w, tensor xq_f8, tensor xq_sc, float eps, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int z_off  = 8192;

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    int5 wc = {0, 0, 0, 0, 0};
    const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    gnsq_sh[0] = *((uchar256*)&c4u);
    gnsq_sh[1] = *((uchar256*)&c2u);
    gnsq_sh[2] = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        // Read x_sc[t] upfront in mode 1 (safe when x_sc aliases xq_sc!)
        float64 xs = (float64)1.0f;
        if (mode != 0) {
            int5 xsc_c = {0, t, 0, 0, 0};
            xs = v_f32_ld_tnsr_b(xsc_c, x_sc, SW_L0CS);
        }

        bfloat128 mx = (bfloat128)0;
        // Single compact 4-head loop: ONE PACK_SQ4 + ONE BF16_SIG4_LUT -> ~9 KiB total .text!
        #pragma loop_unroll(1)
        for (int h = 0; h < 32; h += 4) {
            const int col = h << 7, zb = z_off + col;
            bfloat128 x0, x1, x2, x3, z0, z1, z2, z3;

            if (mode == 0) {
                if (h < 24) {
                    int5 c0 = {col,       t, 0, 0, 0}, c1 = {col + 128, t, 0, 0, 0};
                    int5 c2 = {col + 256, t, 0, 0, 0}, c3 = {col + 384, t, 0, 0, 0};
                    x0 = v_bf16_ld_tnsr_b(c0, out_raw, SW_L0CS);
                    x1 = v_bf16_ld_tnsr_b(c1, out_raw, SW_L0CS);
                    x2 = v_bf16_ld_tnsr_b(c2, out_raw, SW_L0CS);
                    x3 = v_bf16_ld_tnsr_b(c3, out_raw, SW_L0CS);
                } else {
                    const int k = h - 24;
                    int5 p0a = {0, 0, k + 0, 0, 0}, p0b = {0, 1, k + 0, 0, 0}, p0c = {0, 2, k + 0, 0, 0};
                    int5 p1a = {0, 0, k + 1, 0, 0}, p1b = {0, 1, k + 1, 0, 0}, p1c = {0, 2, k + 1, 0, 0};
                    int5 p2a = {0, 0, k + 2, 0, 0}, p2b = {0, 1, k + 2, 0, 0}, p2c = {0, 2, k + 2, 0, 0};
                    int5 p3a = {0, 0, k + 3, 0, 0}, p3b = {0, 1, k + 3, 0, 0}, p3c = {0, 2, k + 3, 0, 0};
                    x0 = gnsq_or3_bf16(v_bf16_ld_tnsr_b(p0a, part_buf, SW_L0CS), v_bf16_ld_tnsr_b(p0b, part_buf, SW_L0CS), v_bf16_ld_tnsr_b(p0c, part_buf, SW_L0CS));
                    x1 = gnsq_or3_bf16(v_bf16_ld_tnsr_b(p1a, part_buf, SW_L0CS), v_bf16_ld_tnsr_b(p1b, part_buf, SW_L0CS), v_bf16_ld_tnsr_b(p1c, part_buf, SW_L0CS));
                    x2 = gnsq_or3_bf16(v_bf16_ld_tnsr_b(p2a, part_buf, SW_L0CS), v_bf16_ld_tnsr_b(p2b, part_buf, SW_L0CS), v_bf16_ld_tnsr_b(p2c, part_buf, SW_L0CS));
                    x3 = gnsq_or3_bf16(v_bf16_ld_tnsr_b(p3a, part_buf, SW_L0CS), v_bf16_ld_tnsr_b(p3b, part_buf, SW_L0CS), v_bf16_ld_tnsr_b(p3c, part_buf, SW_L0CS));
                }
                int5 z0c = {zb, t, 0, 0, 0}, z1c = {zb + 128, t, 0, 0, 0}, z2c = {zb + 256, t, 0, 0, 0}, z3c = {zb + 384, t, 0, 0, 0};
                z0 = v_bf16_ld_tnsr_b(z0c, qkvz, SW_L0CS); z1 = v_bf16_ld_tnsr_b(z1c, qkvz, SW_L0CS);
                z2 = v_bf16_ld_tnsr_b(z2c, qkvz, SW_L0CS); z3 = v_bf16_ld_tnsr_b(z3c, qkvz, SW_L0CS);
            } else {
                int5 c0 = {col + 0, t, 0, 0, 0}, c1 = {col + 64, t, 0, 0, 0}, c2 = {col + 128, t, 0, 0, 0}, c3 = {col + 192, t, 0, 0, 0};
                x0 = gnsq_f32_2_to_bf16(v_f32_ld_tnsr_b(c0, out_raw, SW_L0CS), v_f32_ld_tnsr_b(c1, out_raw, SW_L0CS));
                x1 = gnsq_f32_2_to_bf16(v_f32_ld_tnsr_b(c2, out_raw, SW_L0CS), v_f32_ld_tnsr_b(c3, out_raw, SW_L0CS));
                c0[0] += 256; c1[0] += 256; c2[0] += 256; c3[0] += 256;
                x2 = gnsq_f32_2_to_bf16(v_f32_ld_tnsr_b(c0, out_raw, SW_L0CS), v_f32_ld_tnsr_b(c1, out_raw, SW_L0CS));
                x3 = gnsq_f32_2_to_bf16(v_f32_ld_tnsr_b(c2, out_raw, SW_L0CS), v_f32_ld_tnsr_b(c3, out_raw, SW_L0CS));

                int5 zc = {zb, t, 0, 0, 0}, sa = {zb, 0, 0, 0, 0}, sb = {zb + 64, 0, 0, 0, 0};
                const float128 zr0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, SW_L0CS));
                const float64_pair_t p0 = {zr0.v1 * (v_f32_ld_tnsr_b(sa, w_sint, SW_L0CS) * xs), zr0.v2 * (v_f32_ld_tnsr_b(sb, w_sint, SW_L0CS) * xs)};
                z0 = v_convert_f32_to_bf16_all_b(p0);
                zc[0] += 128; sa[0] += 128; sb[0] += 128;
                const float128 zr1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, SW_L0CS));
                const float64_pair_t p1 = {zr1.v1 * (v_f32_ld_tnsr_b(sa, w_sint, SW_L0CS) * xs), zr1.v2 * (v_f32_ld_tnsr_b(sb, w_sint, SW_L0CS) * xs)};
                z1 = v_convert_f32_to_bf16_all_b(p1);
                zc[0] += 128; sa[0] += 128; sb[0] += 128;
                const float128 zr2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, SW_L0CS));
                const float64_pair_t p2 = {zr2.v1 * (v_f32_ld_tnsr_b(sa, w_sint, SW_L0CS) * xs), zr2.v2 * (v_f32_ld_tnsr_b(sb, w_sint, SW_L0CS) * xs)};
                z2 = v_convert_f32_to_bf16_all_b(p2);
                zc[0] += 128; sa[0] += 128; sb[0] += 128;
                const float128 zr3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz, SW_L0CS));
                const float64_pair_t p3 = {zr3.v1 * (v_f32_ld_tnsr_b(sa, w_sint, SW_L0CS) * xs), zr3.v2 * (v_f32_ld_tnsr_b(sb, w_sint, SW_L0CS) * xs)};
                z3 = v_convert_f32_to_bf16_all_b(p3);
            }

            float128 s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
            s0 = v_bf16_mac_acc32_b(x0, x0, s0, 0); s1 = v_bf16_mac_acc32_b(x1, x1, s1, 0);
            s2 = v_bf16_mac_acc32_b(x2, x2, s2, 0); s3 = v_bf16_mac_acc32_b(x3, x3, s3, 0);
            float64 q0 = s0.v1 + s0.v2, q1 = s1.v1 + s1.v2, q2 = s2.v1 + s2.v2, q3 = s3.v1 + s3.v2;
            q0 += v_f32_mov_dual_group_all_b(q0, 0xffffffff, 1, 0, 3, 2, GNSQ_ALL_DG, q0);
            q1 += v_f32_mov_dual_group_all_b(q1, 0xffffffff, 1, 0, 3, 2, GNSQ_ALL_DG, q1);
            q2 += v_f32_mov_dual_group_all_b(q2, 0xffffffff, 1, 0, 3, 2, GNSQ_ALL_DG, q2);
            q3 += v_f32_mov_dual_group_all_b(q3, 0xffffffff, 1, 0, 3, 2, GNSQ_ALL_DG, q3);
            q0 += v_f32_mov_dual_group_all_b(q0, 0xffffffff, 2, 3, 0, 1, GNSQ_ALL_DG, q0);
            q1 += v_f32_mov_dual_group_all_b(q1, 0xffffffff, 2, 3, 0, 1, GNSQ_ALL_DG, q1);
            q2 += v_f32_mov_dual_group_all_b(q2, 0xffffffff, 2, 3, 0, 1, GNSQ_ALL_DG, q2);
            q3 += v_f32_mov_dual_group_all_b(q3, 0xffffffff, 2, 3, 0, 1, GNSQ_ALL_DG, q3);
            float64 ac = q0;
            ac = v_f32_mov_dual_group_b(q1, 0xffffffff, 0, 1, MkWr(1, 1), ac);
            ac = v_f32_mov_dual_group_b(q2, 0xffffffff, 0, 2, MkWr(1, 1), ac);
            ac = v_f32_mov_dual_group_b(q3, 0xffffffff, 0, 3, MkWr(1, 1), ac);
            ac += v_f32_mov_group_b(ac, 0xffffffff, GNSQ_GRPS, ac);
            ac += v_f32_shuffle_b(ac, gnsq_sh[0], 0, ac);
            ac += v_f32_shuffle_b(ac, gnsq_sh[1], 0, ac);
            ac += v_f32_shuffle_b(ac, gnsq_sh[2], 0, ac);
            ac = v_f32_mac_b(ac, (float64)(1.0f / 128.0f), (float64)eps);
            float64 iv = as_float64((int64)0x5f3759df - (as_int64(ac) >> 1));
            const float64 ha = 0.5f * ac;
            iv = iv * (1.5f - ha * iv * iv);
            iv = iv * (1.5f - ha * iv * iv);

            bfloat128 sg0, sg1, sg2, sg3;
            BF16_SIG4_LUT(z0, z1, z2, z3, tab0, tab1, sg0, sg1, sg2, sg3);
            const float64 i0 = v_f32_mov_dual_group_all_b(iv, 0xffffffff, 0, 0, 0, 0, GNSQ_ALL_DG, iv);
            const float64 i1 = v_f32_mov_dual_group_all_b(iv, 0xffffffff, 1, 1, 1, 1, GNSQ_ALL_DG, iv);
            const float64 i2 = v_f32_mov_dual_group_all_b(iv, 0xffffffff, 2, 2, 2, 2, GNSQ_ALL_DG, iv);
            const float64 i3 = v_f32_mov_dual_group_all_b(iv, 0xffffffff, 3, 3, 3, 3, GNSQ_ALL_DG, iv);
            const float64_pair_t ip0 = {i0, i0}, ip1 = {i1, i1}, ip2 = {i2, i2}, ip3 = {i3, i3};
            const bfloat128 y0 = (x0 * v_convert_f32_to_bf16_all_b(ip0)) * (wb * sg0);
            const bfloat128 y1 = (x1 * v_convert_f32_to_bf16_all_b(ip1)) * (wb * sg1);
            const bfloat128 y2 = (x2 * v_convert_f32_to_bf16_all_b(ip2)) * (wb * sg2);
            const bfloat128 y3 = (x3 * v_convert_f32_to_bf16_all_b(ip3)) * (wb * sg3);
            gnsq_v[h + 0] = y0; gnsq_v[h + 1] = y1; gnsq_v[h + 2] = y2; gnsq_v[h + 3] = y3;
            mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)),
                                               v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3))));
        }

        const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mx);
        const float64 m64 = gnsq_max64(v_f32_max_b(mfa.v1, mfa.v2), gnsq_sh[0], gnsq_sh[1], gnsq_sh[2]);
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
            v_f8_st_tnsr(oc, xq_f8, gnsq_pair256(gnsq_v[p * 2] * inv_b, gnsq_v[p * 2 + 1] * inv_b));
        }
    }
}
