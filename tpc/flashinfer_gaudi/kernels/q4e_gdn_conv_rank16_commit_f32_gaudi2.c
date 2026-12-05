// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=8/T=16 Fused Conv-Path + Lazy Rank-acc GDN SSM Commit (eliminates 36 conv_path_commit launches!).
// Combines q4e_conv_path_commit_bf16 (80 x 128 = 10240 channels across 24 TPCs) + q4e_gdn_rank16_commit_f32
// (48 heads across 24 TPCs, hoisted shuffle masks -> zero inner mov.i8!).
// Tensors (dim 0 fastest):
//   0: ssm_in   f32  [128, 128, 48]
//   1: kq       f32  [128, 16|32, 48]
//   2: u_buf    f32  [128, 8|16, 48]
//   3: meta     f32  [576, 48]
//   4: acc_buf  i32  [1]
//   5: path_buf i32  [8|16]
//   6: ssm_out  f32  [128, 128, 48]
//   7: conv_in  bf16 [10240, SL=3]
//   8: conv_raw bf16 [10240, 8|16]
//   9: conv_out bf16 [10240, SL=3]
// Index space: [48] (2 heads/TPC across 24 TPCs; tid = start[0] >> 1 handles conv stripes tid, tid+24, ... < 80).
// Params: none.

__local__ float64 crc16_kl[16], crc16_kh[16];
__local__ float64 crc16_ul[16], crc16_uh[16];
__local__ float64 crc16_ug[16];
__local__ float   crc16_gam[16];

static inline float64 crc16_bcast_grp(float64 src, int dg, int g) {
    float64 t;
    if (dg == 0)      t = v_f32_mov_dual_group_all_b(src, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    else if (dg == 1) t = v_f32_mov_dual_group_all_b(src, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    else if (dg == 2) t = v_f32_mov_dual_group_all_b(src, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    else              t = v_f32_mov_dual_group_all_b(src, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
    const float64 sw = v_f32_mov_group_b(t, 0xffffffff, 63, 0);
    if (g == 0) {
        return v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 1, 2, 3,
                                          SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 |
                                          SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, t);
    }
    return v_f32_mov_dual_group_all_b(sw, 0xffffffff, 0, 1, 2, 3,
                                      SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 |
                                      SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, t);
}

void main(tensor ssm_in, tensor kq, tensor u_buf, tensor meta, tensor acc_buf, tensor path_buf, tensor ssm_out,
          tensor conv_in, tensor conv_raw, tensor conv_out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    int5 ac = {0, 0, 0, 0, 0};
    int acc = s_i32_ld_g((__global__ int*)gen_addr(ac, acc_buf));
    if (acc <= 0) return;
    if (acc > 16) acc = 16;

    int path[16];
    for (int i = 0; i < acc; ++i) {
        int5 pc = {i, 0, 0, 0, 0};
        path[i] = s_i32_ld_g((__global__ int*)gen_addr(pc, path_buf));
    }

    // Part 1: Fused conv_path_commit across HV/2 TPCs (24 TPCs for HV=48, 16 TPCs for HV=32; 2 heads/TPC -> exact!)
    {
        const int SL   = get_dim_size(conv_in, 1);
        const int NG   = get_dim_size(conv_in, 0) >> 7;  // 80 (Qwen4Exp) or 64 (Qwen4-35B)
        const int ntpc = get_dim_size(ssm_in, 2) >> 1;   // 24 (HV=48) or 16 (HV=32)
        const int tid  = start[0] >> 1;
        for (int cg = tid; cg < NG; cg += ntpc) {
            const int col = cg << 7;
            for (int k = 0; k < SL; ++k) {
                const int idx = acc - SL + k;
                bfloat128 v;
                if (idx < 0) {
                    int5 sc = {col, SL + idx, 0, 0, 0};
                    v = v_bf16_ld_tnsr_b(sc, conv_in);
                } else {
                    int5 sc = {col, path[idx], 0, 0, 0};
                    v = v_bf16_ld_tnsr_b(sc, conv_raw);
                }
                int5 oc = {col, k, 0, 0, 0};
                v_bf16_st_tnsr(oc, conv_out, v);
            }
        }
    }

    // Part 2: Exact rank-acc GDN SSM commit with hoisted shuffle masks
    const uchar256 m0 = (uchar256)0x80, m1 = (uchar256)0x81, m2 = (uchar256)0x82, m3 = (uchar256)0x83;
    const uchar256 m4 = (uchar256)0x84, m5 = (uchar256)0x85, m6 = (uchar256)0x86, m7 = (uchar256)0x87;

    for (int vh = start[0]; vh < end[0]; ++vh) {
        float g = 1.0f;
        for (int i = acc - 1; i >= 0; --i) {
            crc16_gam[i] = g;
            int5 mc = {path[i], vh, 0, 0, 0};
            g *= s_f32_ld_g((__global__ float*)gen_addr(mc, meta));
        }
        const float64 D_acc = (float64)g;

        for (int i = 0; i < acc; ++i) {
            const int j = path[i];
            int5 kc = {0, j, vh, 0, 0};
            crc16_kl[i] = v_f32_ld_tnsr_b(kc, kq);
            kc[0] = 64;
            crc16_kh[i] = v_f32_ld_tnsr_b(kc, kq);
            const float64 gj = (float64)crc16_gam[i];
            int5 uc = {0, j, vh, 0, 0};
            crc16_ul[i] = v_f32_ld_tnsr_b(uc, u_buf) * gj;
            uc[0] = 64;
            crc16_uh[i] = v_f32_ld_tnsr_b(uc, u_buf) * gj;
        }

        #pragma loop_unroll(1)
        for (int blk = 0; blk < 16; ++blk) {
            const int vr0  = blk << 3;
            const int hi_u = blk >> 3;
            const int dg   = (blk >> 1) & 3;
            const int grp  = blk & 1;

            int5 r0 = {0, vr0 + 0, vh, 0, 0}, r1 = {0, vr0 + 1, vh, 0, 0};
            int5 r2 = {0, vr0 + 2, vh, 0, 0}, r3 = {0, vr0 + 3, vh, 0, 0};
            float64 s0l = v_f32_ld_tnsr_b(r0, ssm_in, SW_L0CS);
            r0[0] = 64; float64 s0h = v_f32_ld_tnsr_b(r0, ssm_in, SW_L0CS);
            float64 s1l = v_f32_ld_tnsr_b(r1, ssm_in, SW_L0CS);
            r1[0] = 64; float64 s1h = v_f32_ld_tnsr_b(r1, ssm_in, SW_L0CS);
            float64 s2l = v_f32_ld_tnsr_b(r2, ssm_in, SW_L0CS);
            r2[0] = 64; float64 s2h = v_f32_ld_tnsr_b(r2, ssm_in, SW_L0CS);
            float64 s3l = v_f32_ld_tnsr_b(r3, ssm_in, SW_L0CS);
            r3[0] = 64; float64 s3h = v_f32_ld_tnsr_b(r3, ssm_in, SW_L0CS);

            for (int j = 0; j < acc; ++j) {
                crc16_ug[j] = crc16_bcast_grp(hi_u ? crc16_uh[j] : crc16_ul[j], dg, grp);
            }

            int5 r4 = {0, vr0 + 4, vh, 0, 0}, r5 = {0, vr0 + 5, vh, 0, 0};
            int5 r6 = {0, vr0 + 6, vh, 0, 0}, r7 = {0, vr0 + 7, vh, 0, 0};
            float64 s4l = v_f32_ld_tnsr_b(r4, ssm_in, SW_L0CS);
            r4[0] = 64; float64 s4h = v_f32_ld_tnsr_b(r4, ssm_in, SW_L0CS);
            float64 s5l = v_f32_ld_tnsr_b(r5, ssm_in, SW_L0CS);
            r5[0] = 64; float64 s5h = v_f32_ld_tnsr_b(r5, ssm_in, SW_L0CS);
            float64 s6l = v_f32_ld_tnsr_b(r6, ssm_in, SW_L0CS);
            r6[0] = 64; float64 s6h = v_f32_ld_tnsr_b(r6, ssm_in, SW_L0CS);
            float64 s7l = v_f32_ld_tnsr_b(r7, ssm_in, SW_L0CS);
            r7[0] = 64; float64 s7h = v_f32_ld_tnsr_b(r7, ssm_in, SW_L0CS);

            s0l = s0l * D_acc; s0h = s0h * D_acc;
            s1l = s1l * D_acc; s1h = s1h * D_acc;
            s2l = s2l * D_acc; s2h = s2h * D_acc;
            s3l = s3l * D_acc; s3h = s3h * D_acc;

            #pragma loop_unroll(1)
            for (int j = 0; j < acc; ++j) {
                const float64 ug = crc16_ug[j];
                const float64 kl = crc16_kl[j], kh = crc16_kh[j];
                const float64 u0 = v_f32_shuffle_b(ug, m0, 0, ug);
                const float64 u1 = v_f32_shuffle_b(ug, m1, 0, ug);
                const float64 u2 = v_f32_shuffle_b(ug, m2, 0, ug);
                const float64 u3 = v_f32_shuffle_b(ug, m3, 0, ug);
                s0l = v_f32_mac_b(kl, u0, s0l); s0h = v_f32_mac_b(kh, u0, s0h);
                s1l = v_f32_mac_b(kl, u1, s1l); s1h = v_f32_mac_b(kh, u1, s1h);
                s2l = v_f32_mac_b(kl, u2, s2l); s2h = v_f32_mac_b(kh, u2, s2h);
                s3l = v_f32_mac_b(kl, u3, s3l); s3h = v_f32_mac_b(kh, u3, s3h);
            }

            r0[0] = 0; v_f32_st_tnsr(r0, ssm_out, s0l); r0[0] = 64; v_f32_st_tnsr(r0, ssm_out, s0h);
            r1[0] = 0; v_f32_st_tnsr(r1, ssm_out, s1l); r1[0] = 64; v_f32_st_tnsr(r1, ssm_out, s1h);
            r2[0] = 0; v_f32_st_tnsr(r2, ssm_out, s2l); r2[0] = 64; v_f32_st_tnsr(r2, ssm_out, s2h);
            r3[0] = 0; v_f32_st_tnsr(r3, ssm_out, s3l); r3[0] = 64; v_f32_st_tnsr(r3, ssm_out, s3h);

            s4l = s4l * D_acc; s4h = s4h * D_acc;
            s5l = s5l * D_acc; s5h = s5h * D_acc;
            s6l = s6l * D_acc; s6h = s6h * D_acc;
            s7l = s7l * D_acc; s7h = s7h * D_acc;

            #pragma loop_unroll(1)
            for (int j = 0; j < acc; ++j) {
                const float64 ug = crc16_ug[j];
                const float64 kl = crc16_kl[j], kh = crc16_kh[j];
                const float64 u4 = v_f32_shuffle_b(ug, m4, 0, ug);
                const float64 u5 = v_f32_shuffle_b(ug, m5, 0, ug);
                const float64 u6 = v_f32_shuffle_b(ug, m6, 0, ug);
                const float64 u7 = v_f32_shuffle_b(ug, m7, 0, ug);
                s4l = v_f32_mac_b(kl, u4, s4l); s4h = v_f32_mac_b(kh, u4, s4h);
                s5l = v_f32_mac_b(kl, u5, s5l); s5h = v_f32_mac_b(kh, u5, s5h);
                s6l = v_f32_mac_b(kl, u6, s6l); s6h = v_f32_mac_b(kh, u6, s6h);
                s7l = v_f32_mac_b(kl, u7, s7l); s7h = v_f32_mac_b(kh, u7, s7h);
            }

            r4[0] = 0; v_f32_st_tnsr(r4, ssm_out, s4l); r4[0] = 64; v_f32_st_tnsr(r4, ssm_out, s4h);
            r5[0] = 0; v_f32_st_tnsr(r5, ssm_out, s5l); r5[0] = 64; v_f32_st_tnsr(r5, ssm_out, s5h);
            r6[0] = 0; v_f32_st_tnsr(r6, ssm_out, s6l); r6[0] = 64; v_f32_st_tnsr(r6, ssm_out, s6h);
            r7[0] = 0; v_f32_st_tnsr(r7, ssm_out, s7l); r7[0] = 64; v_f32_st_tnsr(r7, ssm_out, s7h);
        }
    }
}
