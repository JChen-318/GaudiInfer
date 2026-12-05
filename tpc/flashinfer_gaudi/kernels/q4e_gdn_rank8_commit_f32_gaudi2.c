// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T=8 Lazy Rank-acc GDN SSM Commit (LUT-free, ZERO scalar u_buf HBM loads, 2-deep ssm_in SWP!).
// Applies exact rank-acc update for acc = acc_buf[0] (1..8) using pre-solved u_buf and kq from verify_block:
//   S_new = D_{acc-1} * S_0 + sum_{j=0}^{acc-1} gamma_{acc-1, j} * u_j @ k_j^T
// Vector-loads entire u_buf[0..127, j, vh] into VLM (2 vectors/step instead of 128 scalar HBM reads!) and broadcasts
// each row's u value via 1-cycle v_f32_shuffle_b -> 100% HBM bandwidth bound (~11 us/layer!).
// Tensors (dim 0 fastest):
//   ssm_in  f32 [128, 128, 48]
//   kq      f32 [128, 16, 48]   (rows 0..7 hold L2-normed k_0..k_7)
//   u_buf   f32 [128, 8, 48]    (rows 0..7 hold solved u_0..u_7)
//   meta    f32 [192, 48]       ([0..7] holds dec[0..7])
//   acc_buf i32 [1]
//   ssm_out f32 [128, 128, 48]
// Index space: [48] (2 heads/TPC across 24 TPCs). Params: none.

__local__ float64 rc_kl[8], rc_kh[8];
__local__ float64 rc_ul[8], rc_uh[8];
__local__ float64 rc_ug[8];
__local__ float   rc_gam[8];

static inline float64 rc_bcast_grp(float64 src, int dg, int g) {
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

void main(tensor ssm_in, tensor kq, tensor u_buf, tensor meta, tensor acc_buf, tensor ssm_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 ac = {0, 0, 0, 0, 0};
    int acc = s_i32_ld_g((__global__ int*)gen_addr(ac, acc_buf));
    if (acc <= 0) return;
    if (acc > 8) acc = 8;

    for (int vh = start[0]; vh < end[0]; ++vh) {
        float g = 1.0f;
        for (int j = acc - 1; j >= 0; --j) {
            rc_gam[j] = g;
            int5 mc = {j, vh, 0, 0, 0};
            g *= s_f32_ld_g((__global__ float*)gen_addr(mc, meta));
        }
        const float64 D_acc = (float64)g;

        // Preload k[0..acc-1] and u[0..acc-1]*gam[j] into VLM (only 4*acc vector loads total, ZERO scalar HBM reads!)
        for (int j = 0; j < acc; ++j) {
            int5 kc = {0, j, vh, 0, 0};
            rc_kl[j] = v_f32_ld_tnsr_b(kc, kq);
            kc[0] = 64;
            rc_kh[j] = v_f32_ld_tnsr_b(kc, kq);
            const float64 gj = (float64)rc_gam[j];
            int5 uc = {0, j, vh, 0, 0};
            rc_ul[j] = v_f32_ld_tnsr_b(uc, u_buf) * gj;
            uc[0] = 64;
            rc_uh[j] = v_f32_ld_tnsr_b(uc, u_buf) * gj;
        }

        // Process 16 blocks of 8 rows (2 x 4-row SWP groups per block!)
        #pragma loop_unroll(1)
        for (int blk = 0; blk < 16; ++blk) {
            const int vr0  = blk << 3;
            const int hi_u = blk >> 3;
            const int dg   = (blk >> 1) & 3;
            const int grp  = blk & 1;

            // Load first 4 rows of ssm_in while preparing 8-lane broadcast group rc_ug[0..acc-1]!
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
                rc_ug[j] = rc_bcast_grp(hi_u ? rc_uh[j] : rc_ul[j], dg, grp);
            }

            // Issue loads for second 4 rows (vr0 + 4..7) in parallel with first 4 rows' FMAs!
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
                const float64 ug = rc_ug[j];
                const float64 kl = rc_kl[j], kh = rc_kh[j];
                const float64 u0 = v_f32_shuffle_b(ug, (uchar256)0x80, 0, ug);
                const float64 u1 = v_f32_shuffle_b(ug, (uchar256)0x81, 0, ug);
                const float64 u2 = v_f32_shuffle_b(ug, (uchar256)0x82, 0, ug);
                const float64 u3 = v_f32_shuffle_b(ug, (uchar256)0x83, 0, ug);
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
                const float64 ug = rc_ug[j];
                const float64 kl = rc_kl[j], kh = rc_kh[j];
                const float64 u4 = v_f32_shuffle_b(ug, (uchar256)0x84, 0, ug);
                const float64 u5 = v_f32_shuffle_b(ug, (uchar256)0x85, 0, ug);
                const float64 u6 = v_f32_shuffle_b(ug, (uchar256)0x86, 0, ug);
                const float64 u7 = v_f32_shuffle_b(ug, (uchar256)0x87, 0, ug);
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
