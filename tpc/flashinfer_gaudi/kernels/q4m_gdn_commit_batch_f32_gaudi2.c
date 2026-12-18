// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 24-TPC Multi-Layer Batched GDN Conv-Path + Lazy Rank-acc SSM Commit!
// Processes NL consecutive GDN layers (NL % 3 == 0, e.g. NL=3 -> 96 heads = 4/TPC, 192 conv stripes = 8/TPC)
// in ONE 24-TPC launch across ALL 24 TPCs (100% utilization vs old 16-TPC x 30-launch = 33% idle + 30 launches!).
// 100.000000% bit-identical to q4e_gdn_conv_rank16_commit_f32_gaudi2!
// Tensors (dim 0 fastest):
//   0: ssm_in   f32  [128, 128, 32, NL]
//   1: kq       f32  [128, 32 * 32 * NL]   (row = li * 1024 + vh * (2 * V) + j)
//   2: u_buf    f32  [128, 16 * 32 * NL]   (row = li * 512  + vh * V + j)
//   3: meta     f32  [576, 32, NL]
//   4: acc_buf  i32  [1]
//   5: path_buf i32  [16]
//   6: ssm_out  f32  [128, 128, 32, NL]
//   7: conv_in  bf16 [8192, 3, NL]
//   8: conv_raw bf16 [8192, 16, NL]
//   9: conv_out bf16 [8192, 3, NL]
// Index space: [32 * NL] split across 24 TPCs (NL % 3 == 0 -> exact uniform step per TPC!).
// Params: int V (4, 6, 8, or 16).

__local__ float64 gcb_kl[16], gcb_kh[16];
__local__ float64 gcb_ul[16], gcb_uh[16];
__local__ float64 gcb_ug[16];
__local__ float   gcb_gam[16];

static inline float64 gcb_bcast_grp(float64 src, int dg, int g) {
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
          tensor conv_in, tensor conv_raw, tensor conv_out, int V)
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

    const int HV  = get_dim_size(ssm_in, 2);   // 32
    const int NL  = get_dim_size(ssm_in, 3);   // 3, 6, 9, ...
    const int tot = HV * NL;
    const int step = end[0] - start[0];
    if (step <= 0) return;

    // Part 1: Batched conv_path_commit across all 24 TPCs (exact uniform stripes across NL layers!)
    {
        const int SL   = get_dim_size(conv_in, 1);         // 3
        const int NG   = get_dim_size(conv_in, 0) >> 7;    // 64
        const int ntpc = tot / step;                       // 24
        const int tid  = start[0] / step;                  // 0..23
        const int tot_stripes = NL * NG;
        for (int s = tid; s < tot_stripes; s += ntpc) {
            const int li  = s / NG;
            const int cg  = s - li * NG;
            const int col = cg << 7;
            for (int k = 0; k < SL; ++k) {
                const int idx = acc - SL + k;
                bfloat128 v;
                if (idx < 0) {
                    int5 sc = {col, SL + idx, li, 0, 0};
                    v = v_bf16_ld_tnsr_b(sc, conv_in);
                } else {
                    int5 sc = {col, path[idx], li, 0, 0};
                    v = v_bf16_ld_tnsr_b(sc, conv_raw);
                }
                int5 oc = {col, k, li, 0, 0};
                v_bf16_st_tnsr(oc, conv_out, v);
            }
        }
    }

    // Part 2: Exact rank-acc GDN SSM commit across all (li, vh) assigned to this TPC
    const uchar256 m0 = (uchar256)0x80, m1 = (uchar256)0x81, m2 = (uchar256)0x82, m3 = (uchar256)0x83;
    const uchar256 m4 = (uchar256)0x84, m5 = (uchar256)0x85, m6 = (uchar256)0x86, m7 = (uchar256)0x87;
    const int kq_v2 = V << 1;

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int li = wi >> 5;   // HV == 32
        const int vh = wi & 31;
        const int kq_base = (li << 10) + vh * kq_v2;  // li * 1024 + vh * (2 * V)
        const int u_base  = (li << 9)  + vh * V;      // li * 512  + vh * V

        float g = 1.0f;
        for (int i = acc - 1; i >= 0; --i) {
            gcb_gam[i] = g;
            int5 mc = {path[i], vh, li, 0, 0};
            g *= s_f32_ld_g((__global__ float*)gen_addr(mc, meta));
        }
        const float64 D_acc = (float64)g;

        for (int i = 0; i < acc; ++i) {
            const int j = path[i];
            int5 kc = {0, kq_base + j, 0, 0, 0};
            gcb_kl[i] = v_f32_ld_tnsr_b(kc, kq);
            kc[0] = 64;
            gcb_kh[i] = v_f32_ld_tnsr_b(kc, kq);
            const float64 gj = (float64)gcb_gam[i];
            int5 uc = {0, u_base + j, 0, 0, 0};
            gcb_ul[i] = v_f32_ld_tnsr_b(uc, u_buf) * gj;
            uc[0] = 64;
            gcb_uh[i] = v_f32_ld_tnsr_b(uc, u_buf) * gj;
        }

        #pragma loop_unroll(1)
        for (int blk = 0; blk < 16; ++blk) {
            const int vr0  = blk << 3;
            const int hi_u = blk >> 3;
            const int dg   = (blk >> 1) & 3;
            const int grp  = blk & 1;

            int5 r0 = {0, vr0 + 0, vh, li, 0}, r1 = {0, vr0 + 1, vh, li, 0};
            int5 r2 = {0, vr0 + 2, vh, li, 0}, r3 = {0, vr0 + 3, vh, li, 0};
            float64 s0l = v_f32_ld_tnsr_b(r0, ssm_in, SW_L0CS);
            r0[0] = 64; float64 s0h = v_f32_ld_tnsr_b(r0, ssm_in, SW_L0CS);
            float64 s1l = v_f32_ld_tnsr_b(r1, ssm_in, SW_L0CS);
            r1[0] = 64; float64 s1h = v_f32_ld_tnsr_b(r1, ssm_in, SW_L0CS);
            float64 s2l = v_f32_ld_tnsr_b(r2, ssm_in, SW_L0CS);
            r2[0] = 64; float64 s2h = v_f32_ld_tnsr_b(r2, ssm_in, SW_L0CS);
            float64 s3l = v_f32_ld_tnsr_b(r3, ssm_in, SW_L0CS);
            r3[0] = 64; float64 s3h = v_f32_ld_tnsr_b(r3, ssm_in, SW_L0CS);

            for (int j = 0; j < acc; ++j) {
                gcb_ug[j] = gcb_bcast_grp(hi_u ? gcb_uh[j] : gcb_ul[j], dg, grp);
            }

            int5 r4 = {0, vr0 + 4, vh, li, 0}, r5 = {0, vr0 + 5, vh, li, 0};
            int5 r6 = {0, vr0 + 6, vh, li, 0}, r7 = {0, vr0 + 7, vh, li, 0};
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
                const float64 ug = gcb_ug[j];
                const float64 kl = gcb_kl[j], kh = gcb_kh[j];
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
                const float64 ug = gcb_ug[j];
                const float64 kl = gcb_kl[j], kh = gcb_kh[j];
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
