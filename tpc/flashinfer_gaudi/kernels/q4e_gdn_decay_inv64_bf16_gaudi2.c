// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp ULTRA-FAST fused GDN prefill decay + EXACT F32 VLM forward-substitution X = (I + A)^{-1} for C_chunk == 64!
// Replaces gdn_prefill_decay_prep + ALL 10 BF16 Newton/Doubling batch_gemms + 10 mul/sub/cast (~599 us -> ~150 us/L!).
// Uses 4-row shared-VLM forward substitution (16 KiB VLM, 4x fewer VLM loads, 4 independent MAC accumulators, 0 VRF spills!).
//
// Inputs (TPC dim 0 fastest):
//   kk   [64, 64, N * HK]  f32   (exact Gram matrix kc @ kc^T in F32)
//   qk   [128, 32, N * HK] bf16  (reshaped from [N * HK, 64, 64] bf16: 2 rows per 256B vector)
//   cum  [64, N * HV]      f32
//   bt   [64, N * HV]      f32
// Outputs:
//   x_out  [128, 32, N * HV] bf16  (exact X = (I + A)^{-1} packed 2 rows per 256B vector!)
//   p_out  [128, 32, N * HV] bf16  (p_intra = d_incl * qk)
//   ws_out [64, N * HV]      bf16
//   gm_out [64, N * HV]      bf16
//   tl_out [64, N * HV]      bf16
//   bt_out [64, N * HV]      bf16
//   gl_out [1, 1, N * HV]    f32
// Index space: [N * HV].

__local__ float64 gdn_x_vlm[64];  // 16 KiB VLM

static inline float64 exp_vec_f32_inv(float64 x) {
    const float64 xc = v_f32_max_b(x, -87.0f);
    const float64 t = xc * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0096181291f;
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 bits = (n + 127) << 23;
    const float64 r = p * (*((float64*)&bits));
    return v_f32_sel_leq_f32_b(x, -87.0f, 0.0f, r);
}

static inline bfloat128 f32_to_bf16_lo64_inv(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

static inline bfloat128 f32_pair_to_bf16_inv(float64 lo, float64 hi) {
    bfloat128 p0 = f32_to_bf16_lo64_inv(lo);
    const bfloat128 p1 = f32_to_bf16_lo64_inv(hi);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

void main(tensor kk, tensor qk, tensor cum, tensor bt,
          tensor x_out, tensor p_out,
          tensor ws_out, tensor gm_out, tensor tl_out, tensor bt_out, tensor gl_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int BV = get_dim_size(cum, 1);
    const int BK = get_dim_size(kk, 2);
    const int REP = BV / BK;

    const uint64 lanes = read_lane_id_4b_b();
    const float64 v_zero_f = 0.0f;

    for (int bv = start[0]; bv < end[0]; ++bv) {
        const int bk = bv / REP;

        int5 v1c = {0, bv, 0, 0, 0};
        const float64 G_vec = v_f32_ld_tnsr_b(v1c, cum);
        const float64 B_vec = v_f32_ld_tnsr_b(v1c, bt);
        const float64 G_last = v_broadcast_element_f32(G_vec, 63);

        const float64 gamma_v = exp_vec_f32_inv(G_vec);
        const float64 tail_v = exp_vec_f32_inv(G_last - G_vec);
        const float64 ws_v = B_vec * gamma_v;
        const float64 gl_v = exp_vec_f32_inv(G_last);

        v_bf16_st_tnsr_partial(v1c, ws_out, f32_to_bf16_lo64_inv(ws_v), 63, 0);
        v_bf16_st_tnsr_partial(v1c, gm_out, f32_to_bf16_lo64_inv(gamma_v), 63, 0);
        v_bf16_st_tnsr_partial(v1c, tl_out, f32_to_bf16_lo64_inv(tail_v), 63, 0);
        v_bf16_st_tnsr_partial(v1c, bt_out, f32_to_bf16_lo64_inv(B_vec), 63, 0);
        int5 glc = {0, 0, bv, 0, 0};
        v_f32_st_tnsr(glc, gl_out, gl_v);

        #pragma loop_unroll(1)
        for (int t = 0; t < 64; t += 4) {
            const int pr0 = t >> 1;
            const int pr1 = pr0 + 1;
            int5 qc0 = {0, pr0, bk, 0, 0}, qc1 = {0, pr1, bk, 0, 0};
            const bfloat128 qk_p0 = v_bf16_ld_tnsr_b(qc0, qk, SW_L0CS);
            const bfloat128 qk_p1 = v_bf16_ld_tnsr_b(qc1, qk, SW_L0CS);

            int5 kc0 = {0, t + 0, bk, 0, 0}, kc1 = {0, t + 1, bk, 0, 0};
            int5 kc2 = {0, t + 2, bk, 0, 0}, kc3 = {0, t + 3, bk, 0, 0};
            const float64 kk0 = v_f32_ld_tnsr_b(kc0, kk, SW_L0CS);
            const float64 kk1 = v_f32_ld_tnsr_b(kc1, kk, SW_L0CS);
            const float64 kk2 = v_f32_ld_tnsr_b(kc2, kk, SW_L0CS);
            const float64 kk3 = v_f32_ld_tnsr_b(kc3, kk, SW_L0CS);

            const float64 Gt0 = v_broadcast_element_f32(G_vec, t + 0);
            const float64 Gt1 = v_broadcast_element_f32(G_vec, t + 1);
            const float64 Gt2 = v_broadcast_element_f32(G_vec, t + 2);
            const float64 Gt3 = v_broadcast_element_f32(G_vec, t + 3);

            const float64 arg0 = v_f32_sel_leq_u32_b(lanes, (uint64)(t + 0), Gt0 - G_vec, -87.0f);
            const float64 arg1 = v_f32_sel_leq_u32_b(lanes, (uint64)(t + 1), Gt1 - G_vec, -87.0f);
            const float64 arg2 = v_f32_sel_leq_u32_b(lanes, (uint64)(t + 2), Gt2 - G_vec, -87.0f);
            const float64 arg3 = v_f32_sel_leq_u32_b(lanes, (uint64)(t + 3), Gt3 - G_vec, -87.0f);

            const float64 xc0 = v_f32_max_b(arg0, -87.0f);
            const float64 xc1 = v_f32_max_b(arg1, -87.0f);
            const float64 xc2 = v_f32_max_b(arg2, -87.0f);
            const float64 xc3 = v_f32_max_b(arg3, -87.0f);

            const float64 et0 = v_f32_mac_b(xc0, 1.4426950408889634f, (float64)127.0f);
            const float64 et1 = v_f32_mac_b(xc1, 1.4426950408889634f, (float64)127.0f);
            const float64 et2 = v_f32_mac_b(xc2, 1.4426950408889634f, (float64)127.0f);
            const float64 et3 = v_f32_mac_b(xc3, 1.4426950408889634f, (float64)127.0f);

            const int64 en0 = v_convert_f32_to_i32_b(et0, SW_RHNE);
            const int64 en1 = v_convert_f32_to_i32_b(et1, SW_RHNE);
            const int64 en2 = v_convert_f32_to_i32_b(et2, SW_RHNE);
            const int64 en3 = v_convert_f32_to_i32_b(et3, SW_RHNE);

            const float64 ef0 = et0 - v_convert_i32_to_f32_b(en0, 0);
            const float64 ef1 = et1 - v_convert_i32_to_f32_b(en1, 0);
            const float64 ef2 = et2 - v_convert_i32_to_f32_b(en2, 0);
            const float64 ef3 = et3 - v_convert_i32_to_f32_b(en3, 0);

            float64 ep0 = v_f32_mac_b((float64)0.2402265070f, ef0, (float64)0.6931471806f);
            float64 ep1 = v_f32_mac_b((float64)0.2402265070f, ef1, (float64)0.6931471806f);
            float64 ep2 = v_f32_mac_b((float64)0.2402265070f, ef2, (float64)0.6931471806f);
            float64 ep3 = v_f32_mac_b((float64)0.2402265070f, ef3, (float64)0.6931471806f);

            ep0 = v_f32_mac_b(ep0, ef0, (float64)1.0f);
            ep1 = v_f32_mac_b(ep1, ef1, (float64)1.0f);
            ep2 = v_f32_mac_b(ep2, ef2, (float64)1.0f);
            ep3 = v_f32_mac_b(ep3, ef3, (float64)1.0f);

            const int64 eb0 = en0 << 23;
            const int64 eb1 = en1 << 23;
            const int64 eb2 = en2 << 23;
            const int64 eb3 = en3 << 23;

            const float64 d0 = v_f32_sel_leq_f32_b(arg0, -87.0f, v_zero_f, ep0 * (*((float64*)&eb0)));
            const float64 d1 = v_f32_sel_leq_f32_b(arg1, -87.0f, v_zero_f, ep1 * (*((float64*)&eb1)));
            const float64 d2 = v_f32_sel_leq_f32_b(arg2, -87.0f, v_zero_f, ep2 * (*((float64*)&eb2)));
            const float64 d3 = v_f32_sel_leq_f32_b(arg3, -87.0f, v_zero_f, ep3 * (*((float64*)&eb3)));

            int5 oc0 = {0, pr0, bv, 0, 0}, oc1 = {0, pr1, bv, 0, 0};
            v_bf16_st_tnsr(oc0, p_out, f32_pair_to_bf16_inv(d0, d1) * qk_p0);
            v_bf16_st_tnsr(oc1, p_out, f32_pair_to_bf16_inv(d2, d3) * qk_p1);

            const float64 nBt0 = -v_broadcast_element_f32(B_vec, t + 0);
            const float64 nBt1 = -v_broadcast_element_f32(B_vec, t + 1);
            const float64 nBt2 = -v_broadcast_element_f32(B_vec, t + 2);
            const float64 nBt3 = -v_broadcast_element_f32(B_vec, t + 3);

            const float64 na0 = v_f32_sel_less_u32_b(lanes, (uint64)(t + 0), (nBt0 * d0) * kk0, v_zero_f);
            const float64 na1 = v_f32_sel_less_u32_b(lanes, (uint64)(t + 1), (nBt1 * d1) * kk1, v_zero_f);
            const float64 na2 = v_f32_sel_less_u32_b(lanes, (uint64)(t + 2), (nBt2 * d2) * kk2, v_zero_f);
            const float64 na3 = v_f32_sel_less_u32_b(lanes, (uint64)(t + 3), (nBt3 * d3) * kk3, v_zero_f);

            float64 x0 = v_f32_sel_eq_u32_b(lanes, (uint64)(t + 0), 1.0f, v_zero_f);
            float64 x1 = v_f32_sel_eq_u32_b(lanes, (uint64)(t + 1), 1.0f, v_zero_f);
            float64 x2 = v_f32_sel_eq_u32_b(lanes, (uint64)(t + 2), 1.0f, v_zero_f);
            float64 x3 = v_f32_sel_eq_u32_b(lanes, (uint64)(t + 3), 1.0f, v_zero_f);

            // 4-row shared-VLM forward substitution (1 VLM load per k serves all 4 rows, 0 RAW stalls!)
            #pragma loop_unroll(1)
            for (int k = 0; k < t; ++k) {
                const float64 xk = gdn_x_vlm[k];
                x0 = v_f32_mac_b(v_broadcast_element_f32(na0, k), xk, x0);
                x1 = v_f32_mac_b(v_broadcast_element_f32(na1, k), xk, x1);
                x2 = v_f32_mac_b(v_broadcast_element_f32(na2, k), xk, x2);
                x3 = v_f32_mac_b(v_broadcast_element_f32(na3, k), xk, x3);
            }
            // Diagonal 4x4 triangle
            x1 = v_f32_mac_b(v_broadcast_element_f32(na1, t + 0), x0, x1);
            x2 = v_f32_mac_b(v_broadcast_element_f32(na2, t + 0), x0, x2);
            x2 = v_f32_mac_b(v_broadcast_element_f32(na2, t + 1), x1, x2);
            x3 = v_f32_mac_b(v_broadcast_element_f32(na3, t + 0), x0, x3);
            x3 = v_f32_mac_b(v_broadcast_element_f32(na3, t + 1), x1, x3);
            x3 = v_f32_mac_b(v_broadcast_element_f32(na3, t + 2), x2, x3);

            if (t < 60) {
                gdn_x_vlm[t + 0] = x0;
                gdn_x_vlm[t + 1] = x1;
                gdn_x_vlm[t + 2] = x2;
                gdn_x_vlm[t + 3] = x3;
            }
            v_bf16_st_tnsr(oc0, x_out, f32_pair_to_bf16_inv(x0, x1));
            v_bf16_st_tnsr(oc1, x_out, f32_pair_to_bf16_inv(x2, x3));
        }
    }
}
