// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill/Verify rolling-SRAM NVFP4 -> FP8 E4M3 (fp8_143) batch expert weight dequantizer!
// Pure 8-bit integer 32-entry shuffle-LUT (in-register, ZERO BF16 converts, 0 spills, 100% bit-exact for normal bs >= 0x18
// and exact 0 for bs == 0)! 2.677 us/exp vs 3.032 us/exp (-13.1 ms across 48L)!
// Supports BOTH:
//   - k_splits == 0: flat 24-TPC balanced loop (grid = {24}, zero work-item dispatch overhead for Prefill!)
//   - k_splits >  0: work-item grid [(cols / 256) * k_splits * B_e] (for Verify8/Verify16/Hybrid MoE!)
//
// Tensors (dim 0 fastest):
//   w      u8  [cols, K/2, E]
//   bs     f8  [cols, K/16, E]
//   e_list i32 [B_e]          (active expert IDs; < 0 skips)
//   out    f8  [cols, K, B_e] (in on-chip 48 MiB SRAM: 3.125 MiB/w13, 1.5625 MiB/w2)
// Params: k_splits (i32).

static inline uchar256 build_ex32_lut(void) {
    // Build exact 32-byte LUT repeated 8x across 256 bytes:
    //   [ 0..15] M_b in {1..5}: {0xff, 0x00, 0x08, 0x0d, 0x10, 0x15, 0x18, 0x1d,
    //                            0xff, 0x80, 0x88, 0x8d, 0x90, 0x95, 0x98, 0x9d}
    //   [16..31] M_b in {0,6,7}:{0xff, 0x00, 0x08, 0x0c, 0x10, 0x14, 0x18, 0x1c,
    //                            0xff, 0x80, 0x88, 0x8c, 0x90, 0x94, 0x98, 0x9c}
    const uint64 id4 = (read_lane_id_4b_b() & 7u) << 2;
    const uint64 packed = id4 * 0x01010101u + 0x03020100u;
    const uchar256 lane32 = *((uchar256*)&packed);
    const uchar256 nib = lane32 & (unsigned char)15;
    const uchar256 m_hi = lane32 >> 4;
    const uchar256 mag = nib & (unsigned char)7;
    const uchar256 sgn = (nib & (unsigned char)8) << 4;
    const uchar256 base = sgn | ((mag & (unsigned char)6) << 2);
    const uchar256 adj15 = (uchar256)(unsigned char)5 - m_hi;
    const uchar256 b15 = v_u8_sel_grt_u8_b(mag, (unsigned char)1, base + adj15, base);
    const uchar256 val = v_u8_sel_eq_u8_b(mag & (unsigned char)1, (unsigned char)1, b15, base);
    return v_u8_sel_eq_u8_b(mag, (unsigned char)0, (unsigned char)0xff, val);
}

#define DEQ_EX32_PAIR(WA, WB, KA, KB_OUT, RA_N, RB_N, DO_W) do {                                   \
        const uchar256 la_ = ((WA) & (uchar256)0x0f) | lut_hi;                                     \
        const uchar256 lb_ = ((WB) & (uchar256)0x0f) | lut_hi;                                     \
        const uchar256 ha_ = ((WA) >> 4) | lut_hi;                                                 \
        const uchar256 hb_ = ((WB) >> 4) | lut_hi;                                                 \
        if (DO_W) {                                                                                \
            wc[1] = (RA_N); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS);                                 \
            wc[1] = (RB_N); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS);                                 \
        }                                                                                          \
        const uchar256 ola_ = v_u8_shuffle_b(lut, la_, 0, z0);                                     \
        const uchar256 olb_ = v_u8_shuffle_b(lut, lb_, 0, z0);                                     \
        const uchar256 oha_ = v_u8_shuffle_b(lut, ha_, 0, z0);                                     \
        const uchar256 ohb_ = v_u8_shuffle_b(lut, hb_, 0, z0);                                     \
        const uchar256 sla_ = bs_05 + ola_;                                                        \
        const uchar256 slb_ = bs_05 + olb_;                                                        \
        const uchar256 sha_ = bs_05 + oha_;                                                        \
        const uchar256 shb_ = bs_05 + ohb_;                                                        \
        const uchar256 fla_ = v_u8_sel_eq_u8_b(ola_, (unsigned char)0xff, z0, sla_);               \
        const uchar256 flb_ = v_u8_sel_eq_u8_b(olb_, (unsigned char)0xff, z0, slb_);               \
        const uchar256 fha_ = v_u8_sel_eq_u8_b(oha_, (unsigned char)0xff, z0, sha_);               \
        const uchar256 fhb_ = v_u8_sel_eq_u8_b(ohb_, (unsigned char)0xff, z0, shb_);               \
        oc[1] = (KA);         v_u8_st_tnsr(oc, out, fla_);                                         \
        oc[1] = (KA) + 1;     v_u8_st_tnsr(oc, out, fha_);                                         \
        oc[1] = (KB_OUT);     v_u8_st_tnsr(oc, out, flb_);                                         \
        oc[1] = (KB_OUT) + 1; v_u8_st_tnsr(oc, out, fhb_);                                         \
    } while (0)

#define DEQ_EX32_RUN_RANGE(N0, E_ID, BI_ID, KB0, KB1) do {                                         \
        int5 bc = {(N0), (KB0), (E_ID), 0, 0};                                                     \
        int5 wc = {(N0), (KB0) << 3, (E_ID), 0, 0};                                                \
        int5 oc = {(N0), 0, (BI_ID), 0, 0};                                                        \
        uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);                                         \
        const int r0 = (KB0) << 3;                                                                 \
        wc[1] = r0 + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);                              \
        wc[1] = r0 + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);                              \
        wc[1] = r0 + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);                              \
        wc[1] = r0 + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);                              \
        _Pragma("loop_unroll(1)")                                                                  \
        for (int kb = (KB0); kb < (KB1) - 1; ++kb) {                                               \
            const uchar256 bs_05 = v_u8_sub_b(bs_cur, (unsigned char)16, SW_SAT);                  \
            const uchar256 mp2 = (bs_cur + (unsigned char)2) & (unsigned char)7;                   \
            uchar256 lut_hi = v_u8_sel_leq_u8_b(mp2, (unsigned char)2, (unsigned char)0x90, (unsigned char)0x80); \
            lut_hi = v_u8_sel_eq_u8_b(bs_cur, (unsigned char)0, z0, lut_hi);                       \
            bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);                              \
            const int r = kb << 3, k = kb << 4;                                                    \
            DEQ_EX32_PAIR(w0, w1, k + 0,  k + 2,  r + 4,  r + 5,  1);                              \
            DEQ_EX32_PAIR(w2, w3, k + 4,  k + 6,  r + 6,  r + 7,  1);                              \
            DEQ_EX32_PAIR(w0, w1, k + 8,  k + 10, r + 8,  r + 9,  1);                              \
            DEQ_EX32_PAIR(w2, w3, k + 12, k + 14, r + 10, r + 11, 1);                              \
        }                                                                                          \
        {                                                                                          \
            const int kb = (KB1) - 1;                                                              \
            const uchar256 bs_05 = v_u8_sub_b(bs_cur, (unsigned char)16, SW_SAT);                  \
            const uchar256 mp2 = (bs_cur + (unsigned char)2) & (unsigned char)7;                   \
            uchar256 lut_hi = v_u8_sel_leq_u8_b(mp2, (unsigned char)2, (unsigned char)0x90, (unsigned char)0x80); \
            lut_hi = v_u8_sel_eq_u8_b(bs_cur, (unsigned char)0, z0, lut_hi);                       \
            const int r = kb << 3, k = kb << 4;                                                    \
            DEQ_EX32_PAIR(w0, w1, k + 0,  k + 2,  r + 4,  r + 5,  1);                              \
            DEQ_EX32_PAIR(w2, w3, k + 4,  k + 6,  r + 6,  r + 7,  1);                              \
            DEQ_EX32_PAIR(w0, w1, k + 8,  k + 10, 0,      0,      0);                              \
            DEQ_EX32_PAIR(w2, w3, k + 12, k + 14, 0,      0,      0);                              \
        }                                                                                          \
    } while (0)

void main(tensor w, tensor bs, tensor e_list, tensor out, int k_splits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;
    const int KB = get_dim_size(bs, 1);
    const int B_e = get_dim_size(e_list, 0);
    const uchar256 lut = build_ex32_lut();
    const uchar256 z0 = (uchar256)0;

    if (k_splits == 0) {
        // Flat 24-TPC balanced loop (grid = {24}): zero work-item dispatch overhead!
        const int total_kb = NG * B_e * KB;
        const int per = (total_kb + 23) / 24;
        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int t0 = tid * per;
            int t1 = t0 + per;
            if (t1 > total_kb) t1 = total_kb;
            int cur = t0;
            #pragma loop_unroll(1)
            for (; cur < t1; ) {
                const int g_idx = cur / KB;
                const int kb0 = cur - g_idx * KB;
                int kb1 = KB;
                if (cur + (KB - kb0) > t1) kb1 = kb0 + (t1 - cur);
                cur += (kb1 - kb0);
                const int bi = g_idx / NG;
                const int g  = g_idx - bi * NG;
                int5 ec = {bi, 0, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ec, e_list));
                if (e < 0) continue;
                DEQ_EX32_RUN_RANGE(g << 8, e, bi, kb0, kb1);
            }
        }
        return;
    }

    const int KS = k_splits;
    const int kb_per = (KB + KS - 1) / KS;
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int tmp = wi / KS;
        const int ks  = wi - tmp * KS;
        const int bi  = tmp / NG;
        const int g   = tmp - bi * NG;
        if (bi >= B_e) continue;
        int5 ec = {bi, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ec, e_list));
        if (e < 0) continue;
        const int kb0 = ks * kb_per;
        int kb1 = kb0 + kb_per;
        if (kb1 > KB) kb1 = KB;
        if (kb0 >= kb1) continue;
        DEQ_EX32_RUN_RANGE(g << 8, e, bi, kb0, kb1);
    }
}
