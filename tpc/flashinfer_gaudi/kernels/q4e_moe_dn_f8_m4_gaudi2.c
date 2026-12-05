// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Batched (T=8 or T=16) Zero-Spill MXFP8 NVFP4 MoE Down Projection (m4 queue: cnt == 3 or 4).
// 100% branchless kb < NB-1 with 4-deep w0..w3 + 8-reg x0a..x3b + compact NB-1 epilogue (0 inner-loop spills!).
// Index space: [24] (24 TPCs). Params: none.

#define F8D_UNPACK(WW, LO, HI) do { \
    const char256 ws_ = *((char256*)&(WW)); \
    const char256 w4_ = ws_ << 4; \
    const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
    const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
    (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
    (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
} while (0)

__local__ float64 f8dm4_acc[16];

void main(tensor act_f8, tensor act_sc, tensor u_chunks, tensor u_exp, tensor u_tok, tensor u_slot,
          tensor w, tensor bs, tensor g, tensor ys)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(w, 1) * 2;
    const int NB = K >> 4;
    const int NG = get_dim_size(w, 0) >> 8;
    const int MAX_M = get_dim_size(u_tok, 0);
    const int u_sh  = (MAX_M > 8) ? 6 : 5;
    const int k0_m  = (MAX_M > 8) ? 15 : 7;
    const int c_off = (MAX_M > 8) ? 160 : 80;

    int5 ucnt_c = {c_off, 0, 0, 0, 0};
    const int UC = s_i32_ld_g((__global__ int*)gen_addr(ucnt_c, u_chunks));
    const int total = UC * NG;
    int ts_arr[4], js_arr[4];

    for (int tid = start[0]; tid < end[0]; ++tid)
    for (int wi = tid; wi < total; wi += 24) {
        const int idx_u = wi / NG;
        const int grp = wi - idx_u * NG;
        int5 lc = {idx_u, 0, 0, 0, 0};
        const int code = s_i32_ld_g((__global__ int*)gen_addr(lc, u_chunks));
        const int u   = code >> u_sh;
        const int k0  = (code >> 2) & k0_m;
        const int cnt = (code & 3) + 1;
        int5 uc = {u, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        if (e < 0) continue;

        for (int q = 0; q < 4; ++q) {
            const int qq = (q < cnt) ? q : 0;
            int5 tc = {k0 + qq, u, 0, 0, 0};
            ts_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
            js_arr[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
        }
        const int n0 = grp << 8;
        int5 wc = {n0, 0, e, 0, 0}, bc = {n0, 0, e, 0, 0};
        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);

        const float64 z64 = 0.0f;
        for (int i = 0; i < 16; ++i) f8dm4_acc[i] = z64;

        const int t0 = ts_arr[0], t1 = ts_arr[1], t2 = ts_arr[2], t3 = ts_arr[3];
        const int j0 = js_arr[0], j1 = js_arr[1], j2 = js_arr[2], j3 = js_arr[3];
        int5 xc = {0, 0, j0, t0, 0};
        xc[0] = 0;
        xc[2] = j0; xc[3] = t0; minifloat256 x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[2] = j1; xc[3] = t1; minifloat256 x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[2] = j2; xc[3] = t2; minifloat256 x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[2] = j3; xc[3] = t3; minifloat256 x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[0] = 1;
        xc[2] = j0; xc[3] = t0; minifloat256 x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[2] = j1; xc[3] = t1; minifloat256 x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[2] = j2; xc[3] = t2; minifloat256 x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
        xc[2] = j3; xc[3] = t3; minifloat256 x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));

#define F4D_W4(WW, RN, KN) do { \
    uchar256 lo_, hi_; F8D_UNPACK((WW), lo_, hi_); \
    wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
    const int kn_l_ = (KN) & 127; \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0); \
    xc[1] = (KN) >> 7; xc[0] = kn_l_; xc[2] = j0; xc[3] = t0; x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); \
    b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0); \
    xc[2] = j1; xc[3] = t1; x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); \
    b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0); \
    xc[2] = j2; xc[3] = t2; x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); \
    b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3a, b3, 0); \
    xc[2] = j3; xc[3] = t3; x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); \
    b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0); \
    xc[0] = kn_l_ + 1; xc[2] = j0; xc[3] = t0; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); \
    b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0); \
    xc[2] = j1; xc[3] = t1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); \
    b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0); \
    xc[2] = j2; xc[3] = t2; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); \
    b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3b, b3, 0); \
    xc[2] = j3; xc[3] = t3; x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8)); \
} while (0)

#define FOLD4D(Q, BB, JQ, TQ) do { \
    xc[0] = kb & 7; xc[1] = kb >> 3; xc[2] = (JQ); xc[3] = (TQ); \
    const float64 sq_ = v_f32_ld_g((__global__ float*)gen_addr(xc, act_sc)); \
    f8dm4_acc[(Q)*4+0] = v_f32_mac_b((BB).v1 * sq_, sc.v1, f8dm4_acc[(Q)*4+0]); \
    f8dm4_acc[(Q)*4+1] = v_f32_mac_b((BB).v2 * sq_, sc.v2, f8dm4_acc[(Q)*4+1]); \
    f8dm4_acc[(Q)*4+2] = v_f32_mac_b((BB).v3 * sq_, sc.v3, f8dm4_acc[(Q)*4+2]); \
    f8dm4_acc[(Q)*4+3] = v_f32_mac_b((BB).v4 * sq_, sc.v4, f8dm4_acc[(Q)*4+3]); \
} while (0)

        #pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int h = 0; h < 2; ++h) {
                const int r = (kb << 3) + (h << 2);
                const int k = r << 1;
                F4D_W4(w0, r + 4, k + 2);
                F4D_W4(w1, r + 5, k + 4);
                F4D_W4(w2, r + 6, k + 6);
                F4D_W4(w3, r + 7, k + 8);
            }
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            FOLD4D(0, b0, j0, t0); FOLD4D(1, b1, j1, t1); FOLD4D(2, b2, j2, t2); FOLD4D(3, b3, j3, t3);
        }
        {
            const int kb = NB - 1;
            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            #pragma loop_unroll(1)
            for (int s = 0; s < 8; ++s) {
                const int r = (kb << 3) + s, k = r << 1;
                wc[1] = r; const uchar256 ww = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                uchar256 lo_, hi_; F8D_UNPACK(ww, lo_, hi_);
                xc[1] = k >> 7; xc[0] = k & 127;
                xc[2] = j0; xc[3] = t0; x0a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
                xc[2] = j1; xc[3] = t1; x1a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
                xc[2] = j2; xc[3] = t2; x2a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
                xc[2] = j3; xc[3] = t3; x3a = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
                b0 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x0a, b0, 0);
                b1 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x1a, b1, 0);
                b2 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x2a, b2, 0);
                b3 = v_f8_mac_acc32_b(*((minifloat256*)&lo_), x3a, b3, 0);
                xc[0] = (k & 127) + 1;
                xc[2] = j0; xc[3] = t0; x0b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
                xc[2] = j1; xc[3] = t1; x1b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
                xc[2] = j2; xc[3] = t2; x2b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
                xc[2] = j3; xc[3] = t3; x3b = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, act_f8));
                b0 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x0b, b0, 0);
                b1 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x1b, b1, 0);
                b2 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x2b, b2, 0);
                b3 = v_f8_mac_acc32_b(*((minifloat256*)&hi_), x3b, b3, 0);
            }
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            FOLD4D(0, b0, j0, t0); FOLD4D(1, b1, j1, t1); FOLD4D(2, b2, j2, t2); FOLD4D(3, b3, j3, t3);
        }

        int5 gc = {e, 0, 0, 0, 0}; const float64 sd = v_f32_ld_g((__global__ float*)gen_addr(gc, g));
        #pragma loop_unroll(1)
        for (int q = 0; q < cnt; ++q) {
            float64_pair_t ra = {f8dm4_acc[q*4+0] * sd, f8dm4_acc[q*4+2] * sd};
            float64_pair_t rb = {f8dm4_acc[q*4+1] * sd, f8dm4_acc[q*4+3] * sd};
            int5 oc = {n0, js_arr[q], ts_arr[q], 0, 0};
            v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(ra));
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, ys, v_convert_f32_to_bf16_all_b(rb));
        }
    }
}
