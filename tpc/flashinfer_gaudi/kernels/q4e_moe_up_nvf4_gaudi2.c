// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp NVFP4 routed-expert gate/up GEMV + standard SwiGLU (silu(gate) * up), LUT-free (Direct & Synapse safe).
// Derived from ink_dmoe_up9_nvf4_gaudi2.c: exact 5-op NVF4_UNPACK_ASH + 4-stage SWP + block-16 scaling.
// Tensors (dim 0 fastest):
//   x    bf16 [H=2560, T]
//   idx  i32  [J=10, T]
//   w    u8   [2F=1280, H/2=1280, E=512]   (interleaved gate_0, up_0, ...; low nibble=even k, high nibble=odd k)
//   bs   f8   [2F=1280, H/16=160, E=512]   (Gaudi2 fp8_143(scale / 8))
//   g    f32  [2, E=512]                   (g[0, e] = gate_s2 * 512, g[1, e] = up_s2 * 512)
//   act  bf16 [F=640, J=10, T]
// Index space: [NG * J * T] where NG = 2F / 256 = 5, J = 10 -> 50 * T. Params: none.
#include "ink_math_gaudi2.h"

#define NVF4_UNPACK_ASH(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

static inline float64 bf16r_v(float64 v) {
    float64_pair_t p;
    p.v1 = v; p.v2 = v;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

void main(tensor x, tensor idx, tensor w, tensor bs, tensor g, tensor act)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(w, 1) * 2;
    const int NB = K >> 4;
    const int NG = get_dim_size(w, 0) >> 8;  // 1280 / 256 = 5
    const int JJ = get_dim_size(idx, 0);     // 10

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int u = wi / NG;
        const int grp = wi - u * NG;
        const int t = u / JJ;
        const int j = u - t * JJ;

        int5 ic = {j, t, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
        const int n0 = grp << 8;
        if (e < 0) {
            int5 oc = {n0 >> 1, j, t, 0, 0};
            v_bf16_st_tnsr(oc, act, (bfloat128)0);
            continue;
        }

        float128 g0 = {0}, u0 = {0};
        int5 wc = {n0, 0, e, 0, 0};
        int5 bc = {n0, 0, e, 0, 0};
        int5 xc = {0, t, 0, 0, 0};

        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; minifloat256 bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
        xc[0] = 0; bfloat128 xa = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 1; bfloat128 xb = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 2; bfloat128 xd = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 3; bfloat128 xe = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define PIPE_NV(WW, XA, XB, R_NEXT, K_NEXT, DO_W, DO_X) do { \
            uchar256 lo_, hi_; \
            NVF4_UNPACK_ASH((WW), lo_, hi_); \
            if (DO_W) { wc[1] = (R_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
            const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo_)); \
            const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi_)); \
            bg = v_bf16_mac_acc32_b(pl_.v1, (XA), bg, 0); \
            bu = v_bf16_mac_acc32_b(pl_.v2, (XA), bu, 0); \
            if (DO_X) { xc[0] = (K_NEXT); (XA) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
            bg = v_bf16_mac_acc32_b(ph_.v1, (XB), bg, 0); \
            bu = v_bf16_mac_acc32_b(ph_.v2, (XB), bu, 0); \
            if (DO_X) { xc[0] = (K_NEXT) + 1; (XB) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
        } while (0)

#pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int r = kb << 3, k = kb << 4;
            float128 bg = {0}, bu = {0};
            PIPE_NV(w0, xa, xb, r + 4,  k + 4,  1, 1);
            PIPE_NV(w1, xd, xe, r + 5,  k + 6,  1, 1);
            PIPE_NV(w2, xa, xb, r + 6,  k + 8,  1, 1);
            PIPE_NV(w3, xd, xe, r + 7,  k + 10, 1, 1);
            PIPE_NV(w0, xa, xb, r + 8,  k + 12, 1, 1);
            PIPE_NV(w1, xd, xe, r + 9,  k + 14, 1, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            bc[1] = kb + 1; bs_cur = v_f8_ld_tnsr_b(bc, bs, SW_L0CS);
            PIPE_NV(w2, xa, xb, r + 10, k + 16, 1, 1);
            PIPE_NV(w3, xd, xe, r + 11, k + 18, 1, 1);
            g0 = v_f32_mac_x2_b(bg, sc.v1, sc.v3, g0, 0);
            u0 = v_f32_mac_x2_b(bu, sc.v2, sc.v4, u0, 0);
        }
        {
            const int kb = NB - 1, r = kb << 3, k = kb << 4;
            float128 bg = {0}, bu = {0};
            PIPE_NV(w0, xa, xb, r + 4, k + 4,  1, 1);
            PIPE_NV(w1, xd, xe, r + 5, k + 6,  1, 1);
            PIPE_NV(w2, xa, xb, r + 6, k + 8,  1, 1);
            PIPE_NV(w3, xd, xe, r + 7, k + 10, 1, 1);
            PIPE_NV(w0, xa, xb, 0,     k + 12, 0, 1);
            PIPE_NV(w1, xd, xe, 0,     k + 14, 0, 1);
            const float256 sc = v_convert_f8_to_f32_all_b(bs_cur);
            PIPE_NV(w2, xa, xb, 0,     0,      0, 0);
            PIPE_NV(w3, xd, xe, 0,     0,      0, 0);
            g0 = v_f32_mac_x2_b(bg, sc.v1, sc.v3, g0, 0);
            u0 = v_f32_mac_x2_b(bu, sc.v2, sc.v4, u0, 0);
        }
#undef PIPE_NV

        int5 gc = {0, e, 0, 0, 0};
        const float64 sg = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, g));
        gc[0] = 1;
        const float64 su = (float64)s_f32_ld_g((__global__ float*)gen_addr(gc, g));

        const float64 ge = bf16r_v(g0.v1 * sg);
        const float64 go = bf16r_v(g0.v2 * sg);
        const float64 ue = bf16r_v(u0.v1 * su);
        const float64 uo = bf16r_v(u0.v2 * su);

        // Standard SwiGLU: silu(g) * u = (g * sigmoid(g)) * u
        float64_pair_t ap;
        ap.v1 = (ge * ink_sigmoid(ge)) * ue;
        ap.v2 = (go * ink_sigmoid(go)) * uo;
        int5 oc = {n0 >> 1, j, t, 0, 0};
        v_bf16_st_tnsr(oc, act, v_convert_f32_to_bf16_all_b(ap));
    }
}
