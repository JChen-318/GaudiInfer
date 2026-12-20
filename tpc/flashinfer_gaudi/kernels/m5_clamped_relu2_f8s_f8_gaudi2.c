// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL Fused FP8-Rescale + 4-Way Interleaved Pade Clamped-ReLU2 + Row-Wide FP8 Quant!
// L0C-cached w_sc_int + precomputed butterfly masks + BF16 vmax & Pass 2 scaling!
// Tensors (dim 0 fastest):
//   raw      bf16 [D, T]      (D in {4096, 12288}, multiple of 256)
//   x_sc     f32  [1, T]
//   w_sc_int f32  [D]         (pre-interleaved [even 64, odd 64] per 128)
//   out_f8   f8   [D, T]
//   out_sc   f32  [1, T]
// Scalar param (SRF 0): clamp_scale (float, 16.0f).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ bfloat128 m5_cr_vlm[96];

void main(tensor raw, tensor x_sc, tensor w_sc_int, tensor out_f8, tensor out_sc, float clamp_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(raw, 0);
    const int NV = D >> 7;
    const float inv_scale = ink_srecip(clamp_scale);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 xc = {0, t, 0, 0, 0};
        const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
        bfloat128 mx = (bfloat128)(bf16)0.0f;

        #pragma loop_unroll(1)
        for (int v = 0; v < NV; v += 2) {
            const int d0 = v << 7;
            const int d1 = (v + 1) << 7;
            int5 c0 = {d0, t, 0, 0, 0}, c1c = {d1, t, 0, 0, 0};
            const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0,  raw, SW_L0CS));
            const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, raw, SW_L0CS));

            int5 w0 = {d0, 0, 0, 0, 0}, w1 = {d0 + 64, 0, 0, 0, 0};
            int5 w2 = {d1, 0, 0, 0, 0}, w3 = {d1 + 64, 0, 0, 0, 0};
            const float64 f0 = (r0.v1 * xs) * v_f32_ld_tnsr_b(w0, w_sc_int, 0);
            const float64 f1 = (r0.v2 * xs) * v_f32_ld_tnsr_b(w1, w_sc_int, 0);
            const float64 f2 = (r1.v1 * xs) * v_f32_ld_tnsr_b(w2, w_sc_int, 0);
            const float64 f3 = (r1.v2 * xs) * v_f32_ld_tnsr_b(w3, w_sc_int, 0);

            const float64 x0 = v_f32_min_b(v_f32_max_b(f0 * inv_scale, 0.0f), 4.97f);
            const float64 x1 = v_f32_min_b(v_f32_max_b(f1 * inv_scale, 0.0f), 4.97f);
            const float64 x2 = v_f32_min_b(v_f32_max_b(f2 * inv_scale, 0.0f), 4.97f);
            const float64 x3 = v_f32_min_b(v_f32_max_b(f3 * inv_scale, 0.0f), 4.97f);
            const float64 q0 = x0 * x0, q1 = x1 * x1, q2 = x2 * x2, q3 = x3 * x3;

            float64 n0 = q0 + 378.0f, n1 = q1 + 378.0f, n2 = q2 + 378.0f, n3 = q3 + 378.0f;
            n0 = v_f32_mac_b(n0, q0, 17325.0f);  n1 = v_f32_mac_b(n1, q1, 17325.0f);
            n2 = v_f32_mac_b(n2, q2, 17325.0f);  n3 = v_f32_mac_b(n3, q3, 17325.0f);
            n0 = v_f32_mac_b(n0, q0, 135135.0f); n1 = v_f32_mac_b(n1, q1, 135135.0f);
            n2 = v_f32_mac_b(n2, q2, 135135.0f); n3 = v_f32_mac_b(n3, q3, 135135.0f);

            float64 dn0 = v_f32_mac_b(q0, 28.0f, 3150.0f), dn1 = v_f32_mac_b(q1, 28.0f, 3150.0f);
            float64 dn2 = v_f32_mac_b(q2, 28.0f, 3150.0f), dn3 = v_f32_mac_b(q3, 28.0f, 3150.0f);
            dn0 = v_f32_mac_b(dn0, q0, 62370.0f);  dn1 = v_f32_mac_b(dn1, q1, 62370.0f);
            dn2 = v_f32_mac_b(dn2, q2, 62370.0f);  dn3 = v_f32_mac_b(dn3, q3, 62370.0f);
            dn0 = v_f32_mac_b(dn0, q0, 135135.0f); dn1 = v_f32_mac_b(dn1, q1, 135135.0f);
            dn2 = v_f32_mac_b(dn2, q2, 135135.0f); dn3 = v_f32_mac_b(dn3, q3, 135135.0f);

            float64 rv0 = as_float64((int64)0x7ef311c3 - as_int64(dn0));
            float64 rv1 = as_float64((int64)0x7ef311c3 - as_int64(dn1));
            float64 rv2 = as_float64((int64)0x7ef311c3 - as_int64(dn2));
            float64 rv3 = as_float64((int64)0x7ef311c3 - as_int64(dn3));
            rv0 = rv0 * (2.0f - dn0 * rv0); rv1 = rv1 * (2.0f - dn1 * rv1);
            rv2 = rv2 * (2.0f - dn2 * rv2); rv3 = rv3 * (2.0f - dn3 * rv3);
            rv0 = rv0 * (2.0f - dn0 * rv0); rv1 = rv1 * (2.0f - dn1 * rv1);
            rv2 = rv2 * (2.0f - dn2 * rv2); rv3 = rv3 * (2.0f - dn3 * rv3);

            float64_pair_t p0, p1;
            p0.v1 = v_f32_min_b((n0 * x0) * rv0, 1.0f) * clamp_scale;
            p0.v2 = v_f32_min_b((n1 * x1) * rv1, 1.0f) * clamp_scale;
            p1.v1 = v_f32_min_b((n2 * x2) * rv2, 1.0f) * clamp_scale;
            p1.v2 = v_f32_min_b((n3 * x3) * rv3, 1.0f) * clamp_scale;

            const float64_pair_t b0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p0));
            const float64_pair_t b1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p1));
            float64_pair_t o0, o1;
            o0.v1 = b0.v1 * b0.v1; o0.v2 = b0.v2 * b0.v2;
            o1.v1 = b1.v1 * b1.v1; o1.v2 = b1.v2 * b1.v2;
            const bfloat128 ob0 = v_convert_f32_to_bf16_all_b(o0);
            const bfloat128 ob1 = v_convert_f32_to_bf16_all_b(o1);
            m5_cr_vlm[v]     = ob0;
            m5_cr_vlm[v + 1] = ob1;
            mx = v_bf16_max_b(mx, v_bf16_max_b(ob0, ob1));
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
        float64 rmax = v_f32_max_b(v_f32_max_b(mxf.v1, mxf.v2), 1.0e-12f);
        rmax = v_f32_max_b(rmax, v_f32_mov_dual_group_all_b(rmax, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
        rmax = v_f32_max_b(rmax, v_f32_mov_dual_group_all_b(rmax, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
        rmax = v_f32_max_b(rmax, v_f32_mov_group_b(rmax, 0xffffffff, 63, 0));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, c4, 0, rmax));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, c2, 0, rmax));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, c1, 0, rmax));

        const float64 sc_v = (rmax + 1.0e-8f) * (1.0f / 240.0f);
        const float64 inv_s = m5_recip64(sc_v);
        const float64_pair_t invp = {inv_s, inv_s};
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(invp);
        int5 sc_c = {0, t, 0, 0, 0};
        v_f32_st_tnsr(sc_c, out_sc, sc_v);

        #pragma loop_unroll(1)
        for (int v = 0; v < NV; v += 2) {
            int5 oc = {v << 7, t, 0, 0, 0};
            v_f8_st_tnsr(oc, out_f8, m5_pack_f8_pair256(m5_cr_vlm[v] * inv_b, m5_cr_vlm[v + 1] * inv_b));
        }
    }
}
