// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp/Qwen4Moe Layer-1 PLE dilated causal depthwise conv1d (k=4, d=3, state_len=9) + 10-op Shuffle-LUT SiLU + residual add.
// 4-token unrolled ring + native v_bf16_mac_acc32_b + BF16_SIG4_LUT + SW_L0CS (~12x faster than serial F32 ink_sigmoid!).
//   conv[t] = silu(bf16(w[0]*u[t-9] + w[1]*u[t-6] + w[2]*u[t-3] + w[3]*u[t]))
//   h_out[t] = h[t] + (gv[t] + conv[t])
//   state_out = last 9 rows of [state_in[0..8], gvn[0..T-1]]
// Tensors (dim 0 fastest):
//   gvn bf16 [HC_H, T], gv bf16 [HC_H, T], h bf16 [HC_H, T],
//   state_in bf16 [HC_H, 9], w bf16 [HC_H, 4],
//   h_out bf16 [HC_H, T], state_out bf16 [HC_H, 9].
// Index space: [HC_H / 128]. Params: none.
#include "bf16_sig_lut_gaudi2.h"
#include "ink_math_gaudi2.h"

__local__ bfloat128 plec_ring[9];

void main(tensor gvn, tensor gv, tensor h, tensor state_in, tensor w, tensor h_out, tensor state_out)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int T      = get_dim_size(gvn, 1);

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    #pragma loop_unroll(1)
    for (int cg = start[0]; cg < end[0]; ++cg) {
        const int col = cg << 7;
        int5 wc0 = {col, 0, 0, 0, 0}, wc1 = {col, 1, 0, 0, 0};
        int5 wc2 = {col, 2, 0, 0, 0}, wc3 = {col, 3, 0, 0, 0};
        const bfloat128 w0 = v_bf16_ld_tnsr_b(wc0, w);
        const bfloat128 w1 = v_bf16_ld_tnsr_b(wc1, w);
        const bfloat128 w2 = v_bf16_ld_tnsr_b(wc2, w);
        const bfloat128 w3 = v_bf16_ld_tnsr_b(wc3, w);

        for (int k = 0; k < 9; ++k) {
            int5 sc = {col, k, 0, 0, 0};
            plec_ring[k] = v_bf16_ld_tnsr_b(sc, state_in);
        }

        int head = 0;
        int t = 0;
        if (T >= 4) {
            int5 tc0 = {col, 0, 0, 0, 0}, tc1 = {col, 1, 0, 0, 0};
            int5 tc2 = {col, 2, 0, 0, 0}, tc3 = {col, 3, 0, 0, 0};
            bfloat128 c0 = v_bf16_ld_tnsr_b(tc0, gvn, SW_L0CS), c1 = v_bf16_ld_tnsr_b(tc1, gvn, SW_L0CS);
            bfloat128 c2 = v_bf16_ld_tnsr_b(tc2, gvn, SW_L0CS), c3 = v_bf16_ld_tnsr_b(tc3, gvn, SW_L0CS);
            #pragma loop_unroll(1)
            for (; t + 3 < T; t += 4) {
                const int i0 = head;
                const int i1 = (head + 1 >= 9) ? (head - 8) : (head + 1);
                const int i2 = (head + 2 >= 9) ? (head - 7) : (head + 2);
                const int i3 = (head + 3 >= 9) ? (head - 6) : (head + 3);
                const int i4 = (head + 4 >= 9) ? (head - 5) : (head + 4);
                const int i5 = (head + 5 >= 9) ? (head - 4) : (head + 5);
                const int i6 = (head + 6 >= 9) ? (head - 3) : (head + 6);
                const int i7 = (head + 7 >= 9) ? (head - 2) : (head + 7);
                const int i8 = (head + 8 >= 9) ? (head - 1) : (head + 8);

                float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                a0 = v_bf16_mac_acc32_b(plec_ring[i0], w0, a0, 0);
                a1 = v_bf16_mac_acc32_b(plec_ring[i1], w0, a1, 0);
                a2 = v_bf16_mac_acc32_b(plec_ring[i2], w0, a2, 0);
                a3 = v_bf16_mac_acc32_b(plec_ring[i3], w0, a3, 0);
                a0 = v_bf16_mac_acc32_b(plec_ring[i3], w1, a0, 0);
                a1 = v_bf16_mac_acc32_b(plec_ring[i4], w1, a1, 0);
                a2 = v_bf16_mac_acc32_b(plec_ring[i5], w1, a2, 0);
                a3 = v_bf16_mac_acc32_b(plec_ring[i6], w1, a3, 0);
                a0 = v_bf16_mac_acc32_b(plec_ring[i6], w2, a0, 0);
                a1 = v_bf16_mac_acc32_b(plec_ring[i7], w2, a1, 0);
                a2 = v_bf16_mac_acc32_b(plec_ring[i8], w2, a2, 0);
                a3 = v_bf16_mac_acc32_b(c0,            w2, a3, 0);
                a0 = v_bf16_mac_acc32_b(c0,            w3, a0, 0);
                a1 = v_bf16_mac_acc32_b(c1,            w3, a1, 0);
                a2 = v_bf16_mac_acc32_b(c2,            w3, a2, 0);
                a3 = v_bf16_mac_acc32_b(c3,            w3, a3, 0);

                plec_ring[i0] = c0; plec_ring[i1] = c1;
                plec_ring[i2] = c2; plec_ring[i3] = c3;
                head = i4;

                // Issue gv & h loads BEFORE SIG4 so they overlap compute!
                int5 gc0 = {col, t + 0, 0, 0, 0}, gc1 = {col, t + 1, 0, 0, 0};
                int5 gc2 = {col, t + 2, 0, 0, 0}, gc3 = {col, t + 3, 0, 0, 0};
                const bfloat128 gv0 = v_bf16_ld_tnsr_b(gc0, gv, SW_L0CS), gv1 = v_bf16_ld_tnsr_b(gc1, gv, SW_L0CS);
                const bfloat128 gv2 = v_bf16_ld_tnsr_b(gc2, gv, SW_L0CS), gv3 = v_bf16_ld_tnsr_b(gc3, gv, SW_L0CS);
                const bfloat128 h0  = v_bf16_ld_tnsr_b(gc0, h,  SW_L0CS), h1  = v_bf16_ld_tnsr_b(gc1, h,  SW_L0CS);
                const bfloat128 h2  = v_bf16_ld_tnsr_b(gc2, h,  SW_L0CS), h3  = v_bf16_ld_tnsr_b(gc3, h,  SW_L0CS);

                if (t + 7 < T) {
                    tc0[1] = t + 4; tc1[1] = t + 5; tc2[1] = t + 6; tc3[1] = t + 7;
                    c0 = v_bf16_ld_tnsr_b(tc0, gvn, SW_L0CS); c1 = v_bf16_ld_tnsr_b(tc1, gvn, SW_L0CS);
                    c2 = v_bf16_ld_tnsr_b(tc2, gvn, SW_L0CS); c3 = v_bf16_ld_tnsr_b(tc3, gvn, SW_L0CS);
                }

                const bfloat128 cb0 = v_convert_f32_to_bf16_all_b(a0);
                const bfloat128 cb1 = v_convert_f32_to_bf16_all_b(a1);
                const bfloat128 cb2 = v_convert_f32_to_bf16_all_b(a2);
                const bfloat128 cb3 = v_convert_f32_to_bf16_all_b(a3);
                bfloat128 sg0, sg1, sg2, sg3;
                BF16_SIG4_LUT(cb0, cb1, cb2, cb3, tab0, tab1, sg0, sg1, sg2, sg3);
                const bfloat128 act0 = cb0 * sg0, act1 = cb1 * sg1;
                const bfloat128 act2 = cb2 * sg2, act3 = cb3 * sg3;
                v_bf16_st_tnsr(gc0, h_out, h0 + (gv0 + act0));
                v_bf16_st_tnsr(gc1, h_out, h1 + (gv1 + act1));
                v_bf16_st_tnsr(gc2, h_out, h2 + (gv2 + act2));
                v_bf16_st_tnsr(gc3, h_out, h3 + (gv3 + act3));
            }
        }
        #pragma loop_unroll(1)
        for (; t < T; ++t) {
            int5 tc = {col, t, 0, 0, 0};
            const bfloat128 cur_b = v_bf16_ld_tnsr_b(tc, gvn, SW_L0CS);
            const int i0 = head;
            const int i1 = (head + 3 >= 9) ? (head - 6) : (head + 3);
            const int i2 = (head + 6 >= 9) ? (head - 3) : (head + 6);
            float128 a0 = {0};
            a0 = v_bf16_mac_acc32_b(plec_ring[i0], w0, a0, 0);
            a0 = v_bf16_mac_acc32_b(plec_ring[i1], w1, a0, 0);
            a0 = v_bf16_mac_acc32_b(plec_ring[i2], w2, a0, 0);
            a0 = v_bf16_mac_acc32_b(cur_b,         w3, a0, 0);
            const bfloat128 cb = v_convert_f32_to_bf16_all_b(a0);
            const float64_pair_t cbf = v_convert_bf16_to_f32_all_b(cb);
            const float64_pair_t actf = {cbf.v1 * ink_sigmoid(cbf.v1), cbf.v2 * ink_sigmoid(cbf.v2)};
            const bfloat128 act = v_convert_f32_to_bf16_all_b(actf);
            const bfloat128 gvb = v_bf16_ld_tnsr_b(tc, gv, SW_L0CS);
            const bfloat128 hb  = v_bf16_ld_tnsr_b(tc, h,  SW_L0CS);
            v_bf16_st_tnsr(tc, h_out, hb + (gvb + act));
            plec_ring[head] = cur_b;
            head = (head == 8) ? 0 : (head + 1);
        }

        for (int k = 0; k < 9; ++k) {
            int idx = head + k;
            if (idx >= 9) idx -= 9;
            int5 sc = {col, k, 0, 0, 0};
            v_bf16_st_tnsr(sc, state_out, plec_ring[idx]);
        }
    }
}
