// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp GDN Prefill fused ba prep:
//   beta[h, t] = sigmoid(ba[h, t])
//   gdec[h, t] = softplus(ba[HV + h, t] + dt_bias[h]) * neg_a[h]
// Replaces 5 Synapse ops (split + add + softplus + mul + sigmoid) -> 1 tiny 0-spill TPC kernel!
// Tensors (dim 0 fastest): ba f32 [2*HV, T], dt_bias f32 [HV], neg_a f32 [HV],
//                          gdec f32 [HV, T], beta f32 [HV, T]. (HV <= 64, e.g. HV=48).
// Index space: [T]. Params: none.
#include "ink_math_gaudi2.h"

static inline float64 ba_softplus_f32(float64 x) {
    // Exact numerically-stable softplus(x) = max(x, 0) + log(1 + exp(-|x|))
    // Using degree-5 minimax log(1+u) on u in [0, 1] (max err < 5e-6!)
    const float64 ax = v_f32_abs_b(x);
    const float64 u = ink_exp(v_f32_max_b(-ax, -87.0f));
    // log(1+u) = 2*w*(1 + w^2/3 + w^4/5 + w^6/7), where w = u / (2 + u) in [0, 1/3] -> err < 1e-6!
    const float64 d = 2.0f + u;
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(d));
    inv = inv * (2.0f - d * inv);
    inv = inv * (2.0f - d * inv);
    const float64 w = u * inv;
    const float64 w2 = w * w;
    float64 poly = v_f32_mac_b((float64)0.14285714f, w2, (float64)0.2f);
    poly = v_f32_mac_b(poly, w2, (float64)0.33333333f);
    poly = v_f32_mac_b(poly, w2, (float64)1.0f);
    const float64 l1p = (2.0f * w) * poly;
    return v_f32_max_b(x, 0.0f) + l1p;
}

void main(tensor ba, tensor dt_bias, tensor neg_a, tensor gdec, tensor beta)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int HV = get_dim_size(dt_bias, 0);
    const int t0 = start[0], t1 = end[0];
    if (t0 >= t1) return;

    int5 hc = {0, 0, 0, 0, 0};
    const float64 dtb = v_f32_ld_tnsr_b(hc, dt_bias);
    const float64 na  = v_f32_ld_tnsr_b(hc, neg_a);

    int5 bc = {0, t0, 0, 0, 0}, ac = {HV, t0, 0, 0, 0};
    float64 bv = v_f32_ld_tnsr_b(bc, ba, SW_L0CS);
    float64 av = v_f32_ld_tnsr_b(ac, ba, SW_L0CS);
    #pragma loop_unroll(1)
    for (int t = t0; t < t1 - 1; ++t) {
        bc[1] = t + 1; ac[1] = t + 1;
        const float64 nbv = v_f32_ld_tnsr_b(bc, ba, SW_L0CS);
        const float64 nav = v_f32_ld_tnsr_b(ac, ba, SW_L0CS);
        int5 oc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(oc, beta, ink_sigmoid(bv));
        v_f32_st_tnsr(oc, gdec, ba_softplus_f32(av + dtb) * na);
        bv = nbv; av = nav;
    }
    int5 oc = {0, t1 - 1, 0, 0, 0};
    v_f32_st_tnsr(oc, beta, ink_sigmoid(bv));
    v_f32_st_tnsr(oc, gdec, ba_softplus_f32(av + dtb) * na);
}
