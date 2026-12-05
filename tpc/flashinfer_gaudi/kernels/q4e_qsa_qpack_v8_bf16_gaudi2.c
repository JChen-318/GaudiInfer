// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct T<=8 QSA Q head packer (LUT-free):
// Transposes attn_qkv_prep output q_in bf16 [256, 24, T] -> q_kv bf16 [256, 12*T, 2]
// so row r = t*12 + g belongs to KV head kv in {0, 1} for single-stage MME v8_qk_{S}.
// Index space: [24 * T] (192 items across 24 TPCs for T=8 -> < 1 us). Params: none.

void main(tensor q_in, tensor q_kv)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    const int NH = get_dim_size(q_in, 1);  // 24 or 16
    const int G  = NH >> 1;                // 12 or 8

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t = idx / NH;
        const int h = idx - t * NH;
        const int kv = h / G;
        const int g  = h - kv * G;
        int5 sc0 = {0,   h, t, 0, 0};
        int5 sc1 = {128, h, t, 0, 0};
        int5 dc0 = {0,   t * G + g, kv, 0, 0};
        int5 dc1 = {128, t * G + g, kv, 0, 0};
        v_bf16_st_tnsr(dc0, q_kv, v_bf16_ld_tnsr_b(sc0, q_in));
        v_bf16_st_tnsr(dc1, q_kv, v_bf16_ld_tnsr_b(sc1, q_in));
    }
}
