// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp DFlash2 attention merge + transpose [KV=8, B*4, 128] -> [B, NH*128=4096] (LUT-free, Direct safe):
//   ao[(kv*4 + g)*128 + d, b] = bf16(o_ctx[d, b*4 + g, kv] + o_blk[d, b*4 + g, kv])
// Index space: [32 * B] (each item handles 1 head x 128 dims -> 256 items across 24 TPCs). Params: none.

void main(tensor o_ctx, tensor o_blk, tensor ao)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NH = get_dim_size(ao, 0) >> 7;     // 32 (Qwen4Exp) or 16 (Qwen4-35B)
    const int KV = get_dim_size(o_ctx, 2);       // 8 or 2
    const int G  = NH / KV;                      // 4 or 8

    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int b  = idx / NH;
        const int h  = idx - b * NH;
        const int kv = h / G;
        const int g  = h - kv * G;
        int5 sc = {0, b * G + g, kv, 0, 0};
        const float64_pair_t c = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, o_ctx));
        const float64_pair_t k = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, o_blk));
        float64_pair_t s;
        s.v1 = c.v1 + k.v1;
        s.v2 = c.v2 + k.v2;
        int5 oc = {h << 7, b, 0, 0, 0};
        v_bf16_st_tnsr(oc, ao, v_convert_f32_to_bf16_all_b(s));
    }
}
