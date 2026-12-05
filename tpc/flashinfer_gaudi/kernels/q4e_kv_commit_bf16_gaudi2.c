// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp KV cache commit for D=256 (head-major [KV=2, cap, 256], TPC dim 0 fastest = [256, cap, 2]).
// Copies k_new [256, T, KV] and v_new [256, T, KV] to rows[t] of kc, vc (rows[t] < 0 skipped).
// Index space: [KV, T]. Params: none.
void main(tensor k_new, tensor v_new, tensor rows, tensor kc, tensor vc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    for (int t = start[1]; t < end[1]; ++t) {
        int5 rc = {t, 0, 0, 0, 0};
        const int r = s_i32_ld_g((__global__ int*)gen_addr(rc, rows));
        if (r < 0) continue;
        for (int h = start[0]; h < end[0]; ++h) {
            int5 src = {0, t, h, 0, 0};
            int5 dst = {0, r, h, 0, 0};
            v_bf16_st_tnsr(dst, kc, v_bf16_ld_tnsr_b(src, k_new));
            v_bf16_st_tnsr(dst, vc, v_bf16_ld_tnsr_b(src, v_new));
            src[0] = 128; dst[0] = 128;
            v_bf16_st_tnsr(dst, kc, v_bf16_ld_tnsr_b(src, k_new));
            v_bf16_st_tnsr(dst, vc, v_bf16_ld_tnsr_b(src, v_new));
        }
    }
}
