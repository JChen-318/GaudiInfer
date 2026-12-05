// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Prefill Rolling-SRAM QSA Indexer: pack strided rows idx_q[:, :, t << stride_sh] -> iq_s[:, :, t] into SRAM!
// Tensors (dim 0 fastest):
//   idx_q  bf16 [128, 4, T]              (HBM)
//   iq_s   bf16 [128, 4, T >> stride_sh] (SRAM, <= 4.0 MiB for T=8192)
// Index space: [T >> stride_sh]. Params (SRF): stride_sh (i32: 1 for s2, 2 for s4, 3 for s8).

void main(tensor idx_q, tensor iq_s, int stride_sh)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        const int ts = t << stride_sh;
        int5 s0 = {0, 0, ts, 0, 0}, s1 = {0, 1, ts, 0, 0};
        int5 s2 = {0, 2, ts, 0, 0}, s3 = {0, 3, ts, 0, 0};
        const bfloat128 v0 = v_bf16_ld_tnsr_b(s0, idx_q, SW_L0CS);
        const bfloat128 v1 = v_bf16_ld_tnsr_b(s1, idx_q, SW_L0CS);
        const bfloat128 v2 = v_bf16_ld_tnsr_b(s2, idx_q, SW_L0CS);
        const bfloat128 v3 = v_bf16_ld_tnsr_b(s3, idx_q, SW_L0CS);
        int5 d0 = {0, 0, t, 0, 0}, d1 = {0, 1, t, 0, 0};
        int5 d2 = {0, 2, t, 0, 0}, d3 = {0, 3, t, 0, 0};
        v_bf16_st_tnsr(d0, iq_s, v0);
        v_bf16_st_tnsr(d1, iq_s, v1);
        v_bf16_st_tnsr(d2, iq_s, v2);
        v_bf16_st_tnsr(d3, iq_s, v3);
    }
}
