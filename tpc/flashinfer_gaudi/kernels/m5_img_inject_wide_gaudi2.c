// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL 24-TPC BF16 Image Embedding Injection across all 3 WideResidual streams.
// Tensors (dim 0 fastest):
//   feats    bf16 [H=3072, F_virt]
//   src_rows i32  [4096]
//   dst_rows i32  [4096]
//   streams  bf16 [3*H=9216, T_virt]
// Scalar param (SRF 0): int n_inj.
// Index space: [24]. Each TPC core v in [0..23] processes d = v << 7 and replicates the
// loaded 128-wide BF16 feature slice to streams rows (d, dst), (d+H, dst), (d+2*H, dst).

void main(tensor feats, tensor src_rows, tensor dst_rows, tensor streams, int n_inj)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(feats, 0);

    for (int v = start[0]; v < end[0]; ++v) {
        const int d = v << 7;
        for (int k = 0; k < n_inj; ++k) {
            int5 rc = {k, 0, 0, 0, 0};
            const int sr = s_i32_ld_g((__global__ int*)gen_addr(rc, src_rows));
            const int dr = s_i32_ld_g((__global__ int*)gen_addr(rc, dst_rows));

            int5 fc = {d, sr, 0, 0, 0};
            const bfloat128 x = v_bf16_ld_tnsr_b(fc, feats, SW_L0CS);

            int5 o0 = {d,         dr, 0, 0, 0};
            int5 o1 = {d + H,     dr, 0, 0, 0};
            int5 o2 = {d + 2 * H, dr, 0, 0, 0};
            v_bf16_st_tnsr(o0, streams, x);
            v_bf16_st_tnsr(o1, streams, x);
            v_bf16_st_tnsr(o2, streams, x);
        }
    }
}
