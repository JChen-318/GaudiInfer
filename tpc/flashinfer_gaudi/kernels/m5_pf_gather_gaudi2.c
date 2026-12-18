// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct Prefill 24-TPC expert-contiguous latent gather (L=768 = 6 x bfloat128).
// Loads per-TPC cursors cur_slm[e] = exp_base[e] + off[e, tid] into 2 KiB SLM, reads each token's
// latent vector ONCE into 6 VRF registers, scatters to all J=10 experts, and records slot_row[j, t].
// Tensors (dim 0 fastest):
//   x        bf16 [L=768, T]
//   idx      i32  [J=10, T]
//   off      i32  [E=512, 24]
//   exp_base i32  [E+1=513]
//   x_flat   bf16 [L=768, R_flat]
//   slot_row i32  [J=10, T]
// Index space: [24]. Params: none.

__local__ int m5_cur_slm[512];

void main(tensor x, tensor idx, tensor off, tensor exp_base, tensor x_flat, tensor slot_row)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int L  = get_dim_size(x, 0);
    const int NV = L >> 7;  // 6
    const int JJ = get_dim_size(idx, 0);
    const int T  = get_dim_size(idx, 1);
    const int E  = get_dim_size(off, 0);
    const int per = (T + 23) / 24;

    bfloat128 xbuf[6];

    for (int tid = start[0]; tid < end[0]; ++tid) {
        for (int e = 0; e < E; ++e) {
            int5 ec = {e, 0, 0, 0, 0};
            int5 oc = {e, tid, 0, 0, 0};
            m5_cur_slm[e] = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base)) +
                            s_i32_ld_g((__global__ int*)gen_addr(oc, off));
        }

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > T) t1 = T;
        for (int t = t0; t < t1; ++t) {
            for (int v = 0; v < NV; ++v) {
                int5 xc = {v << 7, t, 0, 0, 0};
                xbuf[v] = v_bf16_ld_tnsr_b(xc, x, SW_L0CS);
            }
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
                if (e < 0 || e >= E) {
                    s_i32_st_g((__global__ int*)gen_addr(ic, slot_row), -1);
                    continue;
                }
                const int r = m5_cur_slm[e]++;
                s_i32_st_g((__global__ int*)gen_addr(ic, slot_row), r);
                for (int v = 0; v < NV; v += 2) {
                    int5 dc0 = {v << 7,       r, 0, 0, 0};
                    int5 dc1 = {(v + 1) << 7, r, 0, 0, 0};
                    v_bf16_st_tnsr(dc0, x_flat, xbuf[v]);
                    v_bf16_st_tnsr(dc1, x_flat, xbuf[v + 1]);
                }
            }
        }
    }
    cache_flush();
}
