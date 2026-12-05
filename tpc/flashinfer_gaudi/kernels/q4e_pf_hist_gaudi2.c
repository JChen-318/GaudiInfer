// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill 24-TPC per-expert routing histogram over idx i32 [J=10, T] for E = 512 experts (LUT-free).
// Accumulates per-TPC counts in on-core SLM (2 KiB, 0 HBM read-modify-write, 0 vector/scalar races!), then writes
// hist[0..511, tid] once via s_i32_st_g + cache_flush().
// Tensors (dim 0 fastest):
//   idx     i32 [J=10, T]
//   valid_t i32 [1]          (actual valid tokens <= T; tokens >= valid_t are ignored!)
//   hist    i32 [E=512, 24]
// Index space: [24]. Params: none.

__local__ int pf_h_slm[512];

void main(tensor idx, tensor valid_t, tensor hist)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int JJ = get_dim_size(idx, 0);
    const int T  = get_dim_size(idx, 1);
    const int E  = get_dim_size(hist, 0);
    int5 vc = {0, 0, 0, 0, 0};
    int vt = s_i32_ld_g((__global__ int*)gen_addr(vc, valid_t));
    if (vt > T) vt = T;
    const int per = (T + 23) / 24;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        for (int e = 0; e < E; ++e) pf_h_slm[e] = 0;

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
        for (int t = t0; t < t1; ++t) {
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
                if (e >= 0 && e < E) pf_h_slm[e] += 1;
            }
        }
        for (int e = 0; e < E; ++e) {
            int5 hc = {e, tid, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(hc, hist), pf_h_slm[e]);
        }
    }
    cache_flush();
}
