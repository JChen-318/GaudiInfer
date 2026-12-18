// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct Prefill 24-TPC expert routing histogram (E=512, J=10).
// Each TPC core accumulates counts over its contiguous token slice into 2 KiB SLM and writes hist[0..511, tid].
// Tensors (dim 0 fastest):
//   idx  i32 [J=10, T]
//   hist i32 [E=512, 24]
// Index space: [24]. Params: none.

__local__ int m5_hist_slm[512];

void main(tensor idx, tensor hist)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int JJ = get_dim_size(idx, 0);
    const int T  = get_dim_size(idx, 1);
    const int E  = get_dim_size(hist, 0);
    const int per = (T + 23) / 24;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        for (int e = 0; e < E; ++e) m5_hist_slm[e] = 0;

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > T) t1 = T;
        for (int t = t0; t < t1; ++t) {
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
                if (e >= 0 && e < E) m5_hist_slm[e] += 1;
            }
        }
        for (int e = 0; e < E; ++e) {
            int5 hc = {e, tid, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(hc, hist), m5_hist_slm[e]);
        }
    }
    cache_flush();
}
