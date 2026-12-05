// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill routing prefix-sum & MME flat-row allocation for E = 512 experts (1 TPC, ~15 us, LUT-free).
// Loops tid=0..23 OUTER and e=0..511 INNER so every hist[e, tid] load & off[e, tid] store is 100% sequential (4B stride)!
// Stores relative per-TPC offset off[e, tid] = sum_{k < tid} hist[e, k] (added to exp_base[e] in SLM by q4e_pf_gather!),
// total count cnt[e], and MME-tile-aligned exp_base[0..E] (with exp_base[E] = total flat rows R_tot).
// Tensors (dim 0 fastest):
//   hist     i32 [E=512, 24]
//   cnt      i32 [E=512]
//   exp_base i32 [E+1=513]
//   off      i32 [E=512, 24]
// Index space: [1]. Params: none.

static inline int pf_alloc_rows(int c) {
    const int q = c >> 8;
    const int r = c & 255;
    int rr = 256;
    if (r == 0) rr = 0;
    else if (r <= 16)  rr = 16;
    else if (r <= 32)  rr = 32;
    else if (r <= 64)  rr = 64;
    else if (r <= 96)  rr = 96;
    else if (r <= 128) rr = 128;
    else if (r <= 144) rr = 144;
    else if (r <= 160) rr = 160;
    else if (r <= 192) rr = 192;
    else if (r <= 224) rr = 224;
    return (q << 8) + rr;
}

__local__ int pf_cnt_slm[512];

void main(tensor hist, tensor cnt, tensor exp_base, tensor off)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int E = get_dim_size(cnt, 0);
    for (int e = 0; e < E; ++e) pf_cnt_slm[e] = 0;

    // 100% sequential 4B-stride scan over hist[:, tid] & off[:, tid] (768 cache lines total vs 24,576 misses!)
    for (int tid = 0; tid < 24; ++tid) {
        for (int e = 0; e < E; ++e) {
            int5 hc = {e, tid, 0, 0, 0};
            const int h = s_i32_ld_g((__global__ int*)gen_addr(hc, hist));
            const int prev = pf_cnt_slm[e];
            s_i32_st_g((__global__ int*)gen_addr(hc, off), prev);
            pf_cnt_slm[e] = prev + h;
        }
    }

    int base = 0;
    for (int e = 0; e < E; ++e) {
        const int acc = pf_cnt_slm[e];
        int5 ec = {e, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(ec, cnt), acc);
        s_i32_st_g((__global__ int*)gen_addr(ec, exp_base), base);
        base += pf_alloc_rows(acc);
    }
    {
        int5 ec = {E, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(ec, exp_base), base);
    }
    cache_flush();
}
