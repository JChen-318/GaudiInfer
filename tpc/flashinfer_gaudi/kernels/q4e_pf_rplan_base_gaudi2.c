// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill MME-tile-aligned flat-row base offset scan over cnt[0..511] (1 TPC, ~8 us, LUT-free).
// Runs after q4e_pf_rplan_vec (separate kernel launch -> zero vector/scalar race!).
// Tensors (dim 0 fastest):
//   cnt      i32 [E=512]
//   exp_base i32 [E+1=513]   (exp_base[E] = total flat rows R_tot)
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

void main(tensor cnt, tensor exp_base)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    const int E = get_dim_size(cnt, 0);
    int base = 0;
    for (int e = 0; e < E; ++e) {
        int5 ec = {e, 0, 0, 0, 0};
        const int acc = s_i32_ld_g((__global__ int*)gen_addr(ec, cnt));
        s_i32_st_g((__global__ int*)gen_addr(ec, exp_base), base);
        base += pf_alloc_rows(acc);
    }
    {
        int5 ec = {E, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(ec, exp_base), base);
    }
    cache_flush();
}
