// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp Direct Prefill 24-TPC expert-contiguous gather: scatters x bf16 [H=2560, T] into flat rows xq bf16 [H, R_flat]
// and records slot_row i32 [J=10, T]. Pre-loads per-TPC write cursors cur_slm[e] = exp_base[e] + off[e, tid] ONCE into SLM
// (2 KiB -> ZERO HBM RMWs on off, ZERO random row_exp scalar scatter!).
// Tensors (dim 0 fastest):
//   x        bf16 [H=2560, T]
//   idx      i32  [J=10, T]
//   off      i32  [E=512, 24]   (relative per-TPC starting offsets written by q4e_pf_rplan)
//   exp_base i32  [E+1=513]     (expert flat-row base offsets written by q4e_pf_rplan)
//   valid_t  i32  [1]
//   xq       bf16 [H=2560, R_flat]
//   slot_row i32  [J=10, T]
// Index space: [24]. Params: none.

__local__ int pf_cur_slm[512];

void main(tensor x, tensor idx, tensor off, tensor exp_base, tensor valid_t,
          tensor xq, tensor slot_row)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H  = get_dim_size(x, 0);
    const int NV = H >> 7;  // 20
    const int JJ = get_dim_size(idx, 0);
    const int T  = get_dim_size(idx, 1);
    const int E  = get_dim_size(off, 0);
    int5 vc = {0, 0, 0, 0, 0};
    int vt = s_i32_ld_g((__global__ int*)gen_addr(vc, valid_t));
    if (vt > T) vt = T;
    const int per = (T + 23) / 24;

    bfloat128 xbuf[20];

    for (int tid = start[0]; tid < end[0]; ++tid) {
        for (int e = 0; e < E; ++e) {
            int5 ec = {e, 0, 0, 0, 0};
            int5 oc = {e, tid, 0, 0, 0};
            pf_cur_slm[e] = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_base)) +
                            s_i32_ld_g((__global__ int*)gen_addr(oc, off));
        }

        const int t0 = tid * per;
        int t1 = t0 + per;
        if (t1 > vt) t1 = vt;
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
                const int r = pf_cur_slm[e]++;
                s_i32_st_g((__global__ int*)gen_addr(ic, slot_row), r);
                for (int v = 0; v < NV; v += 2) {
                    int5 dc0 = {v << 7,       r, 0, 0, 0};
                    int5 dc1 = {(v + 1) << 7, r, 0, 0, 0};
                    v_bf16_st_tnsr(dc0, xq, xbuf[v]);
                    v_bf16_st_tnsr(dc1, xq, xbuf[v + 1]);
                }
            }
        }
    }
    cache_flush();
}
