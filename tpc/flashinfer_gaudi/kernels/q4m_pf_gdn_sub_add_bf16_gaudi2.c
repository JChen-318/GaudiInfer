// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe Direct Prefill SRAM-Resident GDN Step Sub+Add (Software-Pipelined 4-Row Ahead -> Hides 100% HBM/SRAM Latency!):
//   if (flags & 1): delta[r]       = u_i[r] - ws[r]            (HBM u_i -> SRAM delta)
//   if (flags & 2): out_prev[orow] = o1_prev[r] + o2_prev[r]   (SRAM o1/o2 -> HBM out_c in exact [N64, 32, 64, 128] layout!)
//     - default (bits 2..3 == 0): C=64  (R=2048), orow = r
//     - bit 2 (flags & 4):        C=128 (R=4096), orow = ((r & 64) << 5) + ((r >> 7) << 6) + (r & 63)
//     - bit 3 (flags & 8):        C=256 (R=8192), orow = ((r & 192) << 5) + ((r >> 8) << 6) + (r & 63)
// Index space: [24]. Params: flags (i32).

static inline int pfg_orow(int r, int flags) {
    if (flags & 4) return ((r & 64) << 5)  + ((r >> 7) << 6) + (r & 63);
    if (flags & 8) return ((r & 192) << 5) + ((r >> 8) << 6) + (r & 63);
    return r;
}

void main(tensor u_i, tensor ws, tensor delta, tensor o1_prev, tensor o2_prev, tensor out_prev, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int R      = get_dim_size(delta, 1);  // 2048 (C=64), 4096 (C=128), or 8192 (C=256)
    const int n4     = R >> 2;                  // always multiple of 4 -> every 4-row group shares same (h, sub_chunk)!
    const int p4     = (n4 + 23) / 24;
    const int mode   = flags & 3;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int r0 = (tid * p4) << 2;
        int r1 = ((tid + 1) * p4) << 2;
        if (r1 > R) r1 = R;
        if (r0 >= r1) continue;

        if (mode == 3) {
            int r = r0;
            int5 c0 = {0, r,     0, 0, 0}, c1 = {0, r + 1, 0, 0, 0};
            int5 c2 = {0, r + 2, 0, 0, 0}, c3 = {0, r + 3, 0, 0, 0};
            bfloat128 u0 = v_bf16_ld_tnsr_b(c0, u_i, SW_L0CS),  w0 = v_bf16_ld_tnsr_b(c0, ws, SW_L0CS);
            bfloat128 u1 = v_bf16_ld_tnsr_b(c1, u_i, SW_L0CS),  w1 = v_bf16_ld_tnsr_b(c1, ws, SW_L0CS);
            bfloat128 u2 = v_bf16_ld_tnsr_b(c2, u_i, SW_L0CS),  w2 = v_bf16_ld_tnsr_b(c2, ws, SW_L0CS);
            bfloat128 u3 = v_bf16_ld_tnsr_b(c3, u_i, SW_L0CS),  w3 = v_bf16_ld_tnsr_b(c3, ws, SW_L0CS);
            bfloat128 a0 = v_bf16_ld_tnsr_b(c0, o1_prev, SW_L0CS), b0 = v_bf16_ld_tnsr_b(c0, o2_prev, SW_L0CS);
            bfloat128 a1 = v_bf16_ld_tnsr_b(c1, o1_prev, SW_L0CS), b1 = v_bf16_ld_tnsr_b(c1, o2_prev, SW_L0CS);
            bfloat128 a2 = v_bf16_ld_tnsr_b(c2, o1_prev, SW_L0CS), b2 = v_bf16_ld_tnsr_b(c2, o2_prev, SW_L0CS);
            bfloat128 a3 = v_bf16_ld_tnsr_b(c3, o1_prev, SW_L0CS), b3 = v_bf16_ld_tnsr_b(c3, o2_prev, SW_L0CS);
            #pragma loop_unroll(1)
            for (; r + 7 < r1; r += 4) {
                const bfloat128 d0 = u0 - w0, d1 = u1 - w1, d2 = u2 - w2, d3 = u3 - w3;
                const bfloat128 s0 = a0 + b0, s1 = a1 + b1, s2 = a2 + b2, s3 = a3 + b3;
                int5 n0 = {0, r + 4, 0, 0, 0}, n1 = {0, r + 5, 0, 0, 0};
                int5 n2 = {0, r + 6, 0, 0, 0}, n3 = {0, r + 7, 0, 0, 0};
                u0 = v_bf16_ld_tnsr_b(n0, u_i, SW_L0CS);  w0 = v_bf16_ld_tnsr_b(n0, ws, SW_L0CS);
                u1 = v_bf16_ld_tnsr_b(n1, u_i, SW_L0CS);  w1 = v_bf16_ld_tnsr_b(n1, ws, SW_L0CS);
                u2 = v_bf16_ld_tnsr_b(n2, u_i, SW_L0CS);  w2 = v_bf16_ld_tnsr_b(n2, ws, SW_L0CS);
                u3 = v_bf16_ld_tnsr_b(n3, u_i, SW_L0CS);  w3 = v_bf16_ld_tnsr_b(n3, ws, SW_L0CS);
                a0 = v_bf16_ld_tnsr_b(n0, o1_prev, SW_L0CS); b0 = v_bf16_ld_tnsr_b(n0, o2_prev, SW_L0CS);
                a1 = v_bf16_ld_tnsr_b(n1, o1_prev, SW_L0CS); b1 = v_bf16_ld_tnsr_b(n1, o2_prev, SW_L0CS);
                a2 = v_bf16_ld_tnsr_b(n2, o1_prev, SW_L0CS); b2 = v_bf16_ld_tnsr_b(n2, o2_prev, SW_L0CS);
                a3 = v_bf16_ld_tnsr_b(n3, o1_prev, SW_L0CS); b3 = v_bf16_ld_tnsr_b(n3, o2_prev, SW_L0CS);
                v_bf16_st_tnsr(c0, delta, d0); v_bf16_st_tnsr(c1, delta, d1);
                v_bf16_st_tnsr(c2, delta, d2); v_bf16_st_tnsr(c3, delta, d3);
                const int ow = pfg_orow(r, flags);
                int5 o0 = {0, ow,     0, 0, 0}, o1 = {0, ow + 1, 0, 0, 0};
                int5 o2 = {0, ow + 2, 0, 0, 0}, o3 = {0, ow + 3, 0, 0, 0};
                v_bf16_st_tnsr(o0, out_prev, s0); v_bf16_st_tnsr(o1, out_prev, s1);
                v_bf16_st_tnsr(o2, out_prev, s2); v_bf16_st_tnsr(o3, out_prev, s3);
                c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            }
            v_bf16_st_tnsr(c0, delta, u0 - w0); v_bf16_st_tnsr(c1, delta, u1 - w1);
            v_bf16_st_tnsr(c2, delta, u2 - w2); v_bf16_st_tnsr(c3, delta, u3 - w3);
            const int ow = pfg_orow(r, flags);
            int5 o0 = {0, ow,     0, 0, 0}, o1 = {0, ow + 1, 0, 0, 0};
            int5 o2 = {0, ow + 2, 0, 0, 0}, o3 = {0, ow + 3, 0, 0, 0};
            v_bf16_st_tnsr(o0, out_prev, a0 + b0); v_bf16_st_tnsr(o1, out_prev, a1 + b1);
            v_bf16_st_tnsr(o2, out_prev, a2 + b2); v_bf16_st_tnsr(o3, out_prev, a3 + b3);
        } else if (mode == 1) {
            int r = r0;
            int5 c0 = {0, r,     0, 0, 0}, c1 = {0, r + 1, 0, 0, 0};
            int5 c2 = {0, r + 2, 0, 0, 0}, c3 = {0, r + 3, 0, 0, 0};
            bfloat128 u0 = v_bf16_ld_tnsr_b(c0, u_i, SW_L0CS), w0 = v_bf16_ld_tnsr_b(c0, ws, SW_L0CS);
            bfloat128 u1 = v_bf16_ld_tnsr_b(c1, u_i, SW_L0CS), w1 = v_bf16_ld_tnsr_b(c1, ws, SW_L0CS);
            bfloat128 u2 = v_bf16_ld_tnsr_b(c2, u_i, SW_L0CS), w2 = v_bf16_ld_tnsr_b(c2, ws, SW_L0CS);
            bfloat128 u3 = v_bf16_ld_tnsr_b(c3, u_i, SW_L0CS), w3 = v_bf16_ld_tnsr_b(c3, ws, SW_L0CS);
            #pragma loop_unroll(1)
            for (; r + 7 < r1; r += 4) {
                const bfloat128 d0 = u0 - w0, d1 = u1 - w1, d2 = u2 - w2, d3 = u3 - w3;
                int5 n0 = {0, r + 4, 0, 0, 0}, n1 = {0, r + 5, 0, 0, 0};
                int5 n2 = {0, r + 6, 0, 0, 0}, n3 = {0, r + 7, 0, 0, 0};
                u0 = v_bf16_ld_tnsr_b(n0, u_i, SW_L0CS); w0 = v_bf16_ld_tnsr_b(n0, ws, SW_L0CS);
                u1 = v_bf16_ld_tnsr_b(n1, u_i, SW_L0CS); w1 = v_bf16_ld_tnsr_b(n1, ws, SW_L0CS);
                u2 = v_bf16_ld_tnsr_b(n2, u_i, SW_L0CS); w2 = v_bf16_ld_tnsr_b(n2, ws, SW_L0CS);
                u3 = v_bf16_ld_tnsr_b(n3, u_i, SW_L0CS); w3 = v_bf16_ld_tnsr_b(n3, ws, SW_L0CS);
                v_bf16_st_tnsr(c0, delta, d0); v_bf16_st_tnsr(c1, delta, d1);
                v_bf16_st_tnsr(c2, delta, d2); v_bf16_st_tnsr(c3, delta, d3);
                c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            }
            v_bf16_st_tnsr(c0, delta, u0 - w0); v_bf16_st_tnsr(c1, delta, u1 - w1);
            v_bf16_st_tnsr(c2, delta, u2 - w2); v_bf16_st_tnsr(c3, delta, u3 - w3);
        } else if (mode == 2) {
            #pragma loop_unroll(1)
            for (int r = r0; r < r1; r += 4) {
                int5 c0 = {0, r,     0, 0, 0}, c1 = {0, r + 1, 0, 0, 0};
                int5 c2 = {0, r + 2, 0, 0, 0}, c3 = {0, r + 3, 0, 0, 0};
                const bfloat128 a0 = v_bf16_ld_tnsr_b(c0, o1_prev, SW_L0CS), b0 = v_bf16_ld_tnsr_b(c0, o2_prev, SW_L0CS);
                const bfloat128 a1 = v_bf16_ld_tnsr_b(c1, o1_prev, SW_L0CS), b1 = v_bf16_ld_tnsr_b(c1, o2_prev, SW_L0CS);
                const bfloat128 a2 = v_bf16_ld_tnsr_b(c2, o1_prev, SW_L0CS), b2 = v_bf16_ld_tnsr_b(c2, o2_prev, SW_L0CS);
                const bfloat128 a3 = v_bf16_ld_tnsr_b(c3, o1_prev, SW_L0CS), b3 = v_bf16_ld_tnsr_b(c3, o2_prev, SW_L0CS);
                const int ow = pfg_orow(r, flags);
                int5 o0 = {0, ow,     0, 0, 0}, o1 = {0, ow + 1, 0, 0, 0};
                int5 o2 = {0, ow + 2, 0, 0, 0}, o3 = {0, ow + 3, 0, 0, 0};
                v_bf16_st_tnsr(o0, out_prev, a0 + b0);
                v_bf16_st_tnsr(o1, out_prev, a1 + b1);
                v_bf16_st_tnsr(o2, out_prev, a2 + b2);
                v_bf16_st_tnsr(o3, out_prev, a3 + b3);
            }
        }
    }
}
