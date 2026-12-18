// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL 6-Stage Pigeonhole-Bracketed Pure-VPU 100% Bit-Exact 32-bit Float Top-2048 Selector (0..1M!).
//   - Mode 0 (24 TPCs): 2x-unrolled branchless 4-iter 16-way VPU search for local K_share=ceil(2048/P_act) -> hist[3072, w].
//   - Mode 1 ( T TPCs): Exact global pigeonhole bracket [L, U] guaranteed to contain global 16-bit threshold T* (L <= T* <= U).
//   - Mode 2 (24 TPCs): 1-pass 2x-unrolled 16-way VPU count on [L, U] -> narrows span by 16x (exact T* immediately if U-L <= 15!).
//   - Mode 3 ( T TPCs): Global 16-way reduce -> exact tight bracket [L2, U2] (L2 <= T* <= U2).
//   - Mode 4 (24 TPCs): 1-pass VPU filter k16 >= L2 -> emits ONLY ~341 (T=4) or ~85 (T=1) global candidates/worker (with 100% exact
//                       local-2048 fallback if any skewed worker has >2048 elements >= L2!) using 4x-pipelined SLM-buffered pack.
//   - Mode 5 ( T TPCs): Pure-VPU exact 32-bit float Top-2048 over the tiny candidate union (~2050-3000 elems = ~22 VLM vecs!)
//                       -> strictly ascending 100% bit-exact float32 top_idx[2048, T] (T=4 bit-identical to 4xT1!).

#define M5_TK_K        2048
#define M5_TK_VLM_VECS 192   // 48 KiB VLM -> caches up to 24,576 keys

__local__ short128 tk_vlm_k16[M5_TK_VLM_VECS];  // 48 KiB VLM
__local__ int64    tk_out_idx[32];              // 8 KiB VLM
__local__ int64    tk_out_val[32];              // 8 KiB VLM
__local__ uint64   tk_bgt_v[2];                 // 512 B VLM
__local__ uint64   tk_beq_v[2];                 // 512 B VLM

__local__ unsigned tk_bm_gt[128];               // 512 B SLM
__local__ unsigned tk_bm_eq[128];               // 512 B SLM
__local__ int      tk_hits[M5_TK_K];            // 8 KiB SLM
__local__ unsigned tk_s1_meta[384];             // 1.5 KiB SLM: (p << 24) | (k0 << 8) | vn
__local__ int      tk_pbuf[64];                 // 256 B SLM
__local__ int      tk_pcol[64];                 // 256 B SLM

static inline int tk_ctz32(unsigned x)
{
    int n = 0;
    if ((x & 0x0000FFFFu) == 0u) { n += 16; x >>= 16; }
    if ((x & 0x000000FFu) == 0u) { n += 8;  x >>= 8;  }
    if ((x & 0x0000000Fu) == 0u) { n += 4;  x >>= 4;  }
    if ((x & 0x00000003u) == 0u) { n += 2;  x >>= 2;  }
    if ((x & 0x00000001u) == 0u) { n += 1; }
    return n;
}

static inline int64 tk_sum64(int64 x)
{
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(x, (uchar256)0x80, 0, x) + v_i32_shuffle_b(x, (uchar256)0x81, 0, x);
    const int64 b = v_i32_shuffle_b(x, (uchar256)0x82, 0, x) + v_i32_shuffle_b(x, (uchar256)0x83, 0, x);
    const int64 c = v_i32_shuffle_b(x, (uchar256)0x84, 0, x) + v_i32_shuffle_b(x, (uchar256)0x85, 0, x);
    const int64 d = v_i32_shuffle_b(x, (uchar256)0x86, 0, x) + v_i32_shuffle_b(x, (uchar256)0x87, 0, x);
    return (a + b) + (c + d);
}

static inline int64 tk_sum128_u16(short128 c)
{
    const uint64 u = as_uint64(c);
    return tk_sum64((int64)(u & (uint64)0xFFFFu) + (int64)(u >> 16));
}

static inline int64 tk_min128_i16(short128 v)
{
    const int64 s = as_int64(v);
    int64 x = v_i32_min_b((s << 16) >> 16, s >> 16);
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, 0));
    const int64 a = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x80, 0, x), v_i32_shuffle_b(x, (uchar256)0x81, 0, x));
    const int64 b = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x82, 0, x), v_i32_shuffle_b(x, (uchar256)0x83, 0, x));
    const int64 c = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x84, 0, x), v_i32_shuffle_b(x, (uchar256)0x85, 0, x));
    const int64 d = v_i32_min_b(v_i32_shuffle_b(x, (uchar256)0x86, 0, x), v_i32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));
}

static inline int64 tk_max128_i16(short128 v)
{
    const int64 s = as_int64(v);
    int64 x = v_i32_max_b((s << 16) >> 16, s >> 16);
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xffffffff, 63, 0));
    const int64 a = v_i32_max_b(v_i32_shuffle_b(x, (uchar256)0x80, 0, x), v_i32_shuffle_b(x, (uchar256)0x81, 0, x));
    const int64 b = v_i32_max_b(v_i32_shuffle_b(x, (uchar256)0x82, 0, x), v_i32_shuffle_b(x, (uchar256)0x83, 0, x));
    const int64 c = v_i32_max_b(v_i32_shuffle_b(x, (uchar256)0x84, 0, x), v_i32_shuffle_b(x, (uchar256)0x85, 0, x));
    const int64 d = v_i32_max_b(v_i32_shuffle_b(x, (uchar256)0x86, 0, x), v_i32_shuffle_b(x, (uchar256)0x87, 0, x));
    return v_i32_max_b(v_i32_max_b(a, b), v_i32_max_b(c, d));
}

static inline uint64 tk_or16_per_dg(uint64 m)
{
    m = m | v_u32_mov_group_b(m, 0xffffffff, 63, 0);
    const uint64 a = v_u32_shuffle_b(m, (uchar256)0x80, 0, m) | v_u32_shuffle_b(m, (uchar256)0x81, 0, m);
    const uint64 b = v_u32_shuffle_b(m, (uchar256)0x82, 0, m) | v_u32_shuffle_b(m, (uchar256)0x83, 0, m);
    const uint64 c = v_u32_shuffle_b(m, (uchar256)0x84, 0, m) | v_u32_shuffle_b(m, (uchar256)0x85, 0, m);
    const uint64 d = v_u32_shuffle_b(m, (uchar256)0x86, 0, m) | v_u32_shuffle_b(m, (uchar256)0x87, 0, m);
    return (a | b) | (c | d);
}

static inline uint64 tk_or64(uint64 x)
{
    x = x | v_u32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x | v_u32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    return tk_or16_per_dg(x);
}

static inline short128 tk_bcast_i32_to_i16(int64 v)
{
    const uint64 u = as_uint64(v) & (uint64)0xFFFFu;
    return as_short128(u | (u << 16));
}

static inline int64 tk_f32_to_k32(int64 raw)
{
    raw = v_i32_sel_eq_i32_b(raw, (int)0x80000000u, (int64)0, raw);
    const int64 k = v_i32_sel_less_i32_b(raw, 0, raw ^ (int64)0x7FFFFFFF, raw);
    return v_i32_max_b(k, (int64)(-2147418112));
}

static inline short128_pair_t tk_load256_k16_full(tensor src, int off0, int col)
{
    int5 c0 = {off0,       col, 0, 0, 0};
    int5 c1 = {off0 + 64,  col, 0, 0, 0};
    int5 c2 = {off0 + 128, col, 0, 0, 0};
    int5 c3 = {off0 + 192, col, 0, 0, 0};
    int64 r0 = v_i32_ld_tnsr_b(c0, src, SW_L0CS);
    int64 r1 = v_i32_ld_tnsr_b(c1, src, SW_L0CS);
    int64 r2 = v_i32_ld_tnsr_b(c2, src, SW_L0CS);
    int64 r3 = v_i32_ld_tnsr_b(c3, src, SW_L0CS);
    r0 = v_i32_sel_eq_i32_b(r0, (int)0x80000000u, (int64)0, r0);
    r1 = v_i32_sel_eq_i32_b(r1, (int)0x80000000u, (int64)0, r1);
    r2 = v_i32_sel_eq_i32_b(r2, (int)0x80000000u, (int64)0, r2);
    r3 = v_i32_sel_eq_i32_b(r3, (int)0x80000000u, (int64)0, r3);
    const int64 x0 = r0 ^ (int64)0x7FFFFFFF, x1 = r1 ^ (int64)0x7FFFFFFF;
    const int64 x2 = r2 ^ (int64)0x7FFFFFFF, x3 = r3 ^ (int64)0x7FFFFFFF;
    int64 k0 = v_i32_sel_less_i32_b(r0, 0, x0, r0), k1 = v_i32_sel_less_i32_b(r1, 0, x1, r1);
    int64 k2 = v_i32_sel_less_i32_b(r2, 0, x2, r2), k3 = v_i32_sel_less_i32_b(r3, 0, x3, r3);
    k0 = v_i32_max_b(k0, (int64)(-2147418112)); k1 = v_i32_max_b(k1, (int64)(-2147418112));
    k2 = v_i32_max_b(k2, (int64)(-2147418112)); k3 = v_i32_max_b(k3, (int64)(-2147418112));
    short128_pair_t out;
    out.v1 = as_short128((as_uint64(k0) >> 16) | (as_uint64(k1) & (uint64)0xFFFF0000u));
    out.v2 = as_short128((as_uint64(k2) >> 16) | (as_uint64(k3) & (uint64)0xFFFF0000u));
    return out;
}

static inline short128_pair_t tk_load128_k16_lo16(tensor src, int off0, int col, int valid_n, ushort128 elem_off128)
{
    int5 c0 = {off0, col, 0, 0, 0};
    int5 c1 = {off0 + 64, col, 0, 0, 0};
    const int64 k0 = tk_f32_to_k32(v_i32_ld_tnsr_b(c0, src, SW_L0CS));
    const int64 k1 = (valid_n > 64) ? tk_f32_to_k32(v_i32_ld_tnsr_b(c1, src, SW_L0CS)) : (int64)(-2147418112);
    const uint64 u0 = as_uint64(k0), u1 = as_uint64(k1);
    short128 k16 = as_short128((u0 >> 16) | (u1 & (uint64)0xFFFF0000u));
    if (valid_n < 128) {
        k16 = v_i16_sel_less_u16_b(elem_off128, (unsigned short)valid_n, k16, (short128)(-32768));
    }
    short128_pair_t r;
    r.v1 = k16;
    r.v2 = as_short128(((u0 & (uint64)0xFFFFu) | (u1 << 16)) ^ (uint64)0x80008000u);
    return r;
}

static inline short128 tk_load128_k16_only(tensor src, int off0, int col, int valid_n, ushort128 elem_off128)
{
    return tk_load128_k16_lo16(src, off0, col, valid_n, elem_off128).v1;
}

static inline int64_pair_t tk_update16(int64 lo, int64 hi, int target_k,
                                       int64 m1,  int64 m2,  int64 m3,  int64 m4,  int64 m5,
                                       int64 m6,  int64 m7,  int64 m8,  int64 m9,  int64 m10,
                                       int64 m11, int64 m12, int64 m13, int64 m14, int64 m15,
                                       int64 n1,  int64 n2,  int64 n3,  int64 n4,  int64 n5,
                                       int64 n6,  int64 n7,  int64 n8,  int64 n9,  int64 n10,
                                       int64 n11, int64 n12, int64 n13, int64 n14, int64 n15)
{
    const int64 tk = (int64)target_k;
    const int64 nlo =
        v_i32_sel_geq_i32_b(n15, tk, m15, v_i32_sel_geq_i32_b(n14, tk, m14,
        v_i32_sel_geq_i32_b(n13, tk, m13, v_i32_sel_geq_i32_b(n12, tk, m12,
        v_i32_sel_geq_i32_b(n11, tk, m11, v_i32_sel_geq_i32_b(n10, tk, m10,
        v_i32_sel_geq_i32_b(n9,  tk, m9,  v_i32_sel_geq_i32_b(n8,  tk, m8,
        v_i32_sel_geq_i32_b(n7,  tk, m7,  v_i32_sel_geq_i32_b(n6,  tk, m6,
        v_i32_sel_geq_i32_b(n5,  tk, m5,  v_i32_sel_geq_i32_b(n4,  tk, m4,
        v_i32_sel_geq_i32_b(n3,  tk, m3,  v_i32_sel_geq_i32_b(n2,  tk, m2,
        v_i32_sel_geq_i32_b(n1,  tk, m1, lo)))))))))))))));
    const int64 nhi =
        v_i32_sel_geq_i32_b(n15, tk, hi,      v_i32_sel_geq_i32_b(n14, tk, m15 - 1,
        v_i32_sel_geq_i32_b(n13, tk, m14 - 1, v_i32_sel_geq_i32_b(n12, tk, m13 - 1,
        v_i32_sel_geq_i32_b(n11, tk, m12 - 1, v_i32_sel_geq_i32_b(n10, tk, m11 - 1,
        v_i32_sel_geq_i32_b(n9,  tk, m10 - 1, v_i32_sel_geq_i32_b(n8,  tk, m9  - 1,
        v_i32_sel_geq_i32_b(n7,  tk, m8  - 1, v_i32_sel_geq_i32_b(n6,  tk, m7  - 1,
        v_i32_sel_geq_i32_b(n5,  tk, m6  - 1, v_i32_sel_geq_i32_b(n4,  tk, m5  - 1,
        v_i32_sel_geq_i32_b(n3,  tk, m4  - 1, v_i32_sel_geq_i32_b(n2,  tk, m3  - 1,
        v_i32_sel_geq_i32_b(n1,  tk, m2  - 1, m1 - 1)))))))))))))));
    int64_pair_t r;
    r.v1 = v_i32_sel_eq_i32_b(lo, hi, lo, nlo);
    r.v2 = v_i32_sel_eq_i32_b(lo, hi, hi, nhi);
    return r;
}

static inline int64_pair_t tk_update8(int64 lo, int64 hi, int target_k,
                                      int64 m1, int64 m2, int64 m3, int64 m4, int64 m5, int64 m6, int64 m7,
                                      int64 n1, int64 n2, int64 n3, int64 n4, int64 n5, int64 n6, int64 n7)
{
    const int64 tk = (int64)target_k;
    const int64 nlo =
        v_i32_sel_geq_i32_b(n7, tk, m7, v_i32_sel_geq_i32_b(n6, tk, m6,
        v_i32_sel_geq_i32_b(n5, tk, m5, v_i32_sel_geq_i32_b(n4, tk, m4,
        v_i32_sel_geq_i32_b(n3, tk, m3, v_i32_sel_geq_i32_b(n2, tk, m2,
        v_i32_sel_geq_i32_b(n1, tk, m1, lo)))))));
    const int64 nhi =
        v_i32_sel_geq_i32_b(n7, tk, hi,     v_i32_sel_geq_i32_b(n6, tk, m7 - 1,
        v_i32_sel_geq_i32_b(n5, tk, m6 - 1, v_i32_sel_geq_i32_b(n4, tk, m5 - 1,
        v_i32_sel_geq_i32_b(n3, tk, m4 - 1, v_i32_sel_geq_i32_b(n2, tk, m3 - 1,
        v_i32_sel_geq_i32_b(n1, tk, m2 - 1, m1 - 1)))))));
    int64_pair_t r;
    r.v1 = v_i32_sel_eq_i32_b(lo, hi, lo, nlo);
    r.v2 = v_i32_sel_eq_i32_b(lo, hi, hi, nhi);
    return r;
}

static inline void tk_bridge_vecs(tensor hist, int scratch_col, uint64 ulanes,
                                  uint64 v0, uint64 v1, uint64 v2, uint64 v3, uint64 v4, int n_vecs)
{
    unsigned mags[5];
    for (int sv = 0; sv < n_vecs; ++sv) {
        int5 sc = {2048 + (sv << 6) + 63, scratch_col, 0, 0, 0};
        mags[sv] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc, hist), SW_L0CD)) ^
                   (0xA5A55A5Au + (unsigned)(sv * 0x11111111u));
    }
    if (n_vecs > 0) { int5 z = {2048 + 0,   scratch_col, 0, 0, 0}; v_u32_st_tnsr(z, hist, v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags[0], v0)); }
    if (n_vecs > 1) { int5 z = {2048 + 64,  scratch_col, 0, 0, 0}; v_u32_st_tnsr(z, hist, v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags[1], v1)); }
    if (n_vecs > 2) { int5 z = {2048 + 128, scratch_col, 0, 0, 0}; v_u32_st_tnsr(z, hist, v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags[2], v2)); }
    if (n_vecs > 3) { int5 z = {2048 + 192, scratch_col, 0, 0, 0}; v_u32_st_tnsr(z, hist, v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags[3], v3)); }
    if (n_vecs > 4) { int5 z = {2048 + 256, scratch_col, 0, 0, 0}; v_u32_st_tnsr(z, hist, v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags[4], v4)); }
    #pragma loop_unroll(1)
    for (int spin = 0; spin < 4096; ++spin) {
        cache_invalidate(SW_D | SW_RST_D_PREF);
        int ok = 1;
        for (int sv = 0; sv < n_vecs; ++sv) {
            int5 sc = {2048 + (sv << 6) + 63, scratch_col, 0, 0, 0};
            if ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sc, hist), SW_L0CD) != mags[sv]) { ok = 0; break; }
        }
        if (ok) break;
    }
}

static inline void tk_flush_pbuf(tensor isc, tensor cand, int is_stage1, int t, int n_buf, int out_blk, int64 ilanes)
{
    int64 i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    int64 v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    int j = 0;
    if (is_stage1) {
        #pragma loop_unroll(1)
        for (; j + 4 <= n_buf; j += 4) {
            int5 c0 = {tk_pbuf[j],     tk_pcol[j],     0, 0, 0};
            int5 c1 = {tk_pbuf[j + 1], tk_pcol[j + 1], 0, 0, 0};
            int5 c2 = {tk_pbuf[j + 2], tk_pcol[j + 2], 0, 0, 0};
            int5 c3 = {tk_pbuf[j + 3], tk_pcol[j + 3], 0, 0, 0};
            const int g0 = s_i32_ld_g((__global__ int*)gen_addr(c0, cand));
            const int g1 = s_i32_ld_g((__global__ int*)gen_addr(c1, cand));
            const int g2 = s_i32_ld_g((__global__ int*)gen_addr(c2, cand));
            const int g3 = s_i32_ld_g((__global__ int*)gen_addr(c3, cand));
            i0 = v_i32_sel_eq_i32_b(ilanes, j,     g0, i0);
            i1 = v_i32_sel_eq_i32_b(ilanes, j + 1, g1, i1);
            i2 = v_i32_sel_eq_i32_b(ilanes, j + 2, g2, i2);
            i3 = v_i32_sel_eq_i32_b(ilanes, j + 3, g3, i3);
        }
        for (; j < n_buf; ++j) {
            int5 c = {tk_pbuf[j], tk_pcol[j], 0, 0, 0};
            i0 = v_i32_sel_eq_i32_b(ilanes, j, s_i32_ld_g((__global__ int*)gen_addr(c, cand)), i0);
        }
        tk_out_idx[out_blk] = (i0 | i1) | (i2 | i3);
    } else {
        #pragma loop_unroll(1)
        for (; j + 4 <= n_buf; j += 4) {
            const int p0 = tk_pbuf[j], p1 = tk_pbuf[j + 1], p2 = tk_pbuf[j + 2], p3 = tk_pbuf[j + 3];
            int5 c0 = {p0, t, 0, 0, 0}, c1 = {p1, t, 0, 0, 0};
            int5 c2 = {p2, t, 0, 0, 0}, c3 = {p3, t, 0, 0, 0};
            const int f0 = s_i32_ld_g((__global__ int*)gen_addr(c0, isc));
            const int f1 = s_i32_ld_g((__global__ int*)gen_addr(c1, isc));
            const int f2 = s_i32_ld_g((__global__ int*)gen_addr(c2, isc));
            const int f3 = s_i32_ld_g((__global__ int*)gen_addr(c3, isc));
            i0 = v_i32_sel_eq_i32_b(ilanes, j,     p0, i0);
            i1 = v_i32_sel_eq_i32_b(ilanes, j + 1, p1, i1);
            i2 = v_i32_sel_eq_i32_b(ilanes, j + 2, p2, i2);
            i3 = v_i32_sel_eq_i32_b(ilanes, j + 3, p3, i3);
            v0 = v_i32_sel_eq_i32_b(ilanes, j,     f0, v0);
            v1 = v_i32_sel_eq_i32_b(ilanes, j + 1, f1, v1);
            v2 = v_i32_sel_eq_i32_b(ilanes, j + 2, f2, v2);
            v3 = v_i32_sel_eq_i32_b(ilanes, j + 3, f3, v3);
        }
        for (; j < n_buf; ++j) {
            const int p = tk_pbuf[j];
            int5 c = {p, t, 0, 0, 0};
            i0 = v_i32_sel_eq_i32_b(ilanes, j, p, i0);
            v0 = v_i32_sel_eq_i32_b(ilanes, j, s_i32_ld_g((__global__ int*)gen_addr(c, isc)), v0);
        }
        tk_out_idx[out_blk] = (i0 | i1) | (i2 | i3);
        tk_out_val[out_blk] = (v0 | v1) | (v2 | v3);
    }
}

#define TK_ACC15(XV) do { \
    c1  = c1  + v_i16_sel_less_i16_b((XV), f1,  (short128)0, (short128)1); \
    c2  = c2  + v_i16_sel_less_i16_b((XV), f2,  (short128)0, (short128)1); \
    c3  = c3  + v_i16_sel_less_i16_b((XV), f3,  (short128)0, (short128)1); \
    c4  = c4  + v_i16_sel_less_i16_b((XV), f4,  (short128)0, (short128)1); \
    c5  = c5  + v_i16_sel_less_i16_b((XV), f5,  (short128)0, (short128)1); \
    c6  = c6  + v_i16_sel_less_i16_b((XV), f6,  (short128)0, (short128)1); \
    c7  = c7  + v_i16_sel_less_i16_b((XV), f7,  (short128)0, (short128)1); \
    c8  = c8  + v_i16_sel_less_i16_b((XV), f8,  (short128)0, (short128)1); \
    c9  = c9  + v_i16_sel_less_i16_b((XV), f9,  (short128)0, (short128)1); \
    c10 = c10 + v_i16_sel_less_i16_b((XV), f10, (short128)0, (short128)1); \
    c11 = c11 + v_i16_sel_less_i16_b((XV), f11, (short128)0, (short128)1); \
    c12 = c12 + v_i16_sel_less_i16_b((XV), f12, (short128)0, (short128)1); \
    c13 = c13 + v_i16_sel_less_i16_b((XV), f13, (short128)0, (short128)1); \
    c14 = c14 + v_i16_sel_less_i16_b((XV), f14, (short128)0, (short128)1); \
    c15 = c15 + v_i16_sel_less_i16_b((XV), f15, (short128)0, (short128)1); \
} while (0)

#define TK_SCAN_SLICE_15(SRC_T, COL, I0, I1, NV_ACT, READ_VLM, WRITE_VLM) do { \
    if (READ_VLM) { \
        _Pragma("loop_unroll(1)") \
        for (int _v = 0; _v < (NV_ACT); ++_v) { \
            const short128 _x = tk_vlm_k16[_v]; \
            TK_ACC15(_x); \
        } \
    } else { \
        const int _nv_pair = (((I1) - (I0)) >> 7) & ~1; \
        _Pragma("loop_unroll(1)") \
        for (int _v = 0; _v < _nv_pair; _v += 2) { \
            const short128_pair_t _p = tk_load256_k16_full((SRC_T), (I0) + (_v << 7), (COL)); \
            if (WRITE_VLM) { tk_vlm_k16[_v] = _p.v1; tk_vlm_k16[_v + 1] = _p.v2; } \
            TK_ACC15(_p.v1); \
            TK_ACC15(_p.v2); \
        } \
        for (int _v = _nv_pair; _v < (NV_ACT); ++_v) { \
            const int _off0 = (I0) + (_v << 7); \
            int _vn = (I1) - _off0; \
            if (_vn > 128) _vn = 128; \
            const short128 _x = tk_load128_k16_only((SRC_T), _off0, (COL), _vn, elem_off128); \
            if (WRITE_VLM) tk_vlm_k16[_v] = _x; \
            TK_ACC15(_x); \
        } \
    } \
} while (0)

void main(tensor isc, tensor pos0, tensor hist, tensor meta, tensor cand, tensor top_idx, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int S_tot  = get_dim_size(isc, 0);
    const int T      = get_dim_size(isc, 1);
    const int P      = (T == 1) ? 24 : 6;

    const uint64 ulanes     = read_lane_id_4b_b();
    const int64  ilanes     = (int64)ulanes;
    const uint64 ulanes_m16 = ulanes & (uint64)15u;
    const uint64 b_lo       = (uint64)1u << ulanes_m16;
    const uint64 b_hi       = b_lo << 16;
    const ushort128 elem_off128 = as_ushort128(ulanes | ((ulanes + (uint64)64u) << 16));

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0), SW_L0CD);

    // ---- Mode 0 & Mode 2 (24 TPCs): Shared 16-way VPU slice scanner (single compiled copy!) ----
    if (mode == 0 || mode == 2) {
        #pragma loop_unroll(1)
        for (int w = start[0]; w < end[0]; ++w) {
            const int t = w / P;
            const int p = w - t * P;
            int lim = p0 + t + 1;
            if (lim > S_tot) lim = S_tot;
            if (lim <= M5_TK_K) continue;

            const int per   = (((lim + P - 1) / P) + 127) & ~127;
            const int P_act = (lim + per - 1) / per;
            if (p >= P_act) continue;
            const int i0 = p * per;
            int i1 = i0 + per;
            if (i1 > lim) i1 = lim;
            const int n_el = i1 - i0;
            const int K_s  = (M5_TK_K + P_act - 1) / P_act;

            int lo_i = -32767, hi_i = 32767;
            int n_iters = 4;
            if (mode == 0) {
                if (n_el < K_s) {
                    int5 oc = {3072, w, 0, 0, 0};
                    v_i32_st_tnsr(oc, hist, (int64)(-32767));
                    continue;
                }
            } else {
                int5 m0c = {0, t, 0, 0, 0}, m1c = {1, t, 0, 0, 0};
                lo_i = s_i32_ld_g((__global__ int*)gen_addr(m0c, meta), SW_L0CD);
                hi_i = s_i32_ld_g((__global__ int*)gen_addr(m1c, meta), SW_L0CD);
                if (lo_i >= hi_i) continue;
                n_iters = 1;
            }

            const int nv_act  = (n_el + 127) >> 7;
            const int use_vlm = (mode == 0 && nv_act <= M5_TK_VLM_VECS);
            int64 lo = (int64)lo_i, hi = (int64)hi_i;

            #pragma loop_unroll(1)
            for (int iter = 0; iter < n_iters; ++iter) {
                const int64 span = hi - lo;
                const int64 q   = v_i32_max_b((span + (int64)15) >> 4, (int64)1);
                const int64 d1  = v_i32_min_b(q,       span), d2  = v_i32_min_b(d1  + q, span);
                const int64 d3  = v_i32_min_b(d2  + q, span), d4  = v_i32_min_b(d3  + q, span);
                const int64 d5  = v_i32_min_b(d4  + q, span), d6  = v_i32_min_b(d5  + q, span);
                const int64 d7  = v_i32_min_b(d6  + q, span), d8  = v_i32_min_b(d7  + q, span);
                const int64 d9  = v_i32_min_b(d8  + q, span), d10 = v_i32_min_b(d9  + q, span);
                const int64 d11 = v_i32_min_b(d10 + q, span), d12 = v_i32_min_b(d11 + q, span);
                const int64 d13 = v_i32_min_b(d12 + q, span), d14 = v_i32_min_b(d13 + q, span);
                const int64 d15 = v_i32_min_b(d14 + q, span);

                const short128 f1  = tk_bcast_i32_to_i16(lo + d1),  f2  = tk_bcast_i32_to_i16(lo + d2);
                const short128 f3  = tk_bcast_i32_to_i16(lo + d3),  f4  = tk_bcast_i32_to_i16(lo + d4);
                const short128 f5  = tk_bcast_i32_to_i16(lo + d5),  f6  = tk_bcast_i32_to_i16(lo + d6);
                const short128 f7  = tk_bcast_i32_to_i16(lo + d7),  f8  = tk_bcast_i32_to_i16(lo + d8);
                const short128 f9  = tk_bcast_i32_to_i16(lo + d9),  f10 = tk_bcast_i32_to_i16(lo + d10);
                const short128 f11 = tk_bcast_i32_to_i16(lo + d11), f12 = tk_bcast_i32_to_i16(lo + d12);
                const short128 f13 = tk_bcast_i32_to_i16(lo + d13), f14 = tk_bcast_i32_to_i16(lo + d14);
                const short128 f15 = tk_bcast_i32_to_i16(lo + d15);

                short128 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0;
                short128 c6 = 0, c7 = 0, c8 = 0, c9 = 0, c10 = 0;
                short128 c11 = 0, c12 = 0, c13 = 0, c14 = 0, c15 = 0;

                TK_SCAN_SLICE_15(isc, t, i0, i1, nv_act, (use_vlm && iter > 0), (use_vlm && iter == 0));

                const int64 n1  = tk_sum128_u16(c1),  n2  = tk_sum128_u16(c2),  n3  = tk_sum128_u16(c3);
                const int64 n4  = tk_sum128_u16(c4),  n5  = tk_sum128_u16(c5),  n6  = tk_sum128_u16(c6);
                const int64 n7  = tk_sum128_u16(c7),  n8  = tk_sum128_u16(c8),  n9  = tk_sum128_u16(c9);
                const int64 n10 = tk_sum128_u16(c10), n11 = tk_sum128_u16(c11), n12 = tk_sum128_u16(c12);
                const int64 n13 = tk_sum128_u16(c13), n14 = tk_sum128_u16(c14), n15 = tk_sum128_u16(c15);

                if (mode == 0) {
                    const int64_pair_t lh = tk_update16(lo, hi, K_s,
                                as_int64(f1) >> 16,  as_int64(f2) >> 16,  as_int64(f3) >> 16,  as_int64(f4) >> 16,  as_int64(f5) >> 16,
                                as_int64(f6) >> 16,  as_int64(f7) >> 16,  as_int64(f8) >> 16,  as_int64(f9) >> 16,  as_int64(f10) >> 16,
                                as_int64(f11) >> 16, as_int64(f12) >> 16, as_int64(f13) >> 16, as_int64(f14) >> 16, as_int64(f15) >> 16,
                                n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15);
                    lo = lh.v1;
                    hi = lh.v2;
                } else {
                    int64 out_c = (int64)0;
                    out_c = v_i32_sel_eq_i32_b(ilanes, 0,  n1,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 1,  n2,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 2,  n3,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 3,  n4,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 4,  n5,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 5,  n6,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 6,  n7,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 7,  n8,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 8,  n9,  out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 9,  n10, out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 10, n11, out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 11, n12, out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 12, n13, out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 13, n14, out_c);
                    out_c = v_i32_sel_eq_i32_b(ilanes, 14, n15, out_c);
                    int5 oc = {3072, w, 0, 0, 0};
                    v_i32_st_tnsr(oc, hist, out_c);
                }
            }
            if (mode == 0) {
                int5 oc = {3072, w, 0, 0, 0};
                v_i32_st_tnsr(oc, hist, lo);
            }
        }
        return;
    }

    // ---- Mode 1 (T TPCs): Global Pigeonhole Bracket [L, U] -> meta[0..1, t] ----
    if (mode == 1) {
        for (int t = start[0]; t < end[0]; ++t) {
            int lim = p0 + t + 1;
            if (lim > S_tot) lim = S_tot;
            if (lim <= M5_TK_K) continue;

            const int per   = (((lim + P - 1) / P) + 127) & ~127;
            const int P_act = (lim + per - 1) / per;
            const int w0    = t * P;
            int gL = 32767, gU = -32767;
            for (int p = 0; p < P_act; ++p) {
                int5 cc = {3072, w0 + p, 0, 0, 0};
                const int v = s_i32_ld_g((__global__ int*)gen_addr(cc, hist), SW_L0CD);
                if (v < gL) gL = v;
                if (v > gU) gU = v;
            }
            int64 mv = v_i32_sel_eq_i32_b(ilanes, 0, gL, (int64)0);
            mv       = v_i32_sel_eq_i32_b(ilanes, 1, gU, mv);
            int5 mc  = {0, t, 0, 0, 0};
            v_i32_st_tnsr(mc, meta, mv);
        }
        return;
    }

    // ---- Mode 3 (T TPCs): Global 16-way reduce -> tight bracket [L2, U2] in meta[0..1, t] ----
    if (mode == 3) {
        for (int t = start[0]; t < end[0]; ++t) {
            int lim = p0 + t + 1;
            if (lim > S_tot) lim = S_tot;
            if (lim <= M5_TK_K) continue;

            int5 m0c = {0, t, 0, 0, 0}, m1c = {1, t, 0, 0, 0};
            const int gL = s_i32_ld_g((__global__ int*)gen_addr(m0c, meta), SW_L0CD);
            const int gU = s_i32_ld_g((__global__ int*)gen_addr(m1c, meta), SW_L0CD);
            if (gL >= gU) continue;

            const int per   = (((lim + P - 1) / P) + 127) & ~127;
            const int P_act = (lim + per - 1) / per;
            const int w0    = t * P;

            int64 tot = (int64)0;
            for (int p = 0; p < P_act; ++p) {
                int5 hc = {3072, w0 + p, 0, 0, 0};
                tot = tot + v_i32_ld_tnsr_b(hc, hist, SW_L0CS);
            }
            cache_flush();
            tk_bridge_vecs(hist, w0, ulanes, as_uint64(tot), 0, 0, 0, 0, 1);

            const int span = gU - gL;
            const int q = ((span + 15) >> 4) > 1 ? ((span + 15) >> 4) : 1;
            int nL = gL, nU = gU;
            int hit_j = -1;
            for (int j = 14; j >= 0; --j) {
                int5 rc = {2048 + j, w0, 0, 0, 0};
                const int nj = s_i32_ld_g((__global__ int*)gen_addr(rc, hist));
                if (nj >= M5_TK_K) { hit_j = j; break; }
            }
            if (hit_j < 0) {
                int d1 = q > span ? span : q;
                nL = gL;
                nU = gL + d1 - 1;
            } else if (hit_j == 14) {
                int d15 = 15 * q > span ? span : 15 * q;
                nL = gL + d15;
                nU = gU;
            } else {
                int dj  = (hit_j + 1) * q; if (dj > span) dj = span;
                int dj1 = (hit_j + 2) * q; if (dj1 > span) dj1 = span;
                nL = gL + dj;
                nU = gL + dj1 - 1;
            }
            if (nU < nL) nU = nL;
            int64 mv = v_i32_sel_eq_i32_b(ilanes, 0, nL, (int64)0);
            mv       = v_i32_sel_eq_i32_b(ilanes, 1, nU, mv);
            int5 mc  = {0, t, 0, 0, 0};
            v_i32_st_tnsr(mc, meta, mv);
        }
        return;
    }

    // ---- Mode 4 (24 TPCs) & Mode 5 (T TPCs): Single shared exact-32-bit extractor body (compact .text!) ----
    if (mode == 4 || mode == 5) {
        const int is_stage1 = (mode == 5) ? 1 : 0;
        #pragma loop_unroll(1)
        for (int idx_w = start[0]; idx_w < end[0]; ++idx_w) {
            const int t = is_stage1 ? idx_w : (idx_w / P);
            const int w0 = t * P;
            const int scratch_col = is_stage1 ? w0 : idx_w;
            int lim = p0 + t + 1;
            if (lim > S_tot) lim = S_tot;

            if (lim <= M5_TK_K) {
                if (is_stage1) {
                    for (int j = 0; j < M5_TK_K; j += 64) {
                        int5 oc = {j, t, 0, 0, 0};
                        v_i32_st_tnsr(oc, top_idx, ilanes + j);
                    }
                }
                continue;
            }

            int5 m0c = {0, t, 0, 0, 0}, m1c = {1, t, 0, 0, 0};
            const int L2 = s_i32_ld_g((__global__ int*)gen_addr(m0c, meta), SW_L0CD);
            const int U2 = s_i32_ld_g((__global__ int*)gen_addr(m1c, meta), SW_L0CD);

            int i0 = 0, i1 = 0, nv_act = 0;
            if (!is_stage1) {
                const int p = idx_w - w0;
                const int per = (((lim + P - 1) / P) + 127) & ~127;
                i0 = p * per;
                i1 = i0 + per;
                if (i1 > lim) i1 = lim;
                const int n_el = (i1 > i0) ? (i1 - i0) : 0;
                if (n_el == 0) {
                    int5 cc = {3072, idx_w, 0, 0, 0};
                    v_i32_st_tnsr(cc, hist, (int64)0);
                    continue;
                }
                nv_act = (n_el + 127) >> 7;
                const int nv_pair = (n_el >> 7) & ~1;
                const int use_vlm_4 = (nv_act <= M5_TK_VLM_VECS);
                const int nwords_4  = (nv_act + 31) >> 5;
                const int n_bvecs_4 = (nwords_4 + 62) / 63;
                const short128 l2_v = (short128)(short)L2;

                tk_bgt_v[0] = (uint64)0u; tk_bgt_v[1] = (uint64)0u;
                short128 cge = (short128)0;
                #pragma loop_unroll(1)
                for (int bw = 0; bw < nwords_4; ++bw) {
                    uint64 acc = (uint64)0u;
                    const int v0 = bw << 5;
                    int v1 = v0 + 32;
                    if (v1 > nv_act) v1 = nv_act;
                    int v = v0;
                    #pragma loop_unroll(1)
                    for (; v + 1 < v1 && v + 1 < nv_pair; v += 2) {
                        const short128_pair_t pr = tk_load256_k16_full(isc, i0 + (v << 7), t);
                        if (use_vlm_4) { tk_vlm_k16[v] = pr.v1; tk_vlm_k16[v + 1] = pr.v2; }
                        const short128 g0 = v_i16_sel_less_i16_b(pr.v1, l2_v, (short128)0, (short128)1);
                        const short128 g1 = v_i16_sel_less_i16_b(pr.v2, l2_v, (short128)0, (short128)1);
                        cge = cge + (g0 + g1);
                        acc = acc | v_u32_sel_eq_u32_b(as_uint64(g0), (uint64)0u, (uint64)0u, (uint64)(1u << (v - v0)))
                                  | v_u32_sel_eq_u32_b(as_uint64(g1), (uint64)0u, (uint64)0u, (uint64)(1u << (v + 1 - v0)));
                    }
                    for (; v < v1; ++v) {
                        const int off0 = i0 + (v << 7);
                        int vn = i1 - off0;
                        if (vn > 128) vn = 128;
                        const short128 x = tk_load128_k16_only(isc, off0, t, vn, elem_off128);
                        if (use_vlm_4) tk_vlm_k16[v] = x;
                        const short128 g = v_i16_sel_less_i16_b(x, l2_v, (short128)0, (short128)1);
                        cge = cge + g;
                        acc = acc | v_u32_sel_eq_u32_b(as_uint64(g), (uint64)0u, (uint64)0u, (uint64)(1u << (v - v0)));
                    }
                    const int bv = (bw >= 63) ? 1 : 0;
                    const int bl = bw - bv * 63;
                    tk_bgt_v[bv] = v_u32_sel_eq_u32_b(ulanes, (uint64)bl, tk_or64(acc), tk_bgt_v[bv]);
                }
                uint64 st_v = v_u32_sel_eq_u32_b(ulanes, (uint64)0u, as_uint64(tk_sum128_u16(cge)), (uint64)0u);
                cache_flush();
                if (n_bvecs_4 == 1) tk_bridge_vecs(hist, idx_w, ulanes, tk_bgt_v[0], st_v, 0, 0, 0, 2);
                else                tk_bridge_vecs(hist, idx_w, ulanes, tk_bgt_v[0], tk_bgt_v[1], st_v, 0, 0, 3);

                int5 cntc = {2048 + (n_bvecs_4 << 6), idx_w, 0, 0, 0};
                const int cnt_ge = s_i32_ld_g((__global__ int*)gen_addr(cntc, hist));

                if (cnt_ge == 0) {
                    int5 cc = {3072, idx_w, 0, 0, 0};
                    v_i32_st_tnsr(cc, hist, (int64)0);
                    continue;
                }
                if (cnt_ge <= M5_TK_K) {
                    // Common fast path: emit ONLY the ~341 (T=4) or ~85 (T=1) global candidates k16 >= L2!
                    int n_hits = 0;
                    for (int bw = 0; bw < nwords_4; ++bw) {
                        const int bv = (bw >= 63) ? 1 : 0;
                        const int bl = bw - bv * 63;
                        int5 og = {2048 + (bv << 6) + bl, idx_w, 0, 0, 0};
                        unsigned m = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(og, hist));
                        const int v0 = bw << 5;
                        while (m != 0u) {
                            const int b = tk_ctz32(m);
                            m &= (m - 1u);
                            if (n_hits < M5_TK_K) tk_hits[n_hits++] = v0 + b;
                        }
                    }
                    int out_blk = 0, lane_k = 0;
                    #pragma loop_unroll(1)
                    for (int h0 = 0; h0 < n_hits && out_blk < 32; h0 += 240) {
                        int cnt = n_hits - h0;
                        if (cnt > 240) cnt = 240;
                        const int n_vecs = (cnt + 14) / 15;
                        unsigned mags[16];
                        for (int vv = 0; vv < n_vecs; ++vv) {
                            int5 sg = {2048 + (vv << 6) + 63, idx_w, 0, 0, 0};
                            mags[vv] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sg, hist), SW_L0CD)) ^
                                       (0xA5A55A5Au + (unsigned)(vv * 0x11111111u));
                        }
                        #pragma loop_unroll(1)
                        for (int vv = 0; vv < n_vecs; ++vv) {
                            uint64 pack = (uint64)0u;
                            int take = cnt - vv * 15;
                            if (take > 15) take = 15;
                            const int base_h = h0 + vv * 15;
                            #pragma loop_unroll(1)
                            for (int k = 0; k < take; ++k) {
                                const int v = tk_hits[base_h + k];
                                short128 x;
                                if (use_vlm_4) {
                                    x = tk_vlm_k16[v];
                                } else {
                                    const int off0 = i0 + (v << 7);
                                    int vn = i1 - off0;
                                    if (vn > 128) vn = 128;
                                    x = tk_load128_k16_only(isc, off0, t, vn, elem_off128);
                                }
                                const uint64 pg = as_uint64(v_i16_sel_less_i16_b(x, l2_v, (short128)0, (short128)1));
                                const uint64 mg = v_u32_sel_eq_u32_b(pg & (uint64)0xFFFFu, (uint64)0u, (uint64)0u, b_lo) |
                                                  v_u32_sel_eq_u32_b(pg >> 16,             (uint64)0u, (uint64)0u, b_hi);
                                pack = v_u32_sel_eq_u32_b(ulanes_m16, (uint64)k, tk_or16_per_dg(mg), pack);
                            }
                            pack = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags[vv], pack);
                            int5 zg = {2048 + (vv << 6), idx_w, 0, 0, 0};
                            v_u32_st_tnsr(zg, hist, pack);
                        }
                        #pragma loop_unroll(1)
                        for (int spin = 0; spin < 4096; ++spin) {
                            cache_invalidate(SW_D | SW_RST_D_PREF);
                            int ok = 1;
                            for (int vv = 0; vv < n_vecs; ++vv) {
                                int5 sg = {2048 + (vv << 6) + 63, idx_w, 0, 0, 0};
                                if ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sg, hist), SW_L0CD) != mags[vv]) { ok = 0; break; }
                            }
                            if (ok) break;
                        }
                        #pragma loop_unroll(1)
                        for (int vv = 0; vv < n_vecs && out_blk < 32; ++vv) {
                            int take = cnt - vv * 15;
                            if (take > 15) take = 15;
                            const int base_h = h0 + vv * 15;
                            const int vg_off = 2048 + (vv << 6);
                            #pragma loop_unroll(1)
                            for (int k = 0; k < take && out_blk < 32; ++k) {
                                const int v_base = i0 + (tk_hits[base_h + k] << 7);
                                unsigned gw[4];
                                for (int q = 0; q < 4; ++q) {
                                    int5 cg = {vg_off + (q << 4) + k, idx_w, 0, 0, 0};
                                    gw[q] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(cg, hist));
                                }
                                for (int q = 0; q < 4 && out_blk < 32; ++q) {
                                    unsigned um = gw[q] & 0xFFFFu;
                                    const int qbase = v_base + (q << 4);
                                    while (um != 0u && out_blk < 32) {
                                        const int bit = tk_ctz32(um);
                                        um &= (um - 1u);
                                        tk_pbuf[lane_k] = qbase + bit;
                                        if (++lane_k == 64) { tk_flush_pbuf(isc, cand, 0, t, 64, out_blk++, ilanes); lane_k = 0; }
                                    }
                                }
                                for (int q = 0; q < 4 && out_blk < 32; ++q) {
                                    unsigned um = gw[q] >> 16;
                                    const int qbase = v_base + 64 + (q << 4);
                                    while (um != 0u && out_blk < 32) {
                                        const int bit = tk_ctz32(um);
                                        um &= (um - 1u);
                                        tk_pbuf[lane_k] = qbase + bit;
                                        if (++lane_k == 64) { tk_flush_pbuf(isc, cand, 0, t, 64, out_blk++, ilanes); lane_k = 0; }
                                    }
                                }
                            }
                        }
                    }
                    if (lane_k > 0 && out_blk < 32) tk_flush_pbuf(isc, cand, 0, t, lane_k, out_blk++, ilanes);
                    for (int b = 0; b < out_blk; ++b) {
                        int5 oc = {b << 6, idx_w, 0, 0, 0};
                        v_i32_st_tnsr(oc, cand, tk_out_idx[b]);
                        v_i32_st_tnsr(oc, hist, tk_out_val[b]);
                    }
                    int5 cc = {3072, idx_w, 0, 0, 0};
                    v_i32_st_tnsr(cc, hist, (int64)cnt_ge);
                    continue;
                }
                // Fall through to shared exact-32-bit Top-2048 body below if cnt_ge > 2048!
            } else {
                int s5_cnt[24];
                int tot_cands = 0;
                for (int p = 0; p < P; ++p) {
                    int5 cc = {3072, w0 + p, 0, 0, 0};
                    int cnt = s_i32_ld_g((__global__ int*)gen_addr(cc, hist), SW_L0CD);
                    if (cnt < 0) cnt = 0;
                    if (cnt > M5_TK_K) cnt = M5_TK_K;
                    s5_cnt[p] = cnt;
                    tot_cands += cnt;
                    for (int k0 = 0; k0 < cnt && nv_act < 384; k0 += 128) {
                        int vn = cnt - k0;
                        if (vn > 128) vn = 128;
                        tk_s1_meta[nv_act++] = ((unsigned)p << 24) | ((unsigned)k0 << 8) | (unsigned)vn;
                    }
                }
                if (tot_cands == M5_TK_K) {
                    int out_blk = 0, lane_k = 0;
                    for (int p = 0; p < P && out_blk < 32; ++p) {
                        const int cnt = s5_cnt[p];
                        const int col = w0 + p;
                        for (int k = 0; k < cnt && out_blk < 32; ++k) {
                            tk_pbuf[lane_k] = k;
                            tk_pcol[lane_k] = col;
                            if (++lane_k == 64) { tk_flush_pbuf(isc, cand, 1, t, 64, out_blk++, ilanes); lane_k = 0; }
                        }
                    }
                    for (int b = 0; b < 32; ++b) {
                        int5 oc = {b << 6, t, 0, 0, 0};
                        v_i32_st_tnsr(oc, top_idx, tk_out_idx[b]);
                    }
                    continue;
                }
            }

            // ---- SINGLE shared Pure-VPU Exact 32-bit Top-2048 body (Mode 5 & rare Mode 4 fallback!) ----
            #define TK_VEC_PARAMS(VV, OFF0, COL, VALN) do { \
                if (is_stage1) { \
                    const unsigned _m = tk_s1_meta[(VV)]; \
                    COL  = w0 + (int)(_m >> 24); \
                    OFF0 = (int)((_m >> 8) & 0xFFFFu); \
                    VALN = (int)(_m & 0xFFu); \
                } else { \
                    OFF0 = i0 + ((VV) << 7); \
                    COL  = t; \
                    VALN = i1 - OFF0; \
                    if (VALN > 128) VALN = 128; \
                } \
            } while (0)
            #define TK_LOAD_K16(VV, DST_K16) do { \
                int _off0, _col, _vn; \
                TK_VEC_PARAMS((VV), _off0, _col, _vn); \
                DST_K16 = is_stage1 ? tk_load128_k16_only(hist, _off0, _col, _vn, elem_off128) \
                                    : tk_load128_k16_only(isc,  _off0, _col, _vn, elem_off128); \
            } while (0)
            #define TK_LOAD_BOTH(VV, DST_K16, DST_LO16) do { \
                int _off0, _col, _vn; \
                TK_VEC_PARAMS((VV), _off0, _col, _vn); \
                const short128_pair_t _pr = is_stage1 ? tk_load128_k16_lo16(hist, _off0, _col, _vn, elem_off128) \
                                                      : tk_load128_k16_lo16(isc,  _off0, _col, _vn, elem_off128); \
                DST_K16 = _pr.v1; DST_LO16 = _pr.v2; \
            } while (0)

            const int use_vlm = (nv_act <= M5_TK_VLM_VECS);
            const int nwords  = (nv_act + 31) >> 5;
            const int n_bvecs = (nwords + 62) / 63;

            int64 lo = (int64)L2, hi = (int64)U2;
            const int span_init = U2 - L2;
            const int n_iters = (span_init <= 0) ? 0 : ((span_init <= 7) ? 1 : ((span_init <= 63) ? 2 : ((span_init <= 511) ? 3 : 6)));

            if (n_iters == 0 && use_vlm && is_stage1) {
                #pragma loop_unroll(1)
                for (int v = 0; v < nv_act; ++v) { short128 x; TK_LOAD_K16(v, x); tk_vlm_k16[v] = x; }
            }
            // Compact 8-way exact VPU search on [L2..U2] (typically 0-2 iters on ~22 VLM vecs = ~2 us!)
            #pragma loop_unroll(1)
            for (int iter = 0; iter < n_iters; ++iter) {
                const int64 span = hi - lo;
                const int64 q  = v_i32_max_b((span + (int64)7) >> 3, (int64)1);
                const int64 d1 = v_i32_min_b(q,      span), d2 = v_i32_min_b(d1 + q, span);
                const int64 d3 = v_i32_min_b(d2 + q, span), d4 = v_i32_min_b(d3 + q, span);
                const int64 d5 = v_i32_min_b(d4 + q, span), d6 = v_i32_min_b(d5 + q, span);
                const int64 d7 = v_i32_min_b(d6 + q, span);
                const int64 m1 = lo + d1, m2 = lo + d2, m3 = lo + d3, m4 = lo + d4;
                const int64 m5 = lo + d5, m6 = lo + d6, m7 = lo + d7;
                const short128 f1 = tk_bcast_i32_to_i16(m1), f2 = tk_bcast_i32_to_i16(m2), f3 = tk_bcast_i32_to_i16(m3);
                const short128 f4 = tk_bcast_i32_to_i16(m4), f5 = tk_bcast_i32_to_i16(m5), f6 = tk_bcast_i32_to_i16(m6);
                const short128 f7 = tk_bcast_i32_to_i16(m7);
                short128 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
                const int read_vlm = use_vlm && (!is_stage1 || iter > 0);
                #pragma loop_unroll(1)
                for (int v = 0; v < nv_act; ++v) {
                    short128 x;
                    if (read_vlm) { x = tk_vlm_k16[v]; } else { TK_LOAD_K16(v, x); if (use_vlm) tk_vlm_k16[v] = x; }
                    c1 = c1 + v_i16_sel_less_i16_b(x, f1, (short128)0, (short128)1);
                    c2 = c2 + v_i16_sel_less_i16_b(x, f2, (short128)0, (short128)1);
                    c3 = c3 + v_i16_sel_less_i16_b(x, f3, (short128)0, (short128)1);
                    c4 = c4 + v_i16_sel_less_i16_b(x, f4, (short128)0, (short128)1);
                    c5 = c5 + v_i16_sel_less_i16_b(x, f5, (short128)0, (short128)1);
                    c6 = c6 + v_i16_sel_less_i16_b(x, f6, (short128)0, (short128)1);
                    c7 = c7 + v_i16_sel_less_i16_b(x, f7, (short128)0, (short128)1);
                }
                const int64_pair_t lh = tk_update8(lo, hi, M5_TK_K, m1, m2, m3, m4, m5, m6, m7,
                    tk_sum128_u16(c1), tk_sum128_u16(c2), tk_sum128_u16(c3), tk_sum128_u16(c4),
                    tk_sum128_u16(c5), tk_sum128_u16(c6), tk_sum128_u16(c7));
                lo = lh.v1; hi = lh.v2;
            }
            const short128 thr16_v = tk_bcast_i32_to_i16(lo);

            tk_bgt_v[0] = (uint64)0u; tk_bgt_v[1] = (uint64)0u;
            tk_beq_v[0] = (uint64)0u; tk_beq_v[1] = (uint64)0u;
            short128 cgt = (short128)0, ceq = (short128)0;
            #pragma loop_unroll(1)
            for (int bw = 0; bw < nwords; ++bw) {
                uint64 acc_gt = (uint64)0u, acc_eq = (uint64)0u;
                const int v0 = bw << 5;
                int v1 = v0 + 32;
                if (v1 > nv_act) v1 = nv_act;
                #pragma loop_unroll(1)
                for (int v = v0; v < v1; ++v) {
                    short128 x;
                    if (use_vlm) { x = tk_vlm_k16[v]; } else { TK_LOAD_K16(v, x); }
                    const short128 gt_s = v_i16_sel_grt_i16_b(x, thr16_v, (short128)1, (short128)0);
                    const short128 eq_s = v_i16_sel_eq_i16_b(x,  thr16_v, (short128)1, (short128)0);
                    cgt = cgt + gt_s; ceq = ceq + eq_s;
                    const uint64 bit_k = (uint64)(1u << (v - v0));
                    acc_gt = acc_gt | v_u32_sel_eq_u32_b(as_uint64(gt_s), (uint64)0u, (uint64)0u, bit_k);
                    acc_eq = acc_eq | v_u32_sel_eq_u32_b(as_uint64(eq_s), (uint64)0u, (uint64)0u, bit_k);
                }
                const int bv = (bw >= 63) ? 1 : 0;
                const int bl = bw - bv * 63;
                tk_bgt_v[bv] = v_u32_sel_eq_u32_b(ulanes, (uint64)bl, tk_or64(acc_gt), tk_bgt_v[bv]);
                tk_beq_v[bv] = v_u32_sel_eq_u32_b(ulanes, (uint64)bl, tk_or64(acc_eq), tk_beq_v[bv]);
            }
            uint64 stat_v = v_u32_sel_eq_u32_b(ulanes, (uint64)0u, as_uint64(tk_sum128_u16(cgt)), (uint64)0u);
            stat_v        = v_u32_sel_eq_u32_b(ulanes, (uint64)1u, as_uint64(tk_sum128_u16(ceq)), stat_v);

            cache_flush();
            if (n_bvecs == 1) tk_bridge_vecs(hist, scratch_col, ulanes, tk_bgt_v[0], tk_beq_v[0], stat_v, 0, 0, 3);
            else              tk_bridge_vecs(hist, scratch_col, ulanes, tk_bgt_v[0], tk_bgt_v[1], tk_beq_v[0], tk_beq_v[1], stat_v, 5);

            for (int bw = 0; bw < nwords; ++bw) {
                const int bv = (bw >= 63) ? 1 : 0;
                const int bl = bw - bv * 63;
                int5 og = {2048 + (bv << 6) + bl,             scratch_col, 0, 0, 0};
                int5 oe = {2048 + ((n_bvecs + bv) << 6) + bl, scratch_col, 0, 0, 0};
                tk_bm_gt[bw] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(og, hist));
                tk_bm_eq[bw] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(oe, hist));
            }
            int5 sc0 = {2048 + ((2 * n_bvecs) << 6) + 0, scratch_col, 0, 0, 0};
            int5 sc1 = {2048 + ((2 * n_bvecs) << 6) + 1, scratch_col, 0, 0, 0};
            const int n_gt16 = s_i32_ld_g((__global__ int*)gen_addr(sc0, hist));
            const int n_eq16 = s_i32_ld_g((__global__ int*)gen_addr(sc1, hist));
            int eq_rem = M5_TK_K - n_gt16;
            if (eq_rem < 0) eq_rem = 0;

            int use_lo_refine = 0;
            short128 thr_lo_v = (short128)(-32768);
            if (eq_rem > 0 && n_eq16 > eq_rem) {
                short128 vmin = (short128)32767, vmax = (short128)(-32768);
                #pragma loop_unroll(1)
                for (int bw = 0; bw < nwords; ++bw) {
                    unsigned m = tk_bm_eq[bw];
                    const int v0 = bw << 5;
                    while (m != 0u) {
                        const int b = tk_ctz32(m); m &= (m - 1u);
                        short128 k16, lo16; TK_LOAD_BOTH(v0 + b, k16, lo16);
                        vmin = v_i16_min_b(vmin, v_i16_sel_eq_i16_b(k16, thr16_v, lo16, (short128)32767));
                        vmax = v_i16_max_b(vmax, v_i16_sel_eq_i16_b(k16, thr16_v, lo16, (short128)(-32768)));
                    }
                }
                uint64 mm_v = v_u32_sel_eq_u32_b(ulanes, (uint64)0u, as_uint64(tk_min128_i16(vmin)), (uint64)0u);
                mm_v        = v_u32_sel_eq_u32_b(ulanes, (uint64)1u, as_uint64(tk_max128_i16(vmax)), mm_v);
                tk_bridge_vecs(hist, scratch_col, ulanes, mm_v, 0, 0, 0, 0, 1);
                int5 mc0 = {2048 + 0, scratch_col, 0, 0, 0}, mc1 = {2048 + 1, scratch_col, 0, 0, 0};
                const int min_lo = s_i32_ld_g((__global__ int*)gen_addr(mc0, hist));
                const int max_lo = s_i32_ld_g((__global__ int*)gen_addr(mc1, hist));

                if (min_lo < max_lo) {
                    use_lo_refine = 1;
                    int64 llo = (int64)min_lo, lhi = (int64)max_lo;
                    #pragma loop_unroll(1)
                    for (int iter = 0; iter < 6; ++iter) {
                        const int64 span = lhi - llo;
                        const int64 q  = v_i32_max_b((span + (int64)7) >> 3, (int64)1);
                        const int64 d1 = v_i32_min_b(q,      span), d2 = v_i32_min_b(d1 + q, span);
                        const int64 d3 = v_i32_min_b(d2 + q, span), d4 = v_i32_min_b(d3 + q, span);
                        const int64 d5 = v_i32_min_b(d4 + q, span), d6 = v_i32_min_b(d5 + q, span);
                        const int64 d7 = v_i32_min_b(d6 + q, span);
                        const int64 m1 = llo + d1, m2 = llo + d2, m3 = llo + d3, m4 = llo + d4;
                        const int64 m5 = llo + d5, m6 = llo + d6, m7 = llo + d7;
                        const short128 f1 = tk_bcast_i32_to_i16(m1), f2 = tk_bcast_i32_to_i16(m2), f3 = tk_bcast_i32_to_i16(m3);
                        const short128 f4 = tk_bcast_i32_to_i16(m4), f5 = tk_bcast_i32_to_i16(m5), f6 = tk_bcast_i32_to_i16(m6);
                        const short128 f7 = tk_bcast_i32_to_i16(m7);
                        short128 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
                        #pragma loop_unroll(1)
                        for (int bw = 0; bw < nwords; ++bw) {
                            unsigned m = tk_bm_eq[bw];
                            const int v0 = bw << 5;
                            while (m != 0u) {
                                const int b = tk_ctz32(m); m &= (m - 1u);
                                short128 k16, lo16; TK_LOAD_BOTH(v0 + b, k16, lo16);
                                const short128 em = v_i16_sel_eq_i16_b(k16, thr16_v, (short128)1, (short128)0);
                                c1 = c1 + v_i16_sel_less_i16_b(lo16, f1, (short128)0, em);
                                c2 = c2 + v_i16_sel_less_i16_b(lo16, f2, (short128)0, em);
                                c3 = c3 + v_i16_sel_less_i16_b(lo16, f3, (short128)0, em);
                                c4 = c4 + v_i16_sel_less_i16_b(lo16, f4, (short128)0, em);
                                c5 = c5 + v_i16_sel_less_i16_b(lo16, f5, (short128)0, em);
                                c6 = c6 + v_i16_sel_less_i16_b(lo16, f6, (short128)0, em);
                                c7 = c7 + v_i16_sel_less_i16_b(lo16, f7, (short128)0, em);
                            }
                        }
                        const int64_pair_t lh2 = tk_update8(llo, lhi, eq_rem, m1, m2, m3, m4, m5, m6, m7,
                            tk_sum128_u16(c1), tk_sum128_u16(c2), tk_sum128_u16(c3), tk_sum128_u16(c4),
                            tk_sum128_u16(c5), tk_sum128_u16(c6), tk_sum128_u16(c7));
                        llo = lh2.v1; lhi = lh2.v2;
                    }
                    thr_lo_v = tk_bcast_i32_to_i16(llo);

                    tk_bgt_v[0] = (uint64)0u; tk_bgt_v[1] = (uint64)0u;
                    tk_beq_v[0] = (uint64)0u; tk_beq_v[1] = (uint64)0u;
                    short128 cgt_lo = (short128)0;
                    #pragma loop_unroll(1)
                    for (int bw = 0; bw < nwords; ++bw) {
                        unsigned m = tk_bm_eq[bw];
                        if (m == 0u) continue;
                        uint64 acc_gt = (uint64)0u, acc_eq = (uint64)0u;
                        const int v0 = bw << 5;
                        while (m != 0u) {
                            const int b = tk_ctz32(m); m &= (m - 1u);
                            short128 k16, lo16; TK_LOAD_BOTH(v0 + b, k16, lo16);
                            const short128 em = v_i16_sel_eq_i16_b(k16, thr16_v, (short128)1, (short128)0);
                            const short128 gt_s = v_i16_sel_grt_i16_b(lo16, thr_lo_v, em, (short128)0);
                            const short128 eq_s = v_i16_sel_eq_i16_b(lo16,  thr_lo_v, em, (short128)0);
                            cgt_lo = cgt_lo + gt_s;
                            const uint64 bit_k = (uint64)(1u << b);
                            acc_gt = acc_gt | v_u32_sel_eq_u32_b(as_uint64(gt_s), (uint64)0u, (uint64)0u, bit_k);
                            acc_eq = acc_eq | v_u32_sel_eq_u32_b(as_uint64(eq_s), (uint64)0u, (uint64)0u, bit_k);
                        }
                        const int bv = (bw >= 63) ? 1 : 0;
                        const int bl = bw - bv * 63;
                        tk_bgt_v[bv] = v_u32_sel_eq_u32_b(ulanes, (uint64)bl, tk_or64(acc_gt), tk_bgt_v[bv]);
                        tk_beq_v[bv] = v_u32_sel_eq_u32_b(ulanes, (uint64)bl, tk_or64(acc_eq), tk_beq_v[bv]);
                    }
                    uint64 st2_v = v_u32_sel_eq_u32_b(ulanes, (uint64)0u, as_uint64(tk_sum128_u16(cgt_lo)), (uint64)0u);
                    if (n_bvecs == 1) tk_bridge_vecs(hist, scratch_col, ulanes, tk_bgt_v[0], tk_beq_v[0], st2_v, 0, 0, 3);
                    else              tk_bridge_vecs(hist, scratch_col, ulanes, tk_bgt_v[0], tk_bgt_v[1], tk_beq_v[0], tk_beq_v[1], st2_v, 5);
                    for (int bw = 0; bw < nwords; ++bw) {
                        const int bv = (bw >= 63) ? 1 : 0;
                        const int bl = bw - bv * 63;
                        int5 og = {2048 + (bv << 6) + bl,             scratch_col, 0, 0, 0};
                        int5 oe = {2048 + ((n_bvecs + bv) << 6) + bl, scratch_col, 0, 0, 0};
                        tk_bm_gt[bw] |= (unsigned)s_i32_ld_g((__global__ int*)gen_addr(og, hist));
                        tk_bm_eq[bw]  = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(oe, hist));
                    }
                    int5 glc = {2048 + ((2 * n_bvecs) << 6) + 0, scratch_col, 0, 0, 0};
                    eq_rem -= s_i32_ld_g((__global__ int*)gen_addr(glc, hist));
                    if (eq_rem < 0) eq_rem = 0;
                }
            }

            int n_hits = 0, eq_vecs_taken = 0;
            #pragma loop_unroll(1)
            for (int bw = 0; bw < nwords; ++bw) {
                const unsigned mg = tk_bm_gt[bw];
                const unsigned me = (eq_vecs_taken < eq_rem) ? tk_bm_eq[bw] : 0u;
                unsigned m = mg | me;
                const int v0 = bw << 5;
                while (m != 0u) {
                    const int b = tk_ctz32(m);
                    const unsigned bit = 1u << b;
                    if (mg & bit) {
                        if (n_hits < M5_TK_K) tk_hits[n_hits++] = v0 + b;
                        if ((me & bit) && eq_vecs_taken < eq_rem) ++eq_vecs_taken;
                    } else if (eq_vecs_taken < eq_rem) {
                        if (n_hits < M5_TK_K) tk_hits[n_hits++] = v0 + b;
                        ++eq_vecs_taken;
                    }
                    m &= (m - 1u);
                }
            }

            int out_blk = 0, lane_k = 0;
            #pragma loop_unroll(1)
            for (int h0 = 0; h0 < n_hits && out_blk < 32; h0 += 120) {
                int cnt = n_hits - h0;
                if (cnt > 120) cnt = 120;
                const int n_vecs = (cnt + 14) / 15;
                unsigned mags_g[8], mags_e[8];
                for (int vv = 0; vv < n_vecs; ++vv) {
                    int5 sg = {2048 + (vv << 6) + 63,       scratch_col, 0, 0, 0};
                    int5 se = {2048 + ((8 + vv) << 6) + 63, scratch_col, 0, 0, 0};
                    mags_g[vv] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sg, hist), SW_L0CD)) ^ (0xA5A55A5Au + (unsigned)(vv * 0x11111111u));
                    mags_e[vv] = ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(se, hist), SW_L0CD)) ^ (0x5A5AA5A5u + (unsigned)(vv * 0x11111111u));
                }
                #pragma loop_unroll(1)
                for (int vv = 0; vv < n_vecs; ++vv) {
                    uint64 pack_g = (uint64)0u, pack_e = (uint64)0u;
                    int take = cnt - vv * 15;
                    if (take > 15) take = 15;
                    const int base_h = h0 + vv * 15;
                    #pragma loop_unroll(1)
                    for (int k = 0; k < take; ++k) {
                        const int v = tk_hits[base_h + k];
                        uint64 pg, pe;
                        if (use_lo_refine) {
                            short128 k16, lo16; TK_LOAD_BOTH(v, k16, lo16);
                            const short128 gt16 = v_i16_sel_grt_i16_b(k16, thr16_v, (short128)1, (short128)0);
                            const short128 eq16 = v_i16_sel_eq_i16_b(k16,  thr16_v, (short128)1, (short128)0);
                            pg = as_uint64(gt16 | v_i16_sel_grt_i16_b(lo16, thr_lo_v, eq16, (short128)0));
                            pe = as_uint64(v_i16_sel_eq_i16_b(lo16, thr_lo_v, eq16, (short128)0));
                        } else {
                            short128 k16;
                            if (use_vlm) { k16 = tk_vlm_k16[v]; } else { TK_LOAD_K16(v, k16); }
                            pg = as_uint64(v_i16_sel_grt_i16_b(k16, thr16_v, (short128)1, (short128)0));
                            pe = as_uint64(v_i16_sel_eq_i16_b(k16,  thr16_v, (short128)1, (short128)0));
                        }
                        const uint64 mg = v_u32_sel_eq_u32_b(pg & (uint64)0xFFFFu, (uint64)0u, (uint64)0u, b_lo) |
                                          v_u32_sel_eq_u32_b(pg >> 16,             (uint64)0u, (uint64)0u, b_hi);
                        const uint64 me = v_u32_sel_eq_u32_b(pe & (uint64)0xFFFFu, (uint64)0u, (uint64)0u, b_lo) |
                                          v_u32_sel_eq_u32_b(pe >> 16,             (uint64)0u, (uint64)0u, b_hi);
                        pack_g = v_u32_sel_eq_u32_b(ulanes_m16, (uint64)k, tk_or16_per_dg(mg), pack_g);
                        pack_e = v_u32_sel_eq_u32_b(ulanes_m16, (uint64)k, tk_or16_per_dg(me), pack_e);
                    }
                    pack_g = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags_g[vv], pack_g);
                    pack_e = v_u32_sel_eq_u32_b(ulanes, (uint64)63u, (uint64)mags_e[vv], pack_e);
                    int5 zg = {2048 + (vv << 6),       scratch_col, 0, 0, 0}; v_u32_st_tnsr(zg, hist, pack_g);
                    int5 ze = {2048 + ((8 + vv) << 6), scratch_col, 0, 0, 0}; v_u32_st_tnsr(ze, hist, pack_e);
                }
                #pragma loop_unroll(1)
                for (int spin = 0; spin < 4096; ++spin) {
                    cache_invalidate(SW_D | SW_RST_D_PREF);
                    int ok = 1;
                    for (int vv = 0; vv < n_vecs; ++vv) {
                        int5 sg = {2048 + (vv << 6) + 63,       scratch_col, 0, 0, 0};
                        int5 se = {2048 + ((8 + vv) << 6) + 63, scratch_col, 0, 0, 0};
                        if ((unsigned)s_i32_ld_g((__global__ int*)gen_addr(sg, hist), SW_L0CD) != mags_g[vv] ||
                            (unsigned)s_i32_ld_g((__global__ int*)gen_addr(se, hist), SW_L0CD) != mags_e[vv]) { ok = 0; break; }
                    }
                    if (ok) break;
                }
                #pragma loop_unroll(1)
                for (int vv = 0; vv < n_vecs && out_blk < 32; ++vv) {
                    int take = cnt - vv * 15;
                    if (take > 15) take = 15;
                    const int base_h = h0 + vv * 15;
                    const int vg_off = 2048 + (vv << 6);
                    const int ve_off = 2048 + ((8 + vv) << 6);
                    #pragma loop_unroll(1)
                    for (int k = 0; k < take && out_blk < 32; ++k) {
                        const int v = tk_hits[base_h + k];
                        const unsigned vm = is_stage1 ? tk_s1_meta[v] : 0u;
                        const int v_col  = is_stage1 ? (w0 + (int)(vm >> 24)) : t;
                        const int v_base = is_stage1 ? (int)((vm >> 8) & 0xFFFFu) : (i0 + (v << 7));
                        unsigned gw[4], ew[4];
                        for (int q = 0; q < 4; ++q) {
                            int5 cg = {vg_off + (q << 4) + k, scratch_col, 0, 0, 0};
                            int5 ce = {ve_off + (q << 4) + k, scratch_col, 0, 0, 0};
                            gw[q] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(cg, hist));
                            ew[q] = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(ce, hist));
                        }
                        #define TK_EMIT_BUF(HALF_OFF, SHIFT_BITS) do { \
                            for (int q = 0; q < 4 && out_blk < 32; ++q) { \
                                const unsigned gm = (SHIFT_BITS) ? (gw[q] >> 16) : (gw[q] & 0xFFFFu); \
                                const unsigned em = (eq_rem > 0) ? ((SHIFT_BITS) ? (ew[q] >> 16) : (ew[q] & 0xFFFFu)) : 0u; \
                                unsigned um = gm | em; \
                                const int qbase = v_base + (HALF_OFF) + (q << 4); \
                                while (um != 0u && out_blk < 32) { \
                                    const int bit = tk_ctz32(um); \
                                    const unsigned bm = 1u << bit; \
                                    um &= (um - 1u); \
                                    int emit = 0; \
                                    if (gm & bm) { emit = 1; } \
                                    else if (eq_rem > 0) { emit = 1; --eq_rem; } \
                                    if (emit) { \
                                        tk_pbuf[lane_k] = qbase + bit; \
                                        if (is_stage1) tk_pcol[lane_k] = v_col; \
                                        if (++lane_k == 64) { tk_flush_pbuf(isc, cand, is_stage1, t, 64, out_blk++, ilanes); lane_k = 0; } \
                                    } \
                                } \
                            } \
                        } while (0)
                        TK_EMIT_BUF(0, 0);
                        TK_EMIT_BUF(64, 1);
                        #undef TK_EMIT_BUF
                    }
                }
            }
            if (lane_k > 0 && out_blk < 32) tk_flush_pbuf(isc, cand, is_stage1, t, lane_k, out_blk++, ilanes);
            while (out_blk < 32) {
                tk_out_idx[out_blk] = (int64)0;
                if (!is_stage1) tk_out_val[out_blk] = (int64)0;
                ++out_blk;
            }
            if (is_stage1) {
                for (int b = 0; b < 32; ++b) { int5 oc = {b << 6, t, 0, 0, 0}; v_i32_st_tnsr(oc, top_idx, tk_out_idx[b]); }
            } else {
                for (int b = 0; b < 32; ++b) {
                    int5 oc = {b << 6, scratch_col, 0, 0, 0};
                    v_i32_st_tnsr(oc, cand, tk_out_idx[b]);
                    v_i32_st_tnsr(oc, hist, tk_out_val[b]);
                }
                int5 cc = {3072, scratch_col, 0, 0, 0};
                v_i32_st_tnsr(cc, hist, (int64)M5_TK_K);
            }
            #undef TK_VEC_PARAMS
            #undef TK_LOAD_K16
            #undef TK_LOAD_BOTH
        }
        return;
    }
}
