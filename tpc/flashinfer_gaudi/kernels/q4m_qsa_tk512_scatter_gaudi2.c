// SPDX-License-Identifier: Apache-2.0
// Qwen4Moe 24-TPC Parallel Radix QSA T=1/MTP Top-512 — Stage 3: 8x Fast-Reject + Pure Vector Emit.
// Tensors (dim 0 fastest):
//   bsc_max      f32 [NB, 1]
//   meta         i32 [128]
//   cand_gt      i32 [2048]
//   cand_eq_idx  i32 [264192]
//   cand_eq_ord  i32 [264192]
// Index space: [24]. Params: none.

static inline unsigned tks_f2o_s(unsigned u) {
    unsigned o = (u >= 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (o == 0x7fffffffu) ? 0x80000000u : o;
}

void main(tensor bsc_max, tensor meta, tensor cand_gt, tensor cand_eq_idx, tensor cand_eq_ord)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int K_U = 512;
    const int64 ilanes = (int64)read_lane_id_4b_b();

    int5 mc = {3, 0, 0, 0, 0};
    const int nb_pref = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    mc[0] = 4;
    const int b0_zcap = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    if (nb_pref <= K_U) return;

    mc[0] = 0;
    const int b_star = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    const unsigned thr_eq = (b_star == 0) ? 0u
                          : ((b_star == 2047) ? 0xC7FC0000u
                             : (0xB8000000u + ((unsigned)(b_star - 1) << 17)));
    const unsigned thr_gt = (b_star == 0) ? 0xB8000000u
                          : ((b_star == 2047) ? 0xFFFFFFFFu
                             : (thr_eq + 0x00020000u));
    const int s_thr_eq = (int)(thr_eq ^ 0x80000000u);
    const int s_thr_gt = (int)(thr_gt ^ 0x80000000u);
    const int per = (nb_pref + 23) / 24;

    for (int p = start[0]; p < end[0]; ++p) {
        mc[0] = 8 + p;  const int cgt = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
        mc[0] = 64 + p; const int ceq = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
        if (cgt == 0 && ceq == 0) continue;

        mc[0] = 32 + p; int ogt = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
        mc[0] = 88 + p; int oeq = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));

        const int i0 = p * per;
        int i1 = i0 + per;
        if (i1 > nb_pref) i1 = nb_pref;

        for (int pf = i0; pf < i1 && pf < i0 + 128; pf += 32) {
            int5 pfc = {pf, 0, 0, 0, 0};
            prefetch((__global__ void*)gen_addr(pfc, bsc_max));
        }

        int64 v_gt = 0, v_ei = 0, v_eo = 0;
        int n_gt = 0, n_eq = 0;

#define TKS_PUSH_GT(IDX) do { \
    v_gt = v_i32_sel_eq_i32_b(ilanes, n_gt, (IDX), v_gt); \
    ++n_gt; \
    if (n_gt == 64) { int5 oc_ = {ogt, 0, 0, 0, 0}; v_i32_st_tnsr(oc_, cand_gt, v_gt); ogt += 64; n_gt = 0; } \
} while (0)

#define TKS_PUSH_EQ(IDX, ORD) do { \
    v_ei = v_i32_sel_eq_i32_b(ilanes, n_eq, (IDX), v_ei); \
    v_eo = v_i32_sel_eq_i32_b(ilanes, n_eq, (int)(ORD), v_eo); \
    ++n_eq; \
    if (n_eq == 64) { \
        int5 oc_ = {oeq, 0, 0, 0, 0}; \
        v_i32_st_tnsr(oc_, cand_eq_idx, v_ei); \
        v_i32_st_tnsr(oc_, cand_eq_ord, v_eo); \
        oeq += 64; n_eq = 0; \
    } \
} while (0)

        if (b_star >= 1) {
#define TKS_EMIT_POS(IDX, SVAL) do { \
    if ((SVAL) >= s_thr_eq) { \
        if (b_star < 2047 && (SVAL) >= s_thr_gt) { TKS_PUSH_GT((IDX)); } \
        else { TKS_PUSH_EQ((IDX), (unsigned)(SVAL) ^ 0x80000000u); } \
    } \
} while (0)
            int i = i0;
            #pragma loop_unroll(1)
            for (; i + 8 <= i1; i += 8) {
                if (((i - i0) & 31) == 0 && i + 128 < i1) {
                    int5 pfc = {i + 128, 0, 0, 0, 0};
                    prefetch((__global__ void*)gen_addr(pfc, bsc_max));
                }
                int5 c0 = {i,     0, 0, 0, 0}, c1 = {i + 1, 0, 0, 0, 0};
                int5 c2 = {i + 2, 0, 0, 0, 0}, c3 = {i + 3, 0, 0, 0, 0};
                int5 c4 = {i + 4, 0, 0, 0, 0}, c5 = {i + 5, 0, 0, 0, 0};
                int5 c6 = {i + 6, 0, 0, 0, 0}, c7 = {i + 7, 0, 0, 0, 0};
                const int s0 = s_i32_ld_g((__global__ int*)gen_addr(c0, bsc_max));
                const int s1 = s_i32_ld_g((__global__ int*)gen_addr(c1, bsc_max));
                const int s2 = s_i32_ld_g((__global__ int*)gen_addr(c2, bsc_max));
                const int s3 = s_i32_ld_g((__global__ int*)gen_addr(c3, bsc_max));
                const int s4 = s_i32_ld_g((__global__ int*)gen_addr(c4, bsc_max));
                const int s5 = s_i32_ld_g((__global__ int*)gen_addr(c5, bsc_max));
                const int s6 = s_i32_ld_g((__global__ int*)gen_addr(c6, bsc_max));
                const int s7 = s_i32_ld_g((__global__ int*)gen_addr(c7, bsc_max));
                const int m01 = s0 > s1 ? s0 : s1;
                const int m23 = s2 > s3 ? s2 : s3;
                const int m45 = s4 > s5 ? s4 : s5;
                const int m67 = s6 > s7 ? s6 : s7;
                const int m03 = m01 > m23 ? m01 : m23;
                const int m47 = m45 > m67 ? m45 : m67;
                if ((m03 > m47 ? m03 : m47) < s_thr_eq) continue;
                TKS_EMIT_POS(i,     s0);
                TKS_EMIT_POS(i + 1, s1);
                TKS_EMIT_POS(i + 2, s2);
                TKS_EMIT_POS(i + 3, s3);
                TKS_EMIT_POS(i + 4, s4);
                TKS_EMIT_POS(i + 5, s5);
                TKS_EMIT_POS(i + 6, s6);
                TKS_EMIT_POS(i + 7, s7);
            }
            for (; i < i1; ++i) {
                int5 bc = {i, 0, 0, 0, 0};
                const int sv = s_i32_ld_g((__global__ int*)gen_addr(bc, bsc_max));
                TKS_EMIT_POS(i, sv);
            }
#undef TKS_EMIT_POS
        } else if (b0_zcap != 0) {
            int gt_left = cgt;
            int eq_left = ceq;
            #pragma loop_unroll(1)
            for (int i = i0; i < i1 && (gt_left > 0 || eq_left > 0); ++i) {
                int5 bc = {i, 0, 0, 0, 0};
                const unsigned u = (unsigned)s_i32_ld_g((__global__ int*)gen_addr(bc, bsc_max));
                if (u == 0u) {
                    if (eq_left > 0) { TKS_PUSH_EQ(i, 0x80000000u); --eq_left; }
                } else {
                    const unsigned o = tks_f2o_s(u);
                    if (o >= 0xB8000000u && gt_left > 0) { TKS_PUSH_GT(i); --gt_left; }
                }
            }
        } else {
            #pragma loop_unroll(1)
            for (int i = i0; i < i1; ++i) {
                int5 bc = {i, 0, 0, 0, 0};
                const unsigned o = tks_f2o_s((unsigned)s_i32_ld_g((__global__ int*)gen_addr(bc, bsc_max)));
                if (o >= 0xB8000000u) { TKS_PUSH_GT(i); }
                else                  { TKS_PUSH_EQ(i, o); }
            }
        }
#undef TKS_PUSH_GT
#undef TKS_PUSH_EQ
        if (n_gt > 0) { int5 oc = {ogt, 0, 0, 0, 0}; v_i32_st_tnsr(oc, cand_gt, v_gt); }
        if (n_eq > 0) {
            int5 oc = {oeq, 0, 0, 0, 0};
            v_i32_st_tnsr(oc, cand_eq_idx, v_ei);
            v_i32_st_tnsr(oc, cand_eq_ord, v_eo);
        }
    }
}
