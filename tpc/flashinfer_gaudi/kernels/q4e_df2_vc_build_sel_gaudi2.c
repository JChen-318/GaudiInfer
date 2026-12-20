// SPDX-License-Identifier: Apache-2.0
// Qwen4Exp / Qwen4Moe DFlash2 VeriCompact: build sorted sel_pos[2048] directly from target's native QSA top-512 blocks.
// Zero extra matmuls, zero extra softmax, 4-token granularity!
// Tensors (dim 0 fastest):
//   qsa_topb i32 [512]   (from target QSA indexer: 4-token block indices)
//   sel_pos  i32 [2048]
// Index space: [1].
// Params: ctx_pos, mode (0=pure QSA-2048, 1=hybrid sink+dist+local), sink, dist, local, use_topb.
#include "norm_math_gaudi2.h"

__local__ int q4vc_blk[512];
__local__ int q4vc_pick[512];

static void q4vc_shell_sort(int n)
{
    for (int gap = n >> 1; gap > 0; gap >>= 1) {
        for (int i = gap; i < n; ++i) {
            const int key = q4vc_pick[i];
            int j = i;
            while (j >= gap && q4vc_pick[j - gap] > key) {
                q4vc_pick[j] = q4vc_pick[j - gap];
                j -= gap;
            }
            q4vc_pick[j] = key;
        }
    }
}

static int q4vc_contains(int n, int val)
{
    // Binary search on sorted q4vc_pick[0..n-1]
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        const int mv = q4vc_pick[mid];
        if (mv == val) return 1;
        if (mv < val) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

void main(tensor qsa_topb, tensor sel_pos,
          int ctx_pos, int mode, int sink, int dist, int local, int use_topb)
{
    const int5 start = get_index_space_offset();
    if (start[0] != 0) return;

    if (ctx_pos <= 2048 || use_topb == 0) {
        const int base = (ctx_pos > 2048) ? (ctx_pos - 2048) : 0;
        const int n = (ctx_pos > 2048) ? 2048 : ctx_pos;
        for (int i = 0; i < n; ++i) {
            int5 oc = {i, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), base + i);
        }
        cache_flush();
        return;
    }

    const int max_blk = ctx_pos >> 2;  // complete 4-token blocks strictly < ctx_pos

    // 1. Load & bounds-filter target QSA top-512 block indices, sort + dedup
    int nb = 0;
    for (int i = 0; i < 512; ++i) {
        int5 ic = {i, 0, 0, 0, 0};
        const int b = s_i32_ld_g((__global__ int*)gen_addr(ic, qsa_topb));
        if (b >= 0 && b < max_blk) {
            q4vc_pick[nb++] = b;
        }
    }
    q4vc_shell_sort(nb);
    int nu = 0;
    for (int i = 0; i < nb; ++i) {
        if (nu == 0 || q4vc_pick[i] != q4vc_pick[nu - 1]) {
            q4vc_blk[nu++] = q4vc_pick[i];
        }
    }

    if (mode == 0) {
        // Mode 0: Pure QSA-2048 — up to 512 unique 4-token blocks (backfill from recent tail if < 512)
        int np = (nu > 512) ? 512 : nu;
        for (int i = 0; i < np; ++i) q4vc_pick[i] = q4vc_blk[i];
        if (np < 512) {
            const int n_pre = np;
            for (int b = max_blk - 1; b >= 0 && np < 512; --b) {
                if (!q4vc_contains(n_pre, b)) q4vc_pick[np++] = b;
            }
            q4vc_shell_sort(np);
        }
        int w = 0;
        for (int i = 0; i < np && w < 2048; ++i) {
            const int base = q4vc_pick[i] << 2;
            for (int r = 0; r < 4 && w < 2048; ++r) {
                int5 oc = {w++, 0, 0, 0, 0};
                s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), base + r);
            }
        }
        // Defensive pad if somehow < 2048
        while (w < 2048) {
            int5 oc = {w++, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), ctx_pos - 1);
        }
        cache_flush();
        return;
    }

    // Mode 1: Hybrid VeriCompact — sink + strided-QSA distant blocks + local
    const int b_lo = sink >> 2;
    const int loc_base = ctx_pos - local;
    const int b_hi = loc_base >> 2;
    const int n_need = dist >> 2;

    int nd = 0;
    for (int i = 0; i < nu; ++i) {
        const int b = q4vc_blk[i];
        if (b >= b_lo && b < b_hi) q4vc_blk[nd++] = b;
    }

    int np = 0;
    if (nd > n_need) {
        // Uniformly subsample sorted distant blocks to avoid start-of-prompt positional bias
        for (int k = 0; k < n_need; ++k) {
            const int idx = (k * nd) / n_need;
            q4vc_pick[np++] = q4vc_blk[idx];
        }
    } else {
        for (int i = 0; i < nd; ++i) q4vc_pick[np++] = q4vc_blk[i];
        const int n_pre = np;
        for (int b = b_hi - 1; b >= b_lo && np < n_need; --b) {
            if (!q4vc_contains(n_pre, b)) q4vc_pick[np++] = b;
        }
        q4vc_shell_sort(np);
    }

    int w = 0;
    for (int i = 0; i < sink && w < 2048; ++i) {
        int5 oc = {w++, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), i);
    }
    for (int k = 0; k < np && w < 2048; ++k) {
        const int base = q4vc_pick[k] << 2;
        for (int r = 0; r < 4 && w < 2048; ++r) {
            int5 oc = {w++, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), base + r);
        }
    }
    for (int i = 0; i < local && w < 2048; ++i) {
        int5 oc = {w++, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(oc, sel_pos), loc_base + i);
    }
    cache_flush();
}
