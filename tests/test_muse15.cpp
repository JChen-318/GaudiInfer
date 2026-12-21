// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B parity check, prefill/decode bench & DFlash2-b16 speculative decode bench.
#include "g2e/muse15.hpp"
#include "g2e/muse15_dflash2.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {

using DraftOutput = g2e::Muse15DFlash2::DraftOutput;

struct EnvGuard {
    std::string name;
    std::string old_value;
    bool had_value = false;
    explicit EnvGuard(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had_value = true;
            old_value = v;
        }
    }
    ~EnvGuard() {
        if (had_value) setenv(name.c_str(), old_value.c_str(), 1);
        else unsetenv(name.c_str());
    }
};

bool all_finite(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

int32_t argmax_of(const float* p, size_t n) {
    if (!p || n == 0) return -1;
    int32_t bi = 0;
    float bv = p[0];
    for (size_t i = 1; i < n; ++i) {
        if (p[i] > bv) { bv = p[i]; bi = int32_t(i); }
    }
    return bi;
}

uint32_t round_tb_local(uint32_t n) {
    for (uint32_t b : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
        if (n <= b) return b;
    }
    return 2048u;
}

bool check_draft_valid(const DraftOutput& d, int32_t vocab, const char* tag) {
    bool ok = true;
    for (float s : d.edge_scores) {
        if (!std::isfinite(s)) { ok = false; break; }
    }
    for (int32_t id : d.cand_ids) {
        if (id < 0 || id >= vocab) { ok = false; break; }
    }
    for (int32_t id : d.draft_tokens) {
        if (id < 0 || id >= vocab) { ok = false; break; }
    }
    if (!ok) std::fprintf(stderr, "[%s] FAIL: non-finite edge score or out-of-vocab draft/cand id\n", tag);
    return ok;
}

struct TopkRowVerdict {
    bool ok = true;
    bool fallback = false;
    int32_t full_argmax = -1;
    int32_t cert_argmax = -1;
    int matched_top64 = 0;
    float max_abs_diff = 0.0f;
    float fallback_diff = 0.0f;
};

TopkRowVerdict verify_topk_row(const g2e::Muse15Direct::Topk256Row& tk,
                               const float* full_row, const float* fallback_row,
                               uint32_t V) {
    TopkRowVerdict v;
    if (!std::isfinite(tk.max_bound) || !std::isfinite(tk.row_xsc)) {
        v.ok = false;
        return v;
    }
    // Exact full-row top-64 IDs (descending value, ascending id on ties).
    std::vector<int32_t> ids(static_cast<size_t>(V));
    for (uint32_t i = 0; i < V; ++i) ids[size_t(i)] = int32_t(i);
    auto cmp_full = [&](int32_t a, int32_t b) {
        const float va = full_row[a], vb = full_row[b];
        return va > vb || (va == vb && a < b);
    };
    std::partial_sort(ids.begin(), ids.begin() + 64, ids.end(), cmp_full);
    v.full_argmax = ids[0];
    std::array<int32_t, 64> full_top{};
    for (size_t k = 0; k < 64; ++k) full_top[k] = ids[k];

    // Certificate candidates strictly above max_bound (same filter as build_target_dist_topk64).
    struct Item { float val; int32_t id; };
    std::vector<Item> cand;
    cand.reserve(768);
    for (size_t i = 0; i < 768; ++i) {
        const float val = tk.val[i];
        const int32_t id = tk.idx[i];
        if (val > tk.max_bound && std::isfinite(val) && id >= 0 && uint32_t(id) < V) {
            cand.push_back({val, id});
        }
    }
    auto cmp_item = [](const Item& a, const Item& b) {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::sort(cand.begin(), cand.end(), cmp_item);
    if (!cand.empty()) v.cert_argmax = cand[0].id;

    // Exact fallback row (download_logits_row_rescaled) must match the full-logits row.
    float fdiff = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        const float d = std::fabs(fallback_row[i] - full_row[i]);
        if (d > fdiff) fdiff = d;
    }
    v.fallback_diff = fdiff;
    const bool fb_finite = std::isfinite(fdiff);
    const bool fb_ok = fb_finite && fdiff < 1e-4f;

    if (cand.size() >= 64u) {
        v.fallback = false;
        std::array<int32_t, 64> cert_top{};
        for (size_t k = 0; k < 64; ++k) cert_top[k] = cand[k].id;
        std::array<int32_t, 64> a = full_top, b = cert_top;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        int matched = 0;
        for (size_t k = 0; k < 64; ++k) {
            if (a[k] == b[k]) ++matched;
        }
        v.matched_top64 = matched;
        // Logit agreement per matched top-64 id.
        for (size_t k = 0; k < 64; ++k) {
            const int32_t id = cert_top[k];
            const float d = std::fabs(cand[k].val - full_row[id]);
            if (d > v.max_abs_diff) v.max_abs_diff = d;
        }
        v.ok = (matched == 64) && std::isfinite(v.max_abs_diff) && (v.max_abs_diff < 1e-4f) &&
               (v.cert_argmax == v.full_argmax) && fb_ok;
    } else {
        v.fallback = true;
        v.cert_argmax = argmax_of(fallback_row, V);
        v.matched_top64 = 64;
        v.max_abs_diff = fdiff;
        v.ok = fb_ok && (v.cert_argmax == v.full_argmax);
    }
    return v;
}

bool run_test_oob(g2e::Device& dev, g2e::Stream& st, const g2e::WeightPack& wp) {
    const uint32_t kPrefix = 3000u;
    const uint32_t kChunk = 1080u;
    const uint32_t kTotal = kPrefix + kChunk;  // 4080
    std::vector<int32_t> tokens(static_cast<size_t>(kTotal));
    tokens[0] = 200000;
    for (uint32_t i = 1; i < kTotal; ++i) tokens[size_t(i)] = int32_t(100u + (i % 1000u));

    bool ok = true;
    int32_t ref_argmax = -1;
    uint32_t V = 0;
    {
        // Clean reference: max_context=4096, init_cap=4096; full 4080 tokens in one forward call.
        // Each Muse15/DirectRuntime scope is strictly sequential so only one owns SCAL at a time.
        g2e::Muse15 mref(dev, st, wp, 4096u, 1u, 4096u);
        if (!mref.ready()) {
            std::fprintf(stderr, "[test-oob] FAIL: reference engine not ready\n");
            return false;
        }
        V = mref.config().vocab;
        mref.reset();
        std::vector<float> ref_logits = mref.forward(std::span<const int32_t>(tokens.data(), kTotal), true);
        if (ref_logits.size() != V) {
            std::fprintf(stderr, "[test-oob] FAIL: reference logits size %zu != %u\n", ref_logits.size(), V);
            return false;
        }
        if (!all_finite(ref_logits.data(), ref_logits.size())) {
            std::fprintf(stderr, "[test-oob] FAIL: reference logits not finite\n");
            return false;
        }
        ref_argmax = argmax_of(ref_logits.data(), ref_logits.size());
        std::printf("[test-oob] clean reference: T=%u argmax=%d logits_finite=1\n", kTotal, ref_argmax);
    }

    {
        // Scenario 1: max_context=4096, init_cap=4096.
        // Prefill 3000 then run unaligned 1080-token chunk at off=3000 (Tb=2048 -> padded end 5048 > 4096).
        g2e::Muse15 msmall(dev, st, wp, 4096u, 1u, 4096u);
        if (!msmall.ready()) {
            std::fprintf(stderr, "[test-oob] FAIL: small engine not ready\n");
            return false;
        }
        msmall.reset();
        (void)msmall.forward(std::span<const int32_t>(tokens.data(), kPrefix), false);
        if (msmall.position() != kPrefix) {
            std::fprintf(stderr, "[test-oob] FAIL: small prefix position %u != %u\n", msmall.position(), kPrefix);
            ok = false;
        }
        const uint32_t need_cap = kPrefix + round_tb_local(kChunk);  // 5048
        const uint32_t cap_before = msmall.active_global_cap();
        // simulate server prefill chunk: no ensure_capacity possible when max_context=4096 (would clamp),
        // so this exercises the kernel KV bounds guard around padded rows past active_global_cap.
        std::vector<float> logits = msmall.forward(std::span<const int32_t>(tokens.data() + kPrefix, kChunk), true);
        const bool finite = (logits.size() == V) && all_finite(logits.data(), logits.size());
        const int32_t am = finite ? argmax_of(logits.data(), logits.size()) : -1;
        const bool match = (am == ref_argmax);
        std::printf("[test-oob] max_context=4096 init_cap=4096: off=%u chunk=%u need_cap=%u active_cap=%u "
                    "argmax=%d ref=%d match=%d finite=%d\n",
                    kPrefix, kChunk, need_cap, cap_before, am, ref_argmax, int(match), int(finite));
        if (!finite || !match) ok = false;
    }

    {
        // Scenario 2: max_context=6144 headroom, init_cap=4096; ensure_capacity grows to cover padded tail 5048.
        g2e::Muse15 mhead(dev, st, wp, 6144u, 1u, 4096u);
        if (!mhead.ready()) {
            std::fprintf(stderr, "[test-oob] FAIL: headroom engine not ready\n");
            return false;
        }
        mhead.reset();
        (void)mhead.forward(std::span<const int32_t>(tokens.data(), kPrefix), false);
        if (mhead.position() != kPrefix) {
            std::fprintf(stderr, "[test-oob] FAIL: headroom prefix position %u != %u\n", mhead.position(), kPrefix);
            ok = false;
        }
        const uint32_t need_cap = kPrefix + round_tb_local(kChunk);  // 5048
        mhead.ensure_capacity(need_cap);
        const uint32_t active_cap = mhead.active_global_cap();
        const bool grew = (active_cap >= need_cap && active_cap <= 6144u);
        std::vector<float> logits = mhead.forward(std::span<const int32_t>(tokens.data() + kPrefix, kChunk), true);
        const bool finite = (logits.size() == V) && all_finite(logits.data(), logits.size());
        const int32_t am = finite ? argmax_of(logits.data(), logits.size()) : -1;
        const bool match = (am == ref_argmax);
        std::printf("[test-oob] max_context=6144 init_cap=4096: off=%u chunk=%u need_cap=%u active_cap=%u grew=%d "
                    "argmax=%d ref=%d match=%d finite=%d\n",
                    kPrefix, kChunk, need_cap, active_cap, int(grew), am, ref_argmax, int(match), int(finite));
        if (!grew || !finite || !match) ok = false;
    }
    std::printf("[test-oob] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run_test_bf16_lm_topk(g2e::Muse15& m) {
    auto& direct = m.direct();
    if (direct.has_fp8_lm_head()) {
        std::fprintf(stderr, "[test-bf16-lm-topk] FAIL: expected BF16 lm_head but set_fp8_lm_head was active\n");
        return false;
    }
    const uint32_t V = m.config().vocab;
    bool ok = true;

    // T = 1
    {
        std::array<int32_t, 1> t1{};
        t1[0] = m.config().bos_token_id;
        m.reset();
        g2e::Muse15Direct::Topk256Row tk1{};
        direct.run_forward_topk(std::span<const int32_t>(t1.data(), 1), 0u,
                                m.active_k_addrs(), m.active_v_addrs(),
                                m.active_global_cap(), &tk1);
        std::vector<float> fb1(static_cast<size_t>(V));
        direct.download_logits_row_rescaled(0u, tk1.row_xsc, fb1.data());

        m.reset();
        std::vector<float> full1(static_cast<size_t>(V));
        const int32_t full_am1 = direct.run_forward(std::span<const int32_t>(t1.data(), 1), 0u,
                                                    m.active_k_addrs(), m.active_v_addrs(),
                                                    m.active_global_cap(), true, true, full1.data());
        const bool full_finite = all_finite(full1.data(), full1.size());
        const bool host_am_ok = (full_am1 == argmax_of(full1.data(), full1.size()));
        const TopkRowVerdict r1 = verify_topk_row(tk1, full1.data(), fb1.data(), V);
        std::printf("[test-bf16-lm-topk] T=1: full_finite=%d full_argmax=%d cert_argmax=%d ids=%d/64 "
                    "max_logit_diff=%.2e fb_diff=%.2e fallback=%d ok=%d\n",
                    int(full_finite), r1.full_argmax, r1.cert_argmax, r1.matched_top64,
                    double(r1.max_abs_diff), double(r1.fallback_diff), int(r1.fallback), int(r1.ok));
        if (!full_finite || !host_am_ok || !r1.ok) ok = false;
    }

    // T = 16 (16 rows)
    {
        std::array<int32_t, 16> t16{};
        t16[0] = m.config().bos_token_id;
        for (int i = 1; i < 16; ++i) t16[size_t(i)] = int32_t(100 + i * 17);
        m.reset();
        std::array<g2e::Muse15Direct::Topk256Row, 16> tk16{};
        direct.run_forward_topk(std::span<const int32_t>(t16.data(), 16), 0u,
                                m.active_k_addrs(), m.active_v_addrs(),
                                m.active_global_cap(), tk16.data());
        std::vector<float> fb16(size_t(16) * V);
        for (uint32_t r = 0; r < 16u; ++r) {
            direct.download_logits_row_rescaled(r, tk16[r].row_xsc, fb16.data() + size_t(r) * V);
        }

        m.reset();
        std::vector<float> full16(size_t(16) * V);
        const int32_t full_am16 = direct.run_forward(std::span<const int32_t>(t16.data(), 16), 0u,
                                                     m.active_k_addrs(), m.active_v_addrs(),
                                                     m.active_global_cap(), true, true, full16.data(),
                                                     0ull, 0u, nullptr, true);
        const bool full_finite = all_finite(full16.data(), full16.size());
        const int32_t last_host_am = argmax_of(full16.data() + size_t(15) * V, V);
        const bool full_am_ok = (full_am16 == last_host_am);
        int rows_ok = 0, rows_fallback = 0;
        float worst_diff = 0.0f, worst_fb = 0.0f;
        for (uint32_t r = 0; r < 16u; ++r) {
            const TopkRowVerdict rv = verify_topk_row(tk16[r], full16.data() + size_t(r) * V,
                                                      fb16.data() + size_t(r) * V, V);
            if (rv.ok) ++rows_ok;
            if (rv.fallback) ++rows_fallback;
            if (rv.max_abs_diff > worst_diff) worst_diff = rv.max_abs_diff;
            if (rv.fallback_diff > worst_fb) worst_fb = rv.fallback_diff;
            if (!rv.ok) {
                std::fprintf(stderr,
                             "[test-bf16-lm-topk] FAIL row %u: full_argmax=%d cert_argmax=%d ids=%d/64 "
                             "max_diff=%.2e fb_diff=%.2e fallback=%d\n",
                             r, rv.full_argmax, rv.cert_argmax, rv.matched_top64,
                             double(rv.max_abs_diff), double(rv.fallback_diff), int(rv.fallback));
            }
        }
        std::printf("[test-bf16-lm-topk] T=16: full_finite=%d full_argmax=%d host_argmax_match=%d rows_ok=%d/16 "
                    "fallbacks=%d worst_logit_diff=%.2e worst_fb_diff=%.2e\n",
                    int(full_finite), full_am16, int(full_am_ok), rows_ok, rows_fallback,
                    double(worst_diff), double(worst_fb));
        if (!full_finite || !full_am_ok || rows_ok != 16) ok = false;
    }

    std::printf("[test-bf16-lm-topk] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run_test_df2_swa2048(g2e::Device& dev, g2e::Stream& st, g2e::Muse15& m, g2e::Muse15DFlash2& df2) {
    const auto& cfg = m.config();
    const uint32_t V = cfg.vocab;
    const uint64_t row_bytes = uint64_t(5u) * cfg.hidden * 2ull;
    const uint32_t N = 2060u;
    std::vector<int32_t> tokens(static_cast<size_t>(N));
    tokens[0] = cfg.bos_token_id;
    for (uint32_t i = 1; i < N; ++i) tokens[size_t(i)] = int32_t(100u + (i % 1000u));

    if (df2.vc_enabled()) {
        std::fprintf(stderr, "[test-df2-swa2048] FAIL: requires VC=0 (df2.vc_enabled() is true)\n");
        return false;
    }

    // Pad taps rows to cover the Tb=16 padded tail of the 12-token second chunk in run_forward(2060).
    g2e::DeviceBuffer taps(dev, uint64_t(N + 64u) * row_bytes);
    m.reset();
    (void)m.direct().run_forward(std::span<const int32_t>(tokens.data(), N), 0u,
                                 m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                                 false, true, nullptr, taps.address());
    m.set_position(N);
    const int32_t anchor = tokens[N - 1u];

    auto run_draft = [&](DraftOutput& out, uint32_t pos) {
        df2.reset_slot(0);
        df2.ingest_context(taps.address(), N, 0u);
        out = DraftOutput{};
        df2.draft(anchor, pos, out);
    };
    auto read_row = [&](uint32_t row, g2e::HostBuffer& hb) {
        st.download(taps, uint64_t(row) * row_bytes, hb, 0, row_bytes);
        st.synchronize();
    };
    auto write_row = [&](uint32_t row, g2e::HostBuffer& hb) {
        st.upload(hb, 0, taps, uint64_t(row) * row_bytes, row_bytes);
        st.synchronize();
    };
    auto fill_bf16 = [&](g2e::HostBuffer& hb, uint16_t bf16) {
        auto* p = hb.as<uint16_t>();
        const uint64_t n = row_bytes / 2ull;
        for (uint64_t i = 0; i < n; ++i) p[i] = bf16;
    };
    auto dominates_bit_equal = [](const DraftOutput& a, const DraftOutput& b) {
        return std::memcmp(a.cand_ids.data(), b.cand_ids.data(), sizeof(a.cand_ids)) == 0 &&
               std::memcmp(a.edge_scores.data(), b.edge_scores.data(), sizeof(a.edge_scores)) == 0 &&
               std::memcmp(a.draft_tokens.data(), b.draft_tokens.data(), sizeof(a.draft_tokens)) == 0;
    };

    bool ok = true;
    DraftOutput base{};
    run_draft(base, N);
    if (!check_draft_valid(base, int32_t(V), "test-df2-swa2048/base")) ok = false;
    std::printf("[test-df2-swa2048] baseline pos=%u valid=%d draft0=%d edge0=%.4f\n",
                N, int(ok), base.draft_tokens[0], double(base.edge_scores[0]));

    // (b) Mutate token 0 (already overwritten in ring) and token 12 (oldest ring-resident, age 2048 at pos=2060):
    // both are outside SWA-2048 and must leave cand_ids/edge_scores bit-exact across all 15 steps.
    for (uint32_t row : {0u, 12u}) {
        g2e::HostBuffer orig(dev, row_bytes);
        read_row(row, orig);
        g2e::HostBuffer mut(dev, row_bytes);
        fill_bf16(mut, 0x3f80u);  // BF16 1.0
        write_row(row, mut);
        DraftOutput o{};
        run_draft(o, N);
        const bool valid = check_draft_valid(o, int32_t(V), "test-df2-swa2048/oldmut");
        const bool same = dominates_bit_equal(base, o);
        std::printf("[test-df2-swa2048] mutate old row %u (age>2047): valid=%d bit_exact_cand_edge=%d\n",
                    row, int(valid), int(same));
        if (!valid || !same) ok = false;
        write_row(row, orig);
    }

    // Non-vacuous sensitivity check: mutating the newest token MUST change the draft outputs.
    {
        const uint32_t row = N - 1u;
        g2e::HostBuffer orig(dev, row_bytes);
        read_row(row, orig);
        g2e::HostBuffer mut(dev, row_bytes);
        fill_bf16(mut, 0x3f80u);
        write_row(row, mut);
        DraftOutput o{};
        run_draft(o, N);
        const bool changed = !dominates_bit_equal(base, o);
        std::printf("[test-df2-swa2048] mutate recent row %u: changed=%d\n", row, int(changed));
        if (!changed) ok = false;
        write_row(row, orig);
    }

    std::printf("[test-df2-swa2048] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run_test_sram(g2e::Muse15& m) {
    auto& direct = m.direct();
    auto& rt = direct.runtime();
    const auto& cfg = m.config();
    const uint64_t sram_base = rt.sram_base();
    const uint64_t sram_usable = rt.sram_usable();
    const uint64_t sram_end = sram_base + sram_usable;
    const uint64_t gu_base = direct.gu_sram_base();
    const uint64_t gu_reserved = direct.gu_sram_reserved();
    bool ok = true;

    const bool gu_active = (gu_reserved > 0 || gu_base != 0);
    const bool gu_ok = !gu_active ||
                       ((gu_base >= sram_base) && (gu_base + gu_reserved <= sram_end));
    std::printf("[test-sram] sram_base=0x%llx usable=%llu gu_base=0x%llx gu_reserved=%llu gu_ok=%d\n",
                (unsigned long long)sram_base, (unsigned long long)sram_usable,
                (unsigned long long)gu_base, (unsigned long long)gu_reserved, int(gu_ok));
    if (!gu_ok) {
        std::fprintf(stderr, "[test-sram] FAIL: gu_sram range invariant violated\n");
        ok = false;
    }

    auto al256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    auto check_attn = [&](const char* phase) -> bool {
        const uint32_t Mq = direct.scratch_max_Mq();
        if (Mq == 0u) {
            std::fprintf(stderr, "[test-sram] FAIL: scratch_max_Mq()=0 before layout check (%s)\n", phase);
            return false;
        }
        const uint32_t qt = Mq / cfg.g_ratio();
        if (!direct.attn_in_sram()) {
            std::printf("[test-sram] %s QT=%u Mq=%u attn_in_sram=0 (SRAM attention placement disabled)\n",
                        phase, qt, Mq);
            return true;
        }
        const uint64_t o_sz = al256(2ull * Mq * 128ull * 4ull);
        const uint64_t pv_sz = al256(2ull * Mq * 128ull * 2ull);
        const uint64_t o_acc = direct.o_acc_addr();
        const uint64_t pv0 = direct.pv_addr(0);
        const uint64_t pv1 = direct.pv_addr(1);
        const uint64_t limit = (gu_reserved > 0) ? gu_base : sram_end;
        const uint64_t attn_end = std::max({o_acc + o_sz, pv0 + pv_sz, pv1 + pv_sz});
        const bool pass = (o_acc >= sram_base) && (pv0 >= sram_base) && (pv1 >= sram_base) &&
                          (o_acc < pv0) && (pv0 < pv1) &&
                          (o_acc + o_sz <= pv0) && (pv0 + pv_sz <= pv1) &&
                          (attn_end <= limit);
        std::printf("[test-sram] %s QT=%u Mq=%u attn_in_sram=1 o_acc=0x%llx pv0=0x%llx pv1=0x%llx "
                    "end=0x%llx limit=0x%llx ok=%d\n",
                    phase, qt, Mq, (unsigned long long)o_acc, (unsigned long long)pv0,
                    (unsigned long long)pv1, (unsigned long long)attn_end,
                    (unsigned long long)limit, int(pass));
        if (!pass) std::fprintf(stderr, "[test-sram] FAIL: attention SRAM layout invariant violated (%s)\n", phase);
        return pass;
    };

    if (!check_attn("init")) ok = false;
    std::vector<int32_t> toks(2048u, 100);
    toks[0] = cfg.bos_token_id;
    const std::array<uint32_t, 3> warm_buckets = {2048u, 1024u, 512u};
    uint64_t inval_after_2048 = 0;
    for (size_t wi = 0; wi < warm_buckets.size(); ++wi) {
        const uint32_t wl = warm_buckets[wi];
        m.reset();
        (void)direct.run_forward(std::span<const int32_t>(toks.data(), wl), 0u,
                                 m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                                 false, false, nullptr);
        m.set_position(wl);
        if (wi == 0u) {
            inval_after_2048 = direct.invalidate_buckets_count();
            if (!check_attn("post-T2048")) ok = false;
        }
    }
    const uint64_t inval_after_warm = direct.invalidate_buckets_count();
    const size_t pf_cache = direct.prefill_cache_size();
    const size_t bucket_cache = direct.bucket_cache_size();
    const bool warm_ok = (inval_after_warm == inval_after_2048) && (pf_cache >= 3u);
    std::printf("[test-sram] warm-retention prefill_cache_size=%zu bucket_cache_size=%zu "
                "invalidate_buckets_count=%llu post2048=%llu delta=%llu ok=%d\n",
                pf_cache, bucket_cache, (unsigned long long)inval_after_warm,
                (unsigned long long)inval_after_2048,
                (unsigned long long)(inval_after_warm - inval_after_2048), int(warm_ok));
    if (!warm_ok) {
        std::fprintf(stderr,
                     "[test-sram] FAIL: warm-retention invariant violated "
                     "(expected 0 invalidations after T2048 warmup and prefill_cache_size >= 3)\n");
        ok = false;
    }

    std::printf("[test-sram] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run_test_vc_edge(g2e::Device& dev, g2e::Stream& st, const g2e::WeightPack& wp,
                      const std::string& draft_path, bool one_based) {
    bool ok = true;
    g2e::WeightPack dp(draft_path);
    {
        const auto dup = dp.upload(dev, st);
        std::fprintf(stderr, "[muse15_df2] uploaded draft %.2f GiB in %.1f s\n", dup.gib, dup.seconds);
    }

    auto replay_long = [&](g2e::Muse15& m, g2e::Muse15DFlash2& df2, bool do_realloc,
                           int* cb_calls, uint64_t* cb_k0, uint32_t* cb_cap,
                           DraftOutput& out4200, bool& valid4200) -> bool {
        const auto& cfg = m.config();
        const uint32_t V = cfg.vocab;
        const uint64_t row_bytes = uint64_t(5u) * cfg.hidden * 2ull;
        const uint32_t Nlong = 4200u;
        std::vector<int32_t> long_toks(size_t(Nlong) + 1u);
        long_toks[0] = cfg.bos_token_id;
        for (uint32_t i = 1; i < uint32_t(long_toks.size()); ++i) {
            long_toks[size_t(i)] = int32_t(100u + (i % 1000u));
        }
        const uint32_t kChunk = 512u;
        g2e::DeviceBuffer taps_chunk(dev, uint64_t(kChunk) * row_bytes);
        m.reset();
        df2.reset_slot(0);
        uint32_t cur = 0;
        auto feed_to = [&](uint32_t target) {
            while (cur < target) {
                const uint32_t n = std::min<uint32_t>(kChunk, target - cur);
                const uint32_t need = cur + round_tb_local(n);
                if (need > m.active_global_cap()) {
                    m.set_position(cur);
                    m.ensure_capacity(need);
                }
                (void)m.direct().run_forward(std::span<const int32_t>(long_toks.data() + cur, n), cur,
                                             m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                                             false, false, nullptr, taps_chunk.address());
                df2.ingest_context(taps_chunk.address(), n, cur);
                cur += n;
                m.set_position(cur);
            }
        };
        auto draft_at = [&](uint32_t pos, DraftOutput* out_d) -> bool {
            // Populate target VC query capture with a T=16 verify block at pos (mirrors server verify-16).
            std::array<int32_t, 16> blk{};
            for (uint32_t i = 0; i < 16u; ++i) blk[size_t(i)] = int32_t(100u + ((pos + i) % 1000u));
            const uint32_t vneed = pos + 16u;
            if (vneed > m.active_global_cap()) m.ensure_capacity(vneed);
            (void)m.direct().run_forward(std::span<const int32_t>(blk.data(), 16), pos,
                                         m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                                         false, true, nullptr, taps_chunk.address());
            DraftOutput d{};
            df2.draft(long_toks[pos], pos, d, 0);
            const bool valid = check_draft_valid(d, int32_t(V), "test-vc-edge/long");
            std::printf("[test-vc-edge] pos=%u draft0=%d edge0=%.4f valid=%d active_cap=%u\n",
                        pos, d.draft_tokens[0], double(d.edge_scores[0]), int(valid), m.active_global_cap());
            if (out_d) *out_d = d;
            return valid;
        };

        bool pass = true;
        valid4200 = false;
        for (uint32_t cp : {2500u, 3000u, 3500u, 4000u}) {
            feed_to(cp);
            if (!draft_at(cp, nullptr)) pass = false;
        }
        if (do_realloc) {
            const uint32_t old_cap = m.active_global_cap();
            const int vc_l0 = m.direct().vc_layers()[0];
            const uint64_t old_k0 = (vc_l0 >= 0 && size_t(vc_l0) < m.active_k_addrs().size())
                                        ? m.active_k_addrs()[size_t(vc_l0)] : 0ull;
            const int calls_before = *cb_calls;
            m.set_capacity(8192u);
            const uint32_t new_cap = m.active_global_cap();
            const uint64_t new_k0 = (vc_l0 >= 0 && size_t(vc_l0) < m.active_k_addrs().size())
                                        ? m.active_k_addrs()[size_t(vc_l0)] : 0ull;
            const bool realloc_ok = (old_cap == 4096u) && (new_cap == 8192u) && (new_k0 != old_k0) &&
                                    (*cb_calls == calls_before + 1) && (*cb_cap == 8192u) &&
                                    (*cb_k0 == new_k0);
            std::printf("[test-vc-edge] global KV realloc: layer=%d cap %u->%u k_addr 0x%llx->0x%llx "
                        "cb_calls=%d cb_cap=%u cb_addr_match=%d ok=%d\n",
                        vc_l0, old_cap, new_cap, (unsigned long long)old_k0, (unsigned long long)new_k0,
                        *cb_calls, *cb_cap, int(*cb_k0 == new_k0), int(realloc_ok));
            if (!realloc_ok) pass = false;
        }
        feed_to(4200u);
        valid4200 = draft_at(4200u, &out4200);
        if (!valid4200) pass = false;
        return pass;
    };

    DraftOutput out_realloc{};
    DraftOutput out_fresh{};
    bool valid_realloc = false, valid_fresh = false;

    // (a) Short-context (cpos <= 2048) VC=0 vs VC parity + VC gather-bypass proof.
    // (b) Long-context VC drafts across pos=2500..4200 with global KV realloc set_capacity(4096 -> 8192).
    {
        g2e::Muse15 m(dev, st, wp, 131072u, 1u, 4096u);
        if (!m.ready()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: engine not ready\n");
            return false;
        }
        const auto& cfg = m.config();
        const uint32_t V = cfg.vocab;
        const uint64_t row_bytes = uint64_t(5u) * cfg.hidden * 2ull;
        g2e::Muse15DFlash2 df2(dev, st, m.direct().runtime(), dp,
                               m.embed_addr(), m.lm_head_addr(), one_based, 1u);
        if (!df2.ready()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: drafter not ready\n");
            return false;
        }
        m.set_tap_layers(df2.tap_layers());
        if (df2.vc_enabled()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: expected VC=0 at entry\n");
            return false;
        }

        const uint32_t Nshort = 1024u;
        std::vector<int32_t> short_toks(static_cast<size_t>(Nshort));
        short_toks[0] = cfg.bos_token_id;
        for (uint32_t i = 1; i < Nshort; ++i) short_toks[size_t(i)] = int32_t(100u + (i % 1000u));
        g2e::DeviceBuffer taps_short(dev, uint64_t(Nshort) * row_bytes);
        m.reset();
        (void)m.direct().run_forward(std::span<const int32_t>(short_toks.data(), Nshort), 0u,
                                     m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                                     false, true, nullptr, taps_short.address());
        m.set_position(Nshort);
        const int32_t short_anchor = short_toks[Nshort - 1u];
        df2.reset_slot(0);
        df2.ingest_context(taps_short.address(), Nshort, 0u);
        DraftOutput out_vc0{};
        df2.draft(short_anchor, Nshort, out_vc0);
        if (!check_draft_valid(out_vc0, int32_t(V), "test-vc-edge/vc0")) ok = false;

        m.direct().enable_vc_capture(true);
        if (!m.direct().vc_enabled()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: target enable_vc_capture(true) unavailable\n");
            return false;
        }
        df2.enable_vericompact(8192u, m.active_k_addrs(), m.active_global_cap(),
                               m.direct().vc_q_addr(), m.direct().vc_layers());
        if (!df2.vc_enabled()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: df2 enable_vericompact unavailable\n");
            return false;
        }
        const int vc_l0 = m.direct().vc_layers()[0];
        int cb_calls = 0;
        uint64_t cb_k0 = 0;
        uint32_t cb_cap = 0;
        m.set_on_capacity_change([&](std::span<const uint64_t> k_addrs, uint32_t gcap) {
            if (df2.vc_enabled()) df2.set_vc_kv_ptrs(k_addrs, gcap);
            ++cb_calls;
            cb_cap = gcap;
            if (vc_l0 >= 0 && size_t(vc_l0) < k_addrs.size()) cb_k0 = k_addrs[size_t(vc_l0)];
        });

        df2.reset_slot(0);
        df2.ingest_context(taps_short.address(), Nshort, 0u);
        DraftOutput out_vc{};
        df2.draft(short_anchor, Nshort, out_vc);
        const bool vc_valid = check_draft_valid(out_vc, int32_t(V), "test-vc-edge/vc");
        const bool same_tokens = std::memcmp(out_vc.draft_tokens.data(), out_vc0.draft_tokens.data(),
                                             sizeof(out_vc0.draft_tokens)) == 0;
        const bool same_cands = std::memcmp(out_vc.cand_ids.data(), out_vc0.cand_ids.data(),
                                            sizeof(out_vc0.cand_ids)) == 0;
        float max_edge_diff = 0.0f;
        for (size_t i = 0; i < out_vc.edge_scores.size(); ++i) {
            const float a = out_vc.edge_scores[i];
            const float b = out_vc0.edge_scores[i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                max_edge_diff = std::numeric_limits<float>::quiet_NaN();
                break;
            }
            const float d = std::fabs(a - b);
            if (!std::isfinite(d)) {
                max_edge_diff = std::numeric_limits<float>::quiet_NaN();
                break;
            }
            if (d > max_edge_diff) max_edge_diff = d;
        }
        const bool parity_ok = vc_valid && same_tokens && same_cands && std::isfinite(max_edge_diff) &&
                               max_edge_diff < 1e-4f;
        const uint64_t bypass_calls = df2.vc_bypass_calls();
        const bool bypass_ok = bypass_calls > 0u;
        std::printf("[test-vc-edge] cpos=%u parity vs VC=0: valid=%d draft_tokens_bit_equal=%d "
                    "cand_ids_bit_equal=%d max_edge_diff=%.2e bypass_calls=%llu bypass_ok=%d ok=%d\n",
                    Nshort, int(vc_valid), int(same_tokens), int(same_cands),
                    double(max_edge_diff), (unsigned long long)bypass_calls, int(bypass_ok), int(parity_ok));
        if (!parity_ok) ok = false;
        if (!bypass_ok) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: expected VC gather bypass for cpos <= 2048\n");
            ok = false;
        }

        if (!replay_long(m, df2, true, &cb_calls, &cb_k0, &cb_cap, out_realloc, valid_realloc)) ok = false;
        const bool cb_once = (cb_calls == 1);
        if (!cb_once) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: expected exactly 1 capacity callback, got %d\n", cb_calls);
            ok = false;
        }
    }

    // Fresh init_cap=8192 non-reallocated baseline, constructed strictly after the first engine is destroyed.
    {
        g2e::Muse15 m(dev, st, wp, 131072u, 1u, 8192u);
        if (!m.ready()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: baseline engine not ready\n");
            return false;
        }
        g2e::Muse15DFlash2 df2(dev, st, m.direct().runtime(), dp,
                               m.embed_addr(), m.lm_head_addr(), one_based, 1u);
        if (!df2.ready()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: baseline drafter not ready\n");
            return false;
        }
        m.set_tap_layers(df2.tap_layers());
        m.direct().enable_vc_capture(true);
        if (!m.direct().vc_enabled()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: baseline enable_vc_capture unavailable\n");
            return false;
        }
        df2.enable_vericompact(8192u, m.active_k_addrs(), m.active_global_cap(),
                               m.direct().vc_q_addr(), m.direct().vc_layers());
        if (!df2.vc_enabled()) {
            std::fprintf(stderr, "[test-vc-edge] FAIL: baseline enable_vericompact unavailable\n");
            return false;
        }
        const int vc_l0 = m.direct().vc_layers()[0];
        int cb_calls = 0;
        uint64_t cb_k0 = 0;
        uint32_t cb_cap = 0;
        m.set_on_capacity_change([&](std::span<const uint64_t> k_addrs, uint32_t gcap) {
            if (df2.vc_enabled()) df2.set_vc_kv_ptrs(k_addrs, gcap);
            ++cb_calls;
            cb_cap = gcap;
            if (vc_l0 >= 0 && size_t(vc_l0) < k_addrs.size()) cb_k0 = k_addrs[size_t(vc_l0)];
        });
        const uint32_t base_cap = m.active_global_cap();
        if (!replay_long(m, df2, false, &cb_calls, &cb_k0, &cb_cap, out_fresh, valid_fresh)) ok = false;
        const bool no_realloc = (base_cap == 8192u) && (m.active_global_cap() == 8192u) && (cb_calls == 0);
        std::printf("[test-vc-edge] fresh baseline init_cap=8192: cap=%u->%u capacity_callbacks=%d no_realloc=%d\n",
                    base_cap, m.active_global_cap(), cb_calls, int(no_realloc));
        if (!no_realloc) ok = false;
    }

    float max_edge_diff = 0.0f;
    for (size_t i = 0; i < out_realloc.edge_scores.size(); ++i) {
        const float a = out_realloc.edge_scores[i];
        const float b = out_fresh.edge_scores[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            max_edge_diff = std::numeric_limits<float>::quiet_NaN();
            break;
        }
        const float d = std::fabs(a - b);
        if (!std::isfinite(d)) {
            max_edge_diff = std::numeric_limits<float>::quiet_NaN();
            break;
        }
        if (d > max_edge_diff) max_edge_diff = d;
    }
    const bool same_tokens = std::memcmp(out_realloc.draft_tokens.data(), out_fresh.draft_tokens.data(),
                                         sizeof(out_realloc.draft_tokens)) == 0;
    const bool same_cands = std::memcmp(out_realloc.cand_ids.data(), out_fresh.cand_ids.data(),
                                        sizeof(out_realloc.cand_ids)) == 0;
    const bool parity_ok = valid_realloc && valid_fresh && same_tokens && same_cands &&
                           std::isfinite(max_edge_diff) && max_edge_diff < 1e-4f;
    std::printf("[test-vc-edge] pos=4200 realloc vs fresh(init_cap=8192): valid=%d/%d "
                "draft_tokens_bit_equal=%d cand_ids_bit_equal=%d max_edge_diff=%.2e ok=%d\n",
                int(valid_realloc), int(valid_fresh), int(same_tokens), int(same_cands),
                double(max_edge_diff), int(parity_ok));
    if (!parity_ok) ok = false;

    std::printf("[test-vc-edge] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int run_step_fp8_test(g2e::Device& dev, g2e::Stream& st, const g2e::WeightPack& wp) {
    EnvGuard step_env_guard("G2E_M15_STEP");
    uint32_t V = 0;
    std::array<int32_t, 3> argmaxes[2]{};
    std::vector<float> logits[2][3];
    uint64_t step_calls[2] = {0, 0};
    for (int phase = 0; phase < 2; ++phase) {
        setenv("G2E_M15_STEP", phase == 0 ? "0" : "1", 1);
        g2e::Muse15 m(dev, st, wp, 4096u, 1u, 4096u);
        if (!m.ready()) {
            std::fprintf(stderr, "[test-step-fp8] FAIL: engine not ready (phase=%d)\n", phase);
            return 1;
        }
        if (!m.direct().fp8_kv()) {
            std::fprintf(stderr, "[test-step-fp8] FAIL: fp8_kv() inactive (phase=%d)\n", phase);
            return 1;
        }
        const bool expect_step = (phase == 1);
        if (m.direct().force_step_path() != expect_step) {
            std::fprintf(stderr, "[test-step-fp8] FAIL: force_step_path()=%d expected=%d (phase=%d)\n",
                         int(m.direct().force_step_path()), int(expect_step), phase);
            return 1;
        }
        m.direct().reset_step_path_calls();
        if (phase == 0) V = m.config().vocab;
        for (int c = 0; c < 3; ++c) logits[phase][c].resize(size_t(V));

        std::array<int32_t, 8> p8{};
        p8[0] = m.config().bos_token_id;
        for (int i = 1; i < 8; ++i) p8[size_t(i)] = int32_t(100 + i * 7);
        m.reset();
        argmaxes[phase][0] = m.direct().run_forward(std::span<const int32_t>(p8.data(), 8), 0u,
                                                    m.active_k_addrs(), m.active_v_addrs(),
                                                    m.active_global_cap(), true, true, logits[phase][0].data());
        const int32_t tok1 = 100 + 77;
        argmaxes[phase][1] = m.direct().run_forward(std::span<const int32_t>(&tok1, 1), 8u,
                                                    m.active_k_addrs(), m.active_v_addrs(),
                                                    m.active_global_cap(), true, true, logits[phase][1].data());
        m.reset();
        std::array<int32_t, 16> p16{};
        p16[0] = m.config().bos_token_id;
        for (int i = 1; i < 16; ++i) p16[size_t(i)] = int32_t(100 + i * 13);
        argmaxes[phase][2] = m.direct().run_forward(std::span<const int32_t>(p16.data(), 16), 0u,
                                                    m.active_k_addrs(), m.active_v_addrs(),
                                                    m.active_global_cap(), true, true, logits[phase][2].data());

        const uint64_t expected_calls = (phase == 1) ? 3ull : 0ull;
        step_calls[phase] = m.direct().step_path_calls();
        if (step_calls[phase] != expected_calls) {
            std::fprintf(stderr, "[test-step-fp8] FAIL: phase %d step_path_calls()=%llu expected=%llu\n",
                         phase, (unsigned long long)step_calls[phase],
                         (unsigned long long)expected_calls);
            return 1;
        }
        for (int c = 0; c < 3; ++c) {
            if (!all_finite(logits[phase][c].data(), logits[phase][c].size())) {
                std::fprintf(stderr, "[test-step-fp8] FAIL: non-finite logits in phase %d case %d\n", phase, c);
                return 1;
            }
            const int32_t host_am = argmax_of(logits[phase][c].data(), V);
            if (host_am != argmaxes[phase][size_t(c)]) {
                std::fprintf(stderr, "[test-step-fp8] FAIL: phase %d case %d argmax returned=%d host=%d\n",
                             phase, c, argmaxes[phase][size_t(c)], host_am);
                return 1;
            }
        }
    }

    const char* names[3] = {"T=8_prefill", "T=1_decode", "T=16_verify"};
    bool ok = true;
    for (int c = 0; c < 3; ++c) {
        float max_d = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            const float diff = logits[1][c][size_t(i)] - logits[0][c][size_t(i)];
            if (!std::isfinite(diff)) {
                max_d = std::numeric_limits<float>::quiet_NaN();
                break;
            }
            const float d = std::fabs(diff);
            if (d > max_d) max_d = d;
        }
        const bool am_ok = (argmaxes[1][size_t(c)] == argmaxes[0][size_t(c)]);
        const bool diff_ok = std::isfinite(max_d) && max_d < 1e-4f;
        std::printf("[test-step-fp8] %s (G2E_M15_STEP=1 vs fast): argmax=%d ref=%d match=%d "
                    "max_abs_logit_diff=%.2e\n",
                    names[c], argmaxes[1][size_t(c)], argmaxes[0][size_t(c)], int(am_ok), double(max_d));
        if (!am_ok || !diff_ok) ok = false;
    }
    std::printf("[test-step-fp8] phase0_step_calls=%llu phase1_step_calls=%llu\n",
                (unsigned long long)step_calls[0], (unsigned long long)step_calls[1]);
    std::printf("[test-step-fp8] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// T=1 decode vs T=16 verify row0 parity (both at pos0=64 and past the SWA-2048 window at pos0=2100).
bool run_test_t1_t16_parity(g2e::Muse15& m) {
    const auto& cfg = m.config();
    const uint32_t V = cfg.vocab;
    bool ok = true;
    for (uint32_t pos0 : {64u, 2100u}) {
        std::vector<int32_t> ctx(static_cast<size_t>(pos0) + 1u);
        ctx[0] = cfg.bos_token_id;
        for (uint32_t i = 1; i < ctx.size(); ++i) ctx[size_t(i)] = int32_t(100 + (int(i) * 37) % 900);
        const int32_t tok = ctx.back();
        std::array<int32_t, 16> blk{};
        blk[0] = tok;
        for (int i = 1; i < 16; ++i) blk[size_t(i)] = int32_t(100 + (i * 53) % 900);
        auto prep = [&]() {
            m.reset();
            (void)m.forward(std::span<const int32_t>(ctx.data(), pos0), false);
        };
        std::vector<float> lg1(V);
        std::vector<float> lg16(static_cast<size_t>(16) * V);
        std::array<int32_t, 16> am16{};
        prep();
        const int32_t am1 = m.direct().run_forward(std::span<const int32_t>(&tok, 1), pos0,
                                                   m.active_k_addrs(), m.active_v_addrs(),
                                                   m.active_global_cap(), true, true, lg1.data());
        prep();
        (void)m.direct().run_forward(std::span<const int32_t>(blk.data(), 16), pos0,
                                     m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                                     true, true, lg16.data(), 0ull, 0u, am16.data(), true);
        double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0, mx = 0.0;
        bool finite = true;
        int32_t a1 = 0, a16 = 0;
        for (uint32_t i = 0; i < V; ++i) {
            const float x = lg1[i];
            const float y = lg16[i];  // row0 of [Tb][V] host layout
            if (!std::isfinite(x) || !std::isfinite(y)) { finite = false; break; }
            const double d = std::fabs(double(x) - double(y));
            if (d > mx) mx = d;
            d2 += d * d;
            na += double(x) * x;
            nb += double(y) * y;
            dot += double(x) * y;
            if (x > lg1[size_t(a1)]) a1 = int32_t(i);
            if (y > lg16[size_t(a16)]) a16 = int32_t(i);
        }
        const double rel = finite ? std::sqrt(d2) / std::max(std::sqrt(na), 1e-30) : double(NAN);
        const double cos = finite ? dot / (std::sqrt(na) * std::max(std::sqrt(nb), 1e-30)) : double(NAN);
        const bool am_ok = finite && (a1 == a16) && (am1 == a1);
        const bool pass = finite && am_ok && std::isfinite(rel) && rel < 1e-3;
        std::printf("[test-t1-t16-parity] pos=%u fp8_kv=%d rel_l2=%.6g max_abs=%.6g cos=%.9f "
                    "argmax_t1=%d argmax_t16_row0=%d match=%d ok=%d\n",
                    pos0, int(m.direct().fp8_kv()), rel, mx, cos, a1, a16, int(a1 == a16), int(pass));
        if (!pass) ok = false;
    }
    std::printf("[test-t1-t16-parity] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <muse15.g2w> [--ref ref.json] [--bench] [--decode N] [--prefill N] "
            "[--draft df2.g2w] [--one-based-taps 0|1] [--spec-steps N] "
            "[--test-oob] [--test-sram] [--test-bf16-lm-topk] [--test-df2-swa2048] "
            "[--test-vc-edge] [--test-step-fp8] [--test-t1-t16-parity]\n",
            argv[0]);
        return 2;
    }
    std::string pack_path = argv[1];
    std::string ref_path, draft_path;
    bool do_bench = false;
    int decode_n = 32, prefill_n = 0, one_based = 0, spec_steps = 64;
    bool do_test_oob = false, do_test_bf16_lm_topk = false;
    bool do_test_df2_swa2048 = false, do_test_vc_edge = false, do_test_step_fp8 = false;
    bool do_test_t1_t16_parity = false;
    bool do_test_sram = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--bench") do_bench = true;
        else if (a == "--decode" && i + 1 < argc) decode_n = std::atoi(argv[++i]);
        else if (a == "--prefill" && i + 1 < argc) prefill_n = std::atoi(argv[++i]);
        else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
        else if (a == "--one-based-taps" && i + 1 < argc) one_based = std::atoi(argv[++i]);
        else if (a == "--spec-steps" && i + 1 < argc) spec_steps = std::atoi(argv[++i]);
        else if (a == "--test-oob") do_test_oob = true;
        else if (a == "--test-sram") do_test_sram = true;
        else if (a == "--test-bf16-lm-topk") do_test_bf16_lm_topk = true;
        else if (a == "--test-df2-swa2048") do_test_df2_swa2048 = true;
        else if (a == "--test-vc-edge") do_test_vc_edge = true;
        else if (a == "--test-step-fp8") do_test_step_fp8 = true;
        else if (a == "--test-t1-t16-parity") do_test_t1_t16_parity = true;
    }
    if ((do_test_df2_swa2048 || do_test_vc_edge) && draft_path.empty()) {
        std::fprintf(stderr, "[muse15] --test-df2-swa2048 and --test-vc-edge require --draft <df2.g2w>\n");
        return 2;
    }

    int test_rc = 0;
    g2e::DirectRuntime::ensure_scal_config();
    g2e::WeightPack wp(pack_path);
    g2e::Device dev;
    g2e::Stream st(dev);
    const auto up = wp.upload(dev, st);
    std::fprintf(stderr, "[muse15] uploaded target %.2f GiB in %.1f s\n", up.gib, up.seconds);

    if (do_test_step_fp8) {
        if (run_step_fp8_test(dev, st, wp) != 0) test_rc = 1;
        const bool any_other = !ref_path.empty() || prefill_n > 0 || do_bench || !draft_path.empty() ||
                               do_test_oob || do_test_bf16_lm_topk || do_test_df2_swa2048 ||
                               do_test_vc_edge || do_test_sram || do_test_t1_t16_parity;
        if (!any_other) return test_rc;
    }

    if (do_test_oob) {
        if (!run_test_oob(dev, st, wp)) test_rc = 1;
    }
    if (do_test_vc_edge) {
        if (!run_test_vc_edge(dev, st, wp, draft_path, one_based != 0)) test_rc = 1;
    }
    const bool want_legacy_spec_bench = !draft_path.empty() && !do_test_df2_swa2048 && !do_test_vc_edge;
    const bool need_main = !ref_path.empty() || prefill_n > 0 || do_bench ||
                           do_test_bf16_lm_topk || do_test_sram || do_test_df2_swa2048 ||
                           do_test_t1_t16_parity || want_legacy_spec_bench;
    if (!need_main) return test_rc;

    g2e::Muse15 m(dev, st, wp, 131072u, 1u, 4096u);
    if (!m.ready()) {
        std::fprintf(stderr, "[muse15] engine not ready!\n");
        return 1;
    }

    if (do_test_sram) {
        if (!run_test_sram(m)) test_rc = 1;
    }
    if (do_test_bf16_lm_topk) {
        if (!run_test_bf16_lm_topk(m)) test_rc = 1;
    }
    if (do_test_t1_t16_parity) {
        if (!run_test_t1_t16_parity(m)) test_rc = 1;
    }

    if (!ref_path.empty()) {
        std::ifstream f(ref_path);
        const auto j = nlohmann::json::parse(f);
        std::vector<int32_t> toks = j["tokens"].get<std::vector<int32_t>>();
        const int ref_top1 = j["top1_id"].get<int>();
        const auto ref_ids = j["top16_ids"].get<std::vector<int>>();
        const auto ref_vals = j["top16_vals"].get<std::vector<float>>();

        m.reset();
        auto logits = m.forward(toks, true);
        int bi = 0;
        float bv = logits[0];
        for (size_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > bv) { bv = logits[i]; bi = int(i); }
        }
        float max_d = 0.0f;
        for (size_t k = 0; k < ref_ids.size(); ++k) {
            float d = std::fabs(logits[size_t(ref_ids[k])] - ref_vals[k]);
            max_d = std::max(max_d, d);
            std::printf("  [%2zu] id=%6d ref=%8.4f got=%8.4f diff=%+8.4f\n",
                        k, ref_ids[k], ref_vals[k], logits[size_t(ref_ids[k])],
                        logits[size_t(ref_ids[k])] - ref_vals[k]);
        }
        std::printf("PARITY: ref_top1=%d (%.4f) got_top1=%d (%.4f) match=%s max_top16_err=%.4f\n",
                    ref_top1, ref_vals[0], bi, bv, (bi == ref_top1 ? "YES" : "NO"), max_d);
        if (bi != ref_top1) return 1;
        // Quick greedy generation sanity on the Fibonacci prompt
        std::vector<int32_t> gen = toks;
        gen.push_back(bi);
        int32_t nt = bi;
        for (int s = 0; s < 30; ++s) {
            nt = m.forward_argmax(std::span<const int32_t>(&nt, 1));
            gen.push_back(nt);
        }
        std::printf("GEN_IDS:");
        for (size_t i = toks.size(); i < gen.size(); ++i) std::printf(" %d", gen[i]);
        std::printf("\n");
    }

    if (prefill_n > 0) {
        std::vector<int32_t> prompt(static_cast<size_t>(prefill_n));
        prompt[0] = 200000;
        for (int i = 1; i < prefill_n; ++i) prompt[size_t(i)] = 100 + (i % 1000);
        // Warmup once so CachedPrefill measures steady-state execution rather than one-time plan prepare()
        m.reset();
        (void)m.forward_argmax(prompt);
        m.reset();
        const auto t0 = std::chrono::steady_clock::now();
        int32_t tok = m.forward_argmax(prompt);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("BENCH prefill T=%d (warm): %.2f ms (%.1f tok/s), next_tok=%d\n",
                    prefill_n, ms, 1000.0 * prefill_n / ms, tok);
    }

    if (do_bench) {
        std::vector<int32_t> prompt = {200000, 100, 200, 300, 400, 500, 600, 700};
        m.reset();
        int32_t tok = m.forward_argmax(prompt);
        for (int i = 0; i < 4; ++i) tok = m.forward_argmax(std::span<const int32_t>(&tok, 1));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < decode_n; ++i) tok = m.forward_argmax(std::span<const int32_t>(&tok, 1));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("BENCH T=1 decode: %.2f ms/tok (%.1f tok/s), last_tok=%d\n",
                    ms / decode_n, 1000.0 * decode_n / ms, tok);
    }

    if (!draft_path.empty() && (do_test_df2_swa2048 || want_legacy_spec_bench)) {
        g2e::WeightPack dp(draft_path);
        const auto dup = dp.upload(dev, st);
        std::fprintf(stderr, "[muse15_df2] uploaded draft %.2f GiB in %.1f s\n", dup.gib, dup.seconds);
        g2e::Muse15DFlash2 df2(dev, st, m.direct().runtime(), dp,
                               m.embed_addr(), m.lm_head_addr(), one_based != 0, 1u);
        if (!df2.ready()) {
            std::fprintf(stderr, "[muse15_df2] drafter not ready!\n");
            return 1;
        }
        m.set_tap_layers(df2.tap_layers());

        if (do_test_df2_swa2048) {
            if (!run_test_df2_swa2048(dev, st, m, df2)) test_rc = 1;
        }
        // Keep legacy `--draft` benchmarking backward-compatible when no targeted draft test flag is set.
        if (want_legacy_spec_bench) {
            std::vector<int32_t> prompt = {200000, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500};
            const uint32_t H5 = 5u * m.config().hidden;
            g2e::DeviceBuffer taps_buf(dev, uint64_t(std::max<size_t>(prompt.size(), 16u)) * H5 * 2ull);

            // Warmup 1 full draft+verify+ingest round so timings reflect true steady-state
            {
                m.reset();
                df2.reset_slot(0);
                int32_t wa = m.direct().run_forward(prompt, 0, m.active_k_addrs(), m.active_v_addrs(),
                                                    m.active_global_cap(), false, true, nullptr, taps_buf.address());
                df2.ingest_context(taps_buf.address(), uint32_t(prompt.size()), 0);
                g2e::Muse15DFlash2::DraftOutput wd;
                df2.draft(wa, uint32_t(prompt.size()), wd);
                std::array<int32_t, 16> wb{}; wb[0] = wa;
                for (int k = 0; k < 15; ++k) wb[size_t(k + 1)] = wd.draft_tokens[size_t(k)];
                std::array<int32_t, 16> wam{};
                m.direct().run_forward(wb, uint32_t(prompt.size()), m.active_k_addrs(), m.active_v_addrs(),
                                       m.active_global_cap(), false, true, nullptr, taps_buf.address(), 0, wam.data());
                df2.ingest_context(taps_buf.address(), 16u, uint32_t(prompt.size()));
            }

            m.reset();
            df2.reset_slot(0);
            m.ensure_capacity(uint32_t(prompt.size()) + uint32_t(spec_steps) * 16u + 64u);
            int32_t anchor = m.direct().run_forward(prompt, 0, m.active_k_addrs(), m.active_v_addrs(),
                                                    m.active_global_cap(), false, true, nullptr, taps_buf.address());
            m.set_position(uint32_t(prompt.size()));
            df2.ingest_context(taps_buf.address(), uint32_t(prompt.size()), 0);

            uint32_t produced = 0, accepted_tot = 0, rounds = 0;
            double draft_ms_tot = 0.0, verify_ms_tot = 0.0, ingest_ms_tot = 0.0;
            const auto t0 = std::chrono::steady_clock::now();
            while (int(produced) < spec_steps) {
                const uint32_t pos = m.position();
                g2e::Muse15DFlash2::DraftOutput dout;
                df2.draft(anchor, pos, dout);
                draft_ms_tot += dout.ms;

                std::array<int32_t, 16> blk{};
                blk[0] = anchor;
                for (int k = 0; k < 15; ++k) blk[size_t(k + 1)] = dout.draft_tokens[size_t(k)];

                std::array<int32_t, 16> argmax_all{};
                const auto tv0 = std::chrono::steady_clock::now();
                m.direct().run_forward(blk, pos, m.active_k_addrs(), m.active_v_addrs(),
                                       m.active_global_cap(), false, true, nullptr,
                                       taps_buf.address(), 0, argmax_all.data());
                verify_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

                uint32_t acc = 0;
                while (acc < 15u && argmax_all[acc] == blk[acc + 1u]) ++acc;
                const int32_t next_tok = argmax_all[acc];
                const uint32_t step_toks = acc + 1u;

                const auto ti0 = std::chrono::steady_clock::now();
                df2.ingest_context(taps_buf.address(), step_toks, pos);
                ingest_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                m.set_position(pos + step_toks);
                anchor = next_tok;
                accepted_tot += acc;
                produced += step_toks;
                ++rounds;
            }
            const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("SPEC DFlash2-b16 (one_based=%d, warm): %u toks in %u rounds (avg_acc=%.2f, tok/round=%.2f) | "
                        "draft=%.2f ms/rnd verify=%.2f ms/rnd ingest=%.2f ms/rnd total=%.1f tok/s\n",
                        one_based, produced, rounds, double(accepted_tot) / rounds, double(produced) / rounds,
                        draft_ms_tot / rounds, verify_ms_tot / rounds, ingest_ms_tot / rounds, 1000.0 * produced / tot_ms);
        }
    }
    return test_rc;
}
