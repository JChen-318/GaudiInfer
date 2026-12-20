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
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <muse15.g2w> [--ref ref.json] [--bench] [--decode N] [--prefill N] "
            "[--draft df2.g2w] [--one-based-taps 0|1] [--spec-steps N]\n", argv[0]);
        return 2;
    }
    std::string pack_path = argv[1];
    std::string ref_path, draft_path;
    bool do_bench = false;
    int decode_n = 32, prefill_n = 0, one_based = 1, spec_steps = 64;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--bench") do_bench = true;
        else if (a == "--decode" && i + 1 < argc) decode_n = std::atoi(argv[++i]);
        else if (a == "--prefill" && i + 1 < argc) prefill_n = std::atoi(argv[++i]);
        else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
        else if (a == "--one-based-taps" && i + 1 < argc) one_based = std::atoi(argv[++i]);
        else if (a == "--spec-steps" && i + 1 < argc) spec_steps = std::atoi(argv[++i]);
    }

    g2e::DirectRuntime::ensure_scal_config();
    g2e::WeightPack wp(pack_path);
    g2e::Device dev;
    g2e::Stream st(dev);
    const auto up = wp.upload(dev, st);
    std::fprintf(stderr, "[muse15] uploaded target %.2f GiB in %.1f s\n", up.gib, up.seconds);

    g2e::Muse15 m(dev, st, wp, 131072u, 1u, 4096u);
    if (!m.ready()) {
        std::fprintf(stderr, "[muse15] engine not ready!\n");
        return 1;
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

    if (!draft_path.empty()) {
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
    return 0;
}
