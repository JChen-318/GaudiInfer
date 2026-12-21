// Deterministic + Monte Carlo statistical unit tests for isolated Muse speculative verification.
// CPU-only. Links g2e_server_frontend for build_target_dist / draw_dist / fast_max_and_argmax.
#include "server/muse_verify.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace g2e;
using namespace g2e::server;

namespace {

int g_failures = 0;

void fail_case(const char* name) {
    ++g_failures;
    std::printf("FAIL %s\n", name);
}

double tv_distance(const std::vector<uint64_t>& counts, uint64_t total,
                   const std::vector<double>& ref) {
    double sum = 0.0;
    for (size_t i = 0; i < counts.size(); ++i) {
        const double emp = (total > 0) ? double(counts[i]) / double(total) : 0.0;
        sum += std::fabs(emp - ref[i]);
    }
    return 0.5 * sum;
}

std::vector<double> ref_probs(size_t V, const std::vector<std::pair<int32_t, double>>& dist) {
    std::vector<double> out(V, 0.0);
    for (const auto& e : dist) {
        if (e.first >= 0 && size_t(e.first) < V) out[size_t(e.first)] += e.second;
    }
    return out;
}

// Duck-typed row matching MuseDirect::MuseTop64Row for isolated CPU tests.
struct TestTop64Row {
    std::array<int32_t, 64> ids{};
    std::array<float, 64> logits{};
    uint32_t count = 0;
    float max_bound = -std::numeric_limits<float>::infinity();
    float max_scaled = 0.0f;
    float sum_exp = 0.0f;
    bool valid = false;
};

TestTop64Row make_top64_row(const std::vector<float>& lg, float temp, bool valid = true) {
    const size_t V = lg.size();
    std::vector<std::pair<float, int32_t>> all;
    all.reserve(V);
    for (size_t i = 0; i < V; ++i) all.push_back({lg[i], int32_t(i)});
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    TestTop64Row row;
    row.valid = valid;
    row.count = uint32_t(std::min<size_t>(64, V));
    for (uint32_t i = 0; i < row.count; ++i) {
        row.logits[i] = all[i].first;
        row.ids[i] = all[i].second;
    }
    row.max_bound = (V > row.count) ? all[row.count].first
                                    : -std::numeric_limits<float>::infinity();
    row.max_scaled = float(double(all[0].first) / double(temp));
    double sum_exp = 0.0;
    for (size_t i = 0; i < V; ++i)
        sum_exp += std::exp(double(lg[i]) / double(temp) - double(row.max_scaled));
    row.sum_exp = float(sum_exp);
    return row;
}

// ---------------------------------------------------------------------------
// 1) Greedy exactness for count {1,4,16} x accepted-length {1,2,7,15,16}.
// ---------------------------------------------------------------------------
bool test_greedy_exactness() {
    const uint32_t counts[] = {1, 4, 16};
    const uint32_t accs[] = {1, 2, 7, 15, 16};
    bool ok = true;
    int cases = 0;
    for (uint32_t cnt : counts) {
        for (uint32_t acc_req : accs) {
            const uint32_t acc = std::min(acc_req, cnt);
            MuseDraftBlock blk;
            blk.count = cnt;
            blk.has_proposal_q = false;
            for (uint32_t i = 0; i < cnt; ++i) blk.tokens[i] = int32_t(100 + 7 * i);

            std::array<int32_t, MuseDraftBlock::kMaxBlock> argmax{};
            std::vector<int32_t> exp_acc;
            std::vector<int32_t> exp_emit;
            exp_acc.push_back(blk.tokens[0]);
            for (uint32_t k = 0; k < cnt; ++k) {
                if (acc < cnt && k + 1 == acc) {
                    const int32_t wrong = blk.tokens[k + 1] + 500;
                    argmax[k] = wrong;
                    exp_emit.push_back(wrong);
                    break;
                }
                if (k + 1 < cnt) {
                    argmax[k] = blk.tokens[k + 1];
                    exp_emit.push_back(argmax[k]);
                    exp_acc.push_back(argmax[k]);
                } else {
                    const int32_t bonus = 7777 + int32_t(cnt);
                    argmax[k] = bonus;
                    exp_emit.push_back(bonus);
                }
            }

            std::vector<int32_t> acc_toks = {-42, -43};
            std::vector<int32_t> emitted = {-44};
            muse_verify_greedy(blk, argmax.data(), acc_toks, emitted);
            if (acc_toks != exp_acc || emitted != exp_emit) {
                std::printf("FAIL greedy exactness count=%u acc_req=%u acc=%u\n", cnt, acc_req, acc);
                ok = false;
            }
            ++cases;
        }
    }
    if (!ok) ++g_failures;
    std::printf("%s 1) greedy exactness: %d cases\n", ok ? "PASS" : "FAIL", cases);
    return ok;
}

// ---------------------------------------------------------------------------
// 2) Case A: temp=1.0, top_p=0.95, top_k=64, aligned q ~= p, 200K trials.
//    Token-1 marginal and conditional token-2 marginal (given token-1 accepted)
//    must match exact target p (TV < 0.004); mean accepted drafts > 3.5.
// ---------------------------------------------------------------------------
bool test_case_a() {
    const size_t V = 96;
    const int32_t ids[8] = {3, 11, 19, 27, 35, 43, 51, 59};
    std::vector<float> lg(V, -1000.0f);
    for (int i = 0; i < 8; ++i) lg[size_t(ids[i])] = 8.0f - 0.5f * float(i);

    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 64;
    sp.min_p = 0.0f;
    auto p_ref = build_target_dist(lg.data(), V, sp);
    const std::vector<double> pref_v = ref_probs(V, p_ref);
    if (p_ref.size() != 6) {
        std::printf("FAIL Case A setup: expected p support 6, got %zu\n", p_ref.size());
        ++g_failures;
        return false;
    }

    // q is the target restricted to its top-4 candidates (renormalized).
    std::vector<std::pair<int32_t, double>> qdist;
    double qsum = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        qdist.push_back(p_ref[i]);
        qsum += p_ref[i].second;
    }
    for (auto& e : qdist) e.second /= qsum;

    MuseDraftBlock base;
    base.count = 16;
    base.has_proposal_q = true;
    base.tokens[0] = 77;
    for (uint32_t k = 0; k < 15; ++k) {
        for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
            const size_t idx = size_t(k) * size_t(MuseDraftBlock::kTopK) + size_t(j);
            if (j < 4) {
                base.cand_ids[idx] = p_ref[j].first;
                base.node_q[idx] = float(p_ref[j].second);
            } else {
                base.cand_ids[idx] = 99999;
                base.node_q[idx] = 0.0f;
            }
        }
    }

    std::mt19937_64 rng_block(0xA11CE5EEDull);
    std::mt19937_64 rng_verify(0xB0B5EEDull);
    const uint64_t N = 200000;
    std::vector<uint64_t> cnt1(V, 0), cnt2(V, 0);
    uint64_t n2 = 0;
    uint64_t sum_accepted_drafts = 0;
    std::vector<int32_t> acc_toks, emitted;
    bool range_ok = true;

    for (uint64_t t = 0; t < N; ++t) {
        MuseDraftBlock blk = base;
        for (uint32_t k = 0; k + 1 < blk.count; ++k) {
            blk.tokens[k + 1] = draw_dist(qdist, rng_block);
        }
        muse_verify_sampled(blk, [&](uint32_t) -> const float* { return lg.data(); },
                            V, sp, rng_verify, acc_toks, emitted);
        if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
            range_ok = false;
            break;
        }
        ++cnt1[size_t(emitted[0])];
        if (acc_toks.size() >= 2) {
            if (emitted.size() < 2 || emitted[1] < 0 || size_t(emitted[1]) >= V) {
                range_ok = false;
                break;
            }
            ++cnt2[size_t(emitted[1])];
            ++n2;
        }
        sum_accepted_drafts += acc_toks.size() - 1;
    }

    if (!range_ok || n2 == 0) {
        std::printf("FAIL Case A invalid emitted token or no token-1 acceptances\n");
        ++g_failures;
        return false;
    }
    const double tv1 = tv_distance(cnt1, N, pref_v);
    const double tv2 = tv_distance(cnt2, n2, pref_v);
    const double mean_accept = double(sum_accepted_drafts) / double(N);
    const bool ok = tv1 < 0.004 && tv2 < 0.004 && mean_accept > 3.5;
    std::printf("%s 2) Case A: N=%llu TV1=%.6f TV2=%.6f (n2=%llu) mean_accept=%.4f\n",
                ok ? "PASS" : "FAIL", (unsigned long long)N, tv1, tv2,
                (unsigned long long)n2, mean_accept);
    if (!ok) ++g_failures;
    return ok;
}

// ---------------------------------------------------------------------------
// 3) Case B: mismatched q, duplicate candidate IDs, missing high-prob p tokens,
//    q_x = 0, and q_sum = 0 fallback, each 200K trials, TV < 0.004 vs p.
// ---------------------------------------------------------------------------
bool test_case_b() {
    const size_t V = 96;
    const int32_t ids[4] = {5, 12, 23, 34};
    std::vector<float> lg(V, -1000.0f);
    for (int i = 0; i < 4; ++i) lg[size_t(ids[i])] = 5.0f - 0.8f * float(i);
    SamplingParams sp;  // temp=1.0, top_p=1.0, top_k=0, min_p=0
    auto p_ref = build_target_dist(lg.data(), V, sp);
    const std::vector<double> pref_v = ref_probs(V, p_ref);
    if (p_ref.size() != 4) {
        std::printf("FAIL Case B setup: expected p support 4, got %zu\n", p_ref.size());
        ++g_failures;
        return false;
    }

    const uint64_t N = 200000;
    std::mt19937_64 rng_verify(0xC0FFEEull);
    std::vector<int32_t> acc_toks, emitted;
    bool ok = true;

    // --- B1: mismatched q, duplicate cand_ids, missing high-prob p tokens. ---
    struct Slot {
        int32_t id;
        double w;
    };
    const Slot slots[] = {
        {ids[2], 0.30}, {ids[3], 0.10}, {ids[2], 0.15}, {61, 0.08},
        {ids[3], 0.05}, {62, 0.04},     {61, 0.03},     {ids[2], 0.05},
    };
    const size_t n_slots = sizeof(slots) / sizeof(slots[0]);
    std::vector<std::pair<int32_t, double>> qdist;  // merged duplicate IDs
    double q_total = 0.0;
    for (size_t i = 0; i < n_slots; ++i) {
        q_total += slots[i].w;
        bool found = false;
        for (auto& e : qdist) {
            if (e.first == slots[i].id) {
                e.second += slots[i].w;
                found = true;
                break;
            }
        }
        if (!found) qdist.push_back({slots[i].id, slots[i].w});
    }
    for (auto& e : qdist) e.second /= q_total;

    MuseDraftBlock blk_dup;
    blk_dup.count = 4;
    blk_dup.has_proposal_q = true;
    blk_dup.tokens[0] = 80;
    for (uint32_t k = 0; k < 3; ++k) {
        for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
            const size_t idx = size_t(k) * size_t(MuseDraftBlock::kTopK) + size_t(j);
            if (j < n_slots) {
                blk_dup.cand_ids[idx] = slots[j].id;
                blk_dup.node_q[idx] = float(slots[j].w);
            } else {
                blk_dup.cand_ids[idx] = 0;
                blk_dup.node_q[idx] = 0.0f;
            }
        }
    }
    std::mt19937_64 rng_block(0xD00D5EEDull);
    std::vector<uint64_t> cnt(V, 0);
    for (uint64_t t = 0; t < N; ++t) {
        MuseDraftBlock blk = blk_dup;
        for (uint32_t k = 0; k + 1 < blk.count; ++k) {
            blk.tokens[k + 1] = draw_dist(qdist, rng_block);
        }
        muse_verify_sampled_dist(blk, [&](uint32_t) { return p_ref; }, rng_verify,
                                 acc_toks, emitted);
        if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
            fail_case("B1 invalid emitted token");
            return false;
        }
        ++cnt[size_t(emitted[0])];
    }
    const double tv_b1 = tv_distance(cnt, N, pref_v);
    const bool ok_b1 = tv_b1 < 0.004;
    std::printf("%s 3a) Case B1 mismatched/duplicate/missing q: TV=%.6f\n",
                ok_b1 ? "PASS" : "FAIL", tv_b1);
    if (!ok_b1) {
        ok = false;
        ++g_failures;
    }

    // --- B2: q_x = 0 (proposal disjoint from p support), residual must equal p. ---
    MuseDraftBlock blk_qx0;
    blk_qx0.count = 2;
    blk_qx0.has_proposal_q = true;
    blk_qx0.tokens[0] = 82;
    blk_qx0.tokens[1] = ids[0];  // q_x == 0
    for (uint32_t j = 0; j < 4; ++j) {
        blk_qx0.cand_ids[j] = int32_t(61 + j);  // p-zero tokens
        blk_qx0.node_q[j] = 0.25f;
    }
    for (uint32_t j = 4; j < MuseDraftBlock::kTopK; ++j) {
        blk_qx0.cand_ids[j] = 0;
        blk_qx0.node_q[j] = 0.0f;
    }
    std::fill(cnt.begin(), cnt.end(), 0);
    for (uint64_t t = 0; t < N; ++t) {
        muse_verify_sampled_dist(blk_qx0, [&](uint32_t) { return p_ref; }, rng_verify,
                                 acc_toks, emitted);
        if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
            fail_case("B2 invalid emitted token");
            return false;
        }
        ++cnt[size_t(emitted[0])];
    }
    const double tv_b2 = tv_distance(cnt, N, pref_v);
    const bool ok_b2 = tv_b2 < 0.004;
    std::printf("%s 3b) Case B2 q_x=0 residual: TV=%.6f\n", ok_b2 ? "PASS" : "FAIL", tv_b2);
    if (!ok_b2) {
        ok = false;
        ++g_failures;
    }

    // --- B3a: q_sum = 0 fallback (all proposal weights zero). ---
    MuseDraftBlock blk_q0;
    blk_q0.count = 2;
    blk_q0.has_proposal_q = true;
    blk_q0.tokens[0] = 84;
    blk_q0.tokens[1] = ids[0];
    for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
        blk_q0.cand_ids[j] = ids[1];
        blk_q0.node_q[j] = 0.0f;
    }
    std::fill(cnt.begin(), cnt.end(), 0);
    for (uint64_t t = 0; t < N; ++t) {
        muse_verify_sampled_dist(blk_q0, [&](uint32_t) { return p_ref; }, rng_verify,
                                 acc_toks, emitted);
        if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
            fail_case("B3a invalid emitted token");
            return false;
        }
        ++cnt[size_t(emitted[0])];
    }
    const double tv_b3 = tv_distance(cnt, N, pref_v);
    const bool ok_b3 = tv_b3 < 0.004;
    std::printf("%s 3c) Case B3 q_sum=0 fallback: TV=%.6f\n", ok_b3 ? "PASS" : "FAIL", tv_b3);
    if (!ok_b3) {
        ok = false;
        ++g_failures;
    }

    // --- B3b: sub-threshold q_sum (5e-13 <= 1e-12) must also fall back to p. ---
    MuseDraftBlock blk_qtiny = blk_q0;
    blk_qtiny.cand_ids[0] = ids[1];  // different from draft x=ids[0]
    blk_qtiny.node_q[0] = 5e-13f;
    std::fill(cnt.begin(), cnt.end(), 0);
    for (uint64_t t = 0; t < N; ++t) {
        muse_verify_sampled_dist(blk_qtiny, [&](uint32_t) { return p_ref; }, rng_verify,
                                 acc_toks, emitted);
        if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
            fail_case("B3b invalid emitted token");
            return false;
        }
        ++cnt[size_t(emitted[0])];
    }
    const double tv_b3b = tv_distance(cnt, N, pref_v);
    const bool ok_b3b = tv_b3b < 0.004;
    std::printf("%s 3d) Case B3 tiny q_sum<=1e-12 fallback: TV=%.6f\n",
                ok_b3b ? "PASS" : "FAIL", tv_b3b);
    if (!ok_b3b) {
        ok = false;
        ++g_failures;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 4) Case C: temp=0.8, top_k=0, top_p=1.0, min_p=0.05,
//    has_proposal_q=false (point-mass fallback), 200K trials, TV < 0.004.
// ---------------------------------------------------------------------------
bool test_case_c() {
    const size_t V = 96;
    const int32_t ids[5] = {7, 16, 25, 34, 43};
    std::vector<float> lg(V, -1000.0f);
    for (int i = 0; i < 5; ++i) lg[size_t(ids[i])] = -0.5f * float(i);

    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    sp.min_p = 0.05f;
    auto p_ref = build_target_dist(lg.data(), V, sp);
    const std::vector<double> pref_v = ref_probs(V, p_ref);
    if (p_ref.size() != 5) {
        std::printf("FAIL Case C setup: expected p support 5, got %zu\n", p_ref.size());
        ++g_failures;
        return false;
    }

    MuseDraftBlock blk;
    blk.count = 4;
    blk.has_proposal_q = false;
    blk.tokens[0] = 80;
    blk.tokens[1] = ids[1];
    blk.tokens[2] = ids[2];
    blk.tokens[3] = ids[3];

    const uint64_t N = 200000;
    std::mt19937_64 rng(0xE4C1Eull);
    std::vector<uint64_t> cnt(V, 0);
    std::vector<int32_t> acc_toks, emitted;
    for (uint64_t t = 0; t < N; ++t) {
        muse_verify_sampled(blk, [&](uint32_t) -> const float* { return lg.data(); },
                            V, sp, rng, acc_toks, emitted);
        if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
            fail_case("Case C invalid emitted token");
            return false;
        }
        ++cnt[size_t(emitted[0])];
    }
    const double tv = tv_distance(cnt, N, pref_v);
    const bool ok = tv < 0.004;
    std::printf("%s 4) Case C: N=%llu min_p point-mass fallback TV=%.6f\n",
                ok ? "PASS" : "FAIL", (unsigned long long)N, tv);
    if (!ok) ++g_failures;
    return ok;
}

// ---------------------------------------------------------------------------
// 5) Case D: temp=0 through muse_verify_sampled matches muse_verify_greedy 100%.
// ---------------------------------------------------------------------------
bool test_case_d() {
    const size_t V = 64;
    const int NTRIALS = 1000;
    std::mt19937_64 rng_data(0xD00DCAFEull);
    int mismatches = 0;
    int with_accepts = 0;
    std::vector<float> rows;
    std::vector<int32_t> argmax;

    for (int t = 0; t < NTRIALS; ++t) {
        const uint32_t count = 1 + uint32_t(rng_data() % 16);
        MuseDraftBlock blk;
        blk.count = count;
        blk.has_proposal_q = ((rng_data() & 1u) != 0);
        rows.assign(size_t(count) * V, 0.0f);
        argmax.assign(count, 0);
        for (uint32_t k = 0; k < count; ++k) {
            for (size_t i = 0; i < V; ++i) {
                rows[size_t(k) * V + i] = float(int(rng_data() % 5) - 2);
            }
        }
        for (uint32_t k = 0; k < count; ++k) {
            argmax[k] = fast_max_and_argmax(rows.data() + size_t(k) * V, V).second;
        }
        for (uint32_t i = 0; i < count; ++i) {
            if (i > 0 && (rng_data() % 3) == 0) blk.tokens[i] = int32_t(rng_data() % V);
            else if (i > 0) blk.tokens[i] = argmax[i - 1];
            else blk.tokens[i] = int32_t(rng_data() % V);
        }

        std::vector<int32_t> acc_g, emit_g, acc_s, emit_s;
        muse_verify_greedy(blk, argmax.data(), acc_g, emit_g);
        SamplingParams sp;
        sp.temperature = 0.0f;
        std::mt19937_64 rng_s(0x5151ull + uint64_t(t));
        muse_verify_sampled(blk, [&](uint32_t k) -> const float* {
            return rows.data() + size_t(k) * V;
        }, V, sp, rng_s, acc_s, emit_s);
        if (acc_g != acc_s || emit_g != emit_s) ++mismatches;
        if (acc_s.size() > 1) ++with_accepts;
    }
    const bool ok = mismatches == 0;
    std::printf("%s 5) Case D: temp=0 sampled vs greedy %d/%d exact (with_accepts=%d)\n",
                ok ? "PASS" : "FAIL", NTRIALS - mismatches, NTRIALS, with_accepts);
    if (!ok) ++g_failures;
    return ok;
}

// ---------------------------------------------------------------------------
// 6) Adversarial non-finite node_q (+Inf, -Inf, NaN): entries must be ignored,
//    with clean fallback to exact target p, 100K trials each, TV < 0.004.
//    Also verify mixed finite + non-finite entries keep the finite proposal.
// ---------------------------------------------------------------------------
bool test_nonfinite_node_q() {
    const size_t V = 96;
    const int32_t ids[4] = {15, 22, 31, 40};
    std::vector<float> lg(V, -1000.0f);
    for (int i = 0; i < 4; ++i) lg[size_t(ids[i])] = 5.0f - 0.8f * float(i);
    SamplingParams sp;
    auto p_ref = build_target_dist(lg.data(), V, sp);
    const std::vector<double> pref_v = ref_probs(V, p_ref);
    if (p_ref.size() != 4) {
        std::printf("FAIL 6) non-finite q setup: expected p support 4, got %zu\n", p_ref.size());
        ++g_failures;
        return false;
    }

    const uint64_t N = 100000;
    const float bad_vals[3] = {
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    const char* const names[3] = {"+Inf", "-Inf", "NaN"};
    std::mt19937_64 rng_verify(0xBADF00Dull);
    std::vector<int32_t> acc_toks, emitted;
    std::vector<uint64_t> cnt(V, 0);
    bool ok = true;

    // 6a-c: all proposal weights non-finite -> must fall back to exact target p.
    for (int b = 0; b < 3; ++b) {
        MuseDraftBlock blk;
        blk.count = 2;
        blk.has_proposal_q = true;
        blk.tokens[0] = 90;
        blk.tokens[1] = ids[0];
        for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
            blk.cand_ids[size_t(j)] = ids[1];
            blk.node_q[size_t(j)] = bad_vals[size_t(b)];
        }
        std::fill(cnt.begin(), cnt.end(), 0);
        bool valid = true;
        for (uint64_t t = 0; t < N; ++t) {
            muse_verify_sampled_dist(blk, [&](uint32_t) { return p_ref; }, rng_verify,
                                     acc_toks, emitted);
            if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                valid = false;
                break;
            }
            ++cnt[size_t(emitted[0])];
        }
        if (!valid) {
            std::printf("FAIL 6%c) non-finite node_q %s: invalid emitted token\n",
                        char('a' + b), names[size_t(b)]);
            ok = false;
            ++g_failures;
            continue;
        }
        const double tv = tv_distance(cnt, N, pref_v);
        const bool case_ok = tv < 0.004;
        std::printf("%s 6%c) Case non-finite node_q %s fallback: N=%llu TV=%.6f\n",
                    case_ok ? "PASS" : "FAIL", char('a' + b), names[size_t(b)],
                    (unsigned long long)N, tv);
        if (!case_ok) {
            ok = false;
            ++g_failures;
        }
    }

    // 6d-f: mixed finite proposal + one non-finite entry (finite q must stay in use;
    // a fallback-to-p bug would emit only token 0 with no accepted drafts).
    MuseDraftBlock base;
    base.count = 4;
    base.has_proposal_q = true;
    base.tokens[0] = 90;
    for (uint32_t k = 0; k < 3; ++k) {
        for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
            const size_t idx = size_t(k) * size_t(MuseDraftBlock::kTopK) + size_t(j);
            if (j < 4) {
                base.cand_ids[idx] = p_ref[j].first;
                base.node_q[idx] = float(p_ref[j].second);
            } else if (j == 4) {
                base.cand_ids[idx] = 60;  // p-zero candidate; non-finite weight
                base.node_q[idx] = 0.0f;
            } else {
                base.cand_ids[idx] = 0;
                base.node_q[idx] = 0.0f;
            }
        }
    }
    std::mt19937_64 rng_block(0x5EED1234ull);
    for (int b = 0; b < 3; ++b) {
        MuseDraftBlock blk_base = base;
        for (uint32_t k = 0; k < 3; ++k) {
            const size_t idx = size_t(k) * size_t(MuseDraftBlock::kTopK) + size_t(4);
            blk_base.node_q[idx] = bad_vals[size_t(b)];
        }
        std::fill(cnt.begin(), cnt.end(), 0);
        uint64_t total_emitted = 0;
        uint64_t total_acc = 0;
        bool valid = true;
        for (uint64_t t = 0; t < N; ++t) {
            MuseDraftBlock blk = blk_base;
            for (uint32_t k = 0; k < 3; ++k) {
                blk.tokens[size_t(k) + 1] = draw_dist(p_ref, rng_block);
            }
            muse_verify_sampled_dist(blk, [&](uint32_t) { return p_ref; }, rng_verify,
                                     acc_toks, emitted);
            if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                valid = false;
                break;
            }
            ++cnt[size_t(emitted[0])];
            total_emitted += emitted.size();
            total_acc += acc_toks.size();
        }
        if (!valid) {
            std::printf("FAIL 6%c) mixed node_q %s: invalid emitted token\n",
                        char('d' + b), names[size_t(b)]);
            ok = false;
            ++g_failures;
            continue;
        }
        const double tv = tv_distance(cnt, N, pref_v);
        const double mean_emit = double(total_emitted) / double(N);
        const double mean_acc = double(total_acc) / double(N);
        const bool case_ok = tv < 0.004 && mean_emit > 3.8 && mean_acc > 3.8;
        std::printf("%s 6%c) Case mixed finite+%s q: N=%llu TV=%.6f mean_emit=%.4f "
                    "mean_acc=%.4f\n",
                    case_ok ? "PASS" : "FAIL", char('d' + b), names[size_t(b)],
                    (unsigned long long)N, tv, mean_emit, mean_acc);
        if (!case_ok) {
            ok = false;
            ++g_failures;
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 7) Defensive block count guards: count == 0 clears outputs and never calls
//    callbacks; count == 20 is clamped to kMaxBlock == 16 (no OOB reads).
// ---------------------------------------------------------------------------
bool test_block_count_guards() {
    const size_t V = 96;
    const int32_t tok = 7;
    std::vector<float> lg(V, -1000.0f);
    lg[size_t(tok)] = 0.0f;
    SamplingParams sp;  // point mass at tok (temp=1, top_p=1, top_k=0)
    auto p_ref = build_target_dist(lg.data(), V, sp);
    if (p_ref.empty() || p_ref[0].first != tok) {
        std::printf("FAIL 7) guard setup: expected point mass at %d\n", tok);
        ++g_failures;
        return false;
    }

    bool ok = true;
    std::vector<int32_t> acc_toks, emitted;

    // --- 7a: count == 0 clears outputs for all three entry points. ---
    {
        MuseDraftBlock blk;
        blk.count = 0;
        blk.has_proposal_q = true;
        std::array<int32_t, 32> argmax{};
        argmax.fill(tok);
        int dist_calls = 0;
        int fetch_calls = 0;
        std::mt19937_64 rng_zero(0x1234ull);
        std::vector<float> row(V, -1000.0f);
        row[size_t(tok)] = 0.0f;

        acc_toks = {-42, -43};
        emitted = {-44};
        muse_verify_greedy(blk, argmax.data(), acc_toks, emitted);
        bool zero_ok = acc_toks.empty() && emitted.empty();

        acc_toks = {-42};
        emitted = {-44, -45};
        muse_verify_sampled_dist(
            blk,
            [&](uint32_t) {
                ++dist_calls;
                return p_ref;
            },
            rng_zero, acc_toks, emitted);
        zero_ok = zero_ok && acc_toks.empty() && emitted.empty() && dist_calls == 0;

        SamplingParams sp_greedy;
        sp_greedy.temperature = 0.0f;
        acc_toks = {-42};
        emitted = {-44};
        muse_verify_sampled(
            blk,
            [&](uint32_t) -> const float* {
                ++fetch_calls;
                return row.data();
            },
            V, sp, rng_zero, acc_toks, emitted);
        zero_ok = zero_ok && acc_toks.empty() && emitted.empty() && fetch_calls == 0;

        acc_toks = {-42};
        emitted = {-44};
        muse_verify_sampled(
            blk,
            [&](uint32_t) -> const float* {
                ++fetch_calls;
                return row.data();
            },
            V, sp_greedy, rng_zero, acc_toks, emitted);
        zero_ok = zero_ok && acc_toks.empty() && emitted.empty() && fetch_calls == 0;

        std::printf("%s 7a) count==0 clears outputs (callbacks=0)\n",
                    zero_ok ? "PASS" : "FAIL");
        if (!zero_ok) {
            ok = false;
            ++g_failures;
        }
    }

    // --- 7b: count == 20 clamped to 16 for greedy/sampled_dist/sampled. ---
    {
        MuseDraftBlock blk16;
        blk16.count = 16;
        blk16.has_proposal_q = false;
        MuseDraftBlock blk20;
        blk20.count = 20;
        blk20.has_proposal_q = false;
        for (uint32_t i = 0; i < 16; ++i) {
            blk16.tokens[size_t(i)] = tok;
            blk20.tokens[size_t(i)] = tok;
        }
        const std::vector<int32_t> expected(size_t(16), tok);
        std::array<int32_t, 32> argmax{};
        argmax.fill(tok);

        acc_toks = {-42};
        emitted = {-44};
        muse_verify_greedy(blk16, argmax.data(), acc_toks, emitted);
        const bool g16 = acc_toks == expected && emitted == expected;
        muse_verify_greedy(blk20, argmax.data(), acc_toks, emitted);
        const bool g20 = acc_toks == expected && emitted == expected;

        int dist_calls16 = 0;
        int dist_calls20 = 0;
        bool dist_oob16 = false;
        bool dist_oob20 = false;
        std::mt19937_64 rng_dist16(0x2222ull);
        std::mt19937_64 rng_dist20(0x2222ull);
        muse_verify_sampled_dist(
            blk16,
            [&](uint32_t k) {
                ++dist_calls16;
                if (k >= MuseDraftBlock::kMaxBlock) dist_oob16 = true;
                return p_ref;
            },
            rng_dist16, acc_toks, emitted);
        const bool d16 = acc_toks == expected && emitted == expected &&
                         dist_calls16 == 16 && !dist_oob16;
        muse_verify_sampled_dist(
            blk20,
            [&](uint32_t k) {
                ++dist_calls20;
                if (k >= MuseDraftBlock::kMaxBlock) dist_oob20 = true;
                return p_ref;
            },
            rng_dist20, acc_toks, emitted);
        const bool d20 = acc_toks == expected && emitted == expected &&
                         dist_calls20 == 16 && !dist_oob20;

        std::vector<float> rows(32 * V, -1000.0f);
        for (size_t r = 0; r < size_t(32); ++r) {
            rows[r * V + size_t(tok)] = 0.0f;
        }
        SamplingParams sp_greedy;
        sp_greedy.temperature = 0.0f;

        int fetch_samp16 = 0;
        int fetch_samp20 = 0;
        bool fetch_samp_oob16 = false;
        bool fetch_samp_oob20 = false;
        std::mt19937_64 rng_samp(0x3333ull);
        muse_verify_sampled(
            blk16,
            [&](uint32_t k) -> const float* {
                ++fetch_samp16;
                if (k >= MuseDraftBlock::kMaxBlock) fetch_samp_oob16 = true;
                return rows.data() + size_t(k) * V;
            },
            V, sp, rng_samp, acc_toks, emitted);
        const bool s16 = acc_toks == expected && emitted == expected &&
                         fetch_samp16 == 16 && !fetch_samp_oob16;
        muse_verify_sampled(
            blk20,
            [&](uint32_t k) -> const float* {
                ++fetch_samp20;
                if (k >= MuseDraftBlock::kMaxBlock) fetch_samp_oob20 = true;
                return rows.data() + size_t(k) * V;
            },
            V, sp, rng_samp, acc_toks, emitted);
        const bool s20 = acc_toks == expected && emitted == expected &&
                         fetch_samp20 == 16 && !fetch_samp_oob20;

        int fetch_gr16 = 0;
        int fetch_gr20 = 0;
        bool fetch_gr_oob16 = false;
        bool fetch_gr_oob20 = false;
        std::mt19937_64 rng_gr(0x4444ull);
        muse_verify_sampled(
            blk16,
            [&](uint32_t k) -> const float* {
                ++fetch_gr16;
                if (k >= MuseDraftBlock::kMaxBlock) fetch_gr_oob16 = true;
                return rows.data() + size_t(k) * V;
            },
            V, sp_greedy, rng_gr, acc_toks, emitted);
        const bool gr16 = acc_toks == expected && emitted == expected &&
                          fetch_gr16 == 16 && !fetch_gr_oob16;
        muse_verify_sampled(
            blk20,
            [&](uint32_t k) -> const float* {
                ++fetch_gr20;
                if (k >= MuseDraftBlock::kMaxBlock) fetch_gr_oob20 = true;
                return rows.data() + size_t(k) * V;
            },
            V, sp_greedy, rng_gr, acc_toks, emitted);
        const bool gr20 = acc_toks == expected && emitted == expected &&
                          fetch_gr20 == 16 && !fetch_gr_oob20;

        const bool clamp_ok =
            g16 && g20 && d16 && d20 && s16 && s20 && gr16 && gr20;
        std::printf("%s 7b) count==20 clamped to 16 (greedy/sampled_dist/sampled/greedy)\n",
                    clamp_ok ? "PASS" : "FAIL");
        if (!clamp_ok) {
            std::printf("    detail g16=%d g20=%d d16=%d d20=%d s16=%d s20=%d "
                        "gr16=%d gr20=%d\n",
                        int(g16), int(g20), int(d16), int(d20), int(s16), int(s20),
                        int(gr16), int(gr20));
            ok = false;
            ++g_failures;
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 8) AVX2 pure-temperature fast path exactness + TV distance < 0.01 vs
//    build_target_dist (point-mass fallback and mismatched-q residual).
// ---------------------------------------------------------------------------
bool test_pure_temp_fast_path() {
    const size_t V = 128;
    std::vector<float> lg(V, -1000.0f);
    const int32_t ids[8] = {5, 17, 29, 41, 53, 65, 77, 89};
    for (int i = 0; i < 8; ++i) lg[size_t(ids[i])] = 6.0f - 0.45f * float(i);
    SamplingParams sp;
    sp.temperature = 0.7f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    auto p_ref = build_target_dist(lg.data(), V, sp);
    const std::vector<double> pref_v = ref_probs(V, p_ref);
    if (p_ref.size() != 8) {
        std::printf("FAIL 8) pure_temp setup: expected support 8, got %zu\n", p_ref.size());
        ++g_failures;
        return false;
    }

    bool ok = true;
    const uint64_t N = 100000;
    std::vector<uint64_t> cnt(V, 0);
    std::vector<int32_t> acc_toks, emitted;

    // 8a: point-mass fallback (has_proposal_q == false), count=4.
    {
        MuseDraftBlock blk;
        blk.count = 4;
        blk.has_proposal_q = false;
        blk.tokens[0] = 7;
        blk.tokens[1] = ids[1];
        blk.tokens[2] = ids[4];
        blk.tokens[3] = ids[7];
        std::mt19937_64 rng(0xA7A7ull);
        bool valid = true;
        for (uint64_t t = 0; t < N; ++t) {
            muse_verify_sampled(blk, [&](uint32_t) -> const float* { return lg.data(); },
                                V, sp, rng, acc_toks, emitted);
            if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                valid = false;
                break;
            }
            ++cnt[size_t(emitted[0])];
        }
        const double tv = tv_distance(cnt, N, pref_v);
        const bool cok = valid && tv < 0.01;
        std::printf("%s 8a) pure_temp point-mass fallback: N=%llu TV=%.6f\n",
                    cok ? "PASS" : "FAIL", (unsigned long long)N, tv);
        if (!cok) {
            ok = false;
            ++g_failures;
        }
    }

    // 8b: mismatched proposal q (50% on p-zero token) exercises residual (p-q)_+/Z.
    {
        const int32_t ztok = 120;
        MuseDraftBlock base;
        base.count = 4;
        base.has_proposal_q = true;
        base.tokens[0] = 7;
        for (uint32_t k = 0; k < 3; ++k) {
            const size_t b = size_t(k) * size_t(MuseDraftBlock::kTopK);
            for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
                base.cand_ids[b + j] = 0;
                base.node_q[b + j] = 0.0f;
            }
            base.cand_ids[b] = ids[0];
            base.node_q[b] = 0.5f;
            base.cand_ids[b + 1] = ztok;
            base.node_q[b + 1] = 0.5f;
        }
        std::vector<std::pair<int32_t, double>> qdist = {{ids[0], 0.5}, {ztok, 0.5}};
        std::mt19937_64 rng_block(0xB8B8ull);
        std::mt19937_64 rng_verify(0xC8C8ull);
        std::fill(cnt.begin(), cnt.end(), 0);
        bool valid = true;
        for (uint64_t t = 0; t < N; ++t) {
            MuseDraftBlock blk = base;
            for (uint32_t k = 0; k + 1 < blk.count; ++k)
                blk.tokens[k + 1] = draw_dist(qdist, rng_block);
            muse_verify_sampled(blk, [&](uint32_t) -> const float* { return lg.data(); },
                                V, sp, rng_verify, acc_toks, emitted);
            if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                valid = false;
                break;
            }
            ++cnt[size_t(emitted[0])];
        }
        const double tv = tv_distance(cnt, N, pref_v);
        const bool cok = valid && tv < 0.01;
        std::printf("%s 8b) pure_temp mismatched-q rejection/residual: N=%llu TV=%.6f\n",
                    cok ? "PASS" : "FAIL", (unsigned long long)N, tv);
        if (!cok) {
            ok = false;
            ++g_failures;
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------
// 9) On-device Top-64 certificate: Case A (top_k=64, top_k=16), Case B
//    (top_p=0.95 covered & fallback), min_p, cert-miss fallback, and
//    Monte Carlo TV distance < 0.01 vs exact build_target_dist.
// ---------------------------------------------------------------------------
bool test_top64_case_a_covered() {
    const size_t V = 96;
    std::vector<float> lg(V);
    for (size_t i = 0; i < V; ++i) lg[i] = 8.0f - 0.35f * float(i);
    bool ok = true;
    int cases = 0;

    const int ks[2] = {64, 16};
    const float temps[2] = {1.0f, 0.7f};
    const float topps[2] = {0.95f, 0.9f};
    const float minps[2] = {0.0f, 0.05f};
    const uint64_t N = 100000;
    std::vector<int32_t> acc_a, emit_a, acc_b, emit_b;

    for (int c = 0; c < 2; ++c) {
        SamplingParams sp;
        sp.temperature = temps[c];
        sp.top_k = ks[c];
        sp.top_p = topps[c];
        sp.min_p = minps[c];
        auto p_ref = build_target_dist(lg.data(), V, sp);
        const std::vector<double> pref_v = ref_probs(V, p_ref);
        TestTop64Row row = make_top64_row(lg, sp.temperature);
        const uint32_t K = uint32_t(sp.top_k);
        const bool cert_expected = row.valid && row.count >= K && row.logits[K - 1] > row.max_bound;
        if (!cert_expected || p_ref.empty()) {
            std::printf("FAIL 9) Case A setup c=%d: cert=%d p_ref=%zu\n", c, int(cert_expected),
                        p_ref.size());
            ok = false;
            ++g_failures;
            continue;
        }

        MuseDraftBlock blk;
        blk.count = 1;
        blk.tokens[0] = 3;
        std::mt19937_64 rng(0x9A0000ull + uint64_t(c));
        std::vector<uint64_t> cnt(V, 0);
        uint64_t getter_calls = 0, fallback_calls = 0;
        bool valid = true;
        for (uint64_t t = 0; t < N; ++t) {
            muse_verify_sampled_top64(
                blk,
                [&](uint32_t) -> const TestTop64Row& {
                    ++getter_calls;
                    return row;
                },
                [&](uint32_t) -> const float* {
                    ++fallback_calls;
                    return lg.data();
                },
                V, sp, rng, acc_a, emit_a);
            if (emit_a.empty() || emit_a[0] < 0 || size_t(emit_a[0]) >= V) {
                valid = false;
                break;
            }
            ++cnt[size_t(emit_a[0])];
        }
        const double tv = tv_distance(cnt, N, pref_v);
        const bool tv_ok = valid && tv < 0.01 && fallback_calls == 0 && getter_calls == N;

        // Deterministic equivalence to the generic full-row verifier on a multi-step block.
        MuseDraftBlock seq;
        seq.count = 4;
        seq.has_proposal_q = false;
        seq.tokens[0] = 3;
        seq.tokens[1] = int32_t(row.ids[0]);
        seq.tokens[2] = int32_t(row.ids[1]);
        seq.tokens[3] = int32_t(row.ids[2]);
        std::mt19937_64 r1(0x9B0000ull + uint64_t(c));
        std::mt19937_64 r2(0x9B0000ull + uint64_t(c));
        uint64_t fb_seq = 0;
        muse_verify_sampled(seq, [&](uint32_t) -> const float* { return lg.data(); },
                            V, sp, r1, acc_a, emit_a);
        muse_verify_sampled_top64(
            seq,
            [&](uint32_t) -> const TestTop64Row& { return row; },
            [&](uint32_t) -> const float* {
                ++fb_seq;
                return lg.data();
            },
            V, sp, r2, acc_b, emit_b);
        const bool seq_ok = acc_a == acc_b && emit_a == emit_b && fb_seq == 0;

        const bool cok = tv_ok && seq_ok;
        std::printf("%s 9%c) top64 Case A top_k=%d temp=%.2f top_p=%.2f min_p=%.2f: "
                    "N=%llu TV=%.6f fallback=%llu seq_ok=%d\n",
                    cok ? "PASS" : "FAIL", char('a' + c), ks[c], double(temps[c]),
                    double(topps[c]), double(minps[c]), (unsigned long long)N, tv,
                    (unsigned long long)fallback_calls, int(seq_ok));
        if (!cok) {
            ok = false;
            ++g_failures;
        }
        ++cases;
    }
    if (cases != 2) ok = false;
    return ok;
}

bool test_top64_case_b_topp() {
    bool ok = true;
    const uint64_t N = 100000;
    std::vector<int32_t> acc_toks, emitted;

    // 9c: covered top_p=0.95 certificate (steep logits, top-64 holds >95% mass).
    {
        const size_t V = 256;
        std::vector<float> lg(V, -50.0f);
        for (size_t i = 0; i < 64; ++i) lg[i] = 8.0f - 0.5f * float(i);
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 0.95f;
        sp.min_p = 0.0f;
        auto p_ref = build_target_dist(lg.data(), V, sp);
        const std::vector<double> pref_v = ref_probs(V, p_ref);
        TestTop64Row row = make_top64_row(lg, sp.temperature);
        MuseDraftBlock blk;
        blk.count = 1;
        blk.tokens[0] = 3;
        std::mt19937_64 rng(0x9C0001ull);
        std::vector<uint64_t> cnt(V, 0);
        uint64_t getter_calls = 0, fallback_calls = 0;
        bool valid = true;
        for (uint64_t t = 0; t < N; ++t) {
            muse_verify_sampled_top64(
                blk,
                [&](uint32_t) -> const TestTop64Row& {
                    ++getter_calls;
                    return row;
                },
                [&](uint32_t) -> const float* {
                    ++fallback_calls;
                    return lg.data();
                },
                V, sp, rng, acc_toks, emitted);
            if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                valid = false;
                break;
            }
            ++cnt[size_t(emitted[0])];
        }
        const double tv = tv_distance(cnt, N, pref_v);
        const bool cok = valid && !p_ref.empty() && tv < 0.01 && fallback_calls == 0 &&
                         getter_calls == N;
        std::printf("%s 9c) top64 Case B top_p=0.95 covered: N=%llu TV=%.6f fallback=%llu\n",
                    cok ? "PASS" : "FAIL", (unsigned long long)N, tv,
                    (unsigned long long)fallback_calls);
        if (!cok) {
            ok = false;
            ++g_failures;
        }
    }

    // 9d: top_p=0.95 certificate miss (cumulative top-64 < 0.95*sum_exp) -> fallback.
    {
        const size_t V = 68;
        std::vector<float> lg(V, 0.0f);
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 0.95f;
        sp.min_p = 0.0f;
        auto p_ref = build_target_dist(lg.data(), V, sp);
        const std::vector<double> pref_v = ref_probs(V, p_ref);
        TestTop64Row row = make_top64_row(lg, sp.temperature);
        MuseDraftBlock blk;
        blk.count = 1;
        blk.tokens[0] = 3;
        const uint64_t N_fb = 300000;
        std::mt19937_64 rng(0x9D0002ull);
        std::vector<uint64_t> cnt(V, 0);
        uint64_t getter_calls = 0, fallback_calls = 0;
        bool valid = true;
        for (uint64_t t = 0; t < N_fb; ++t) {
            muse_verify_sampled_top64(
                blk,
                [&](uint32_t) -> const TestTop64Row& {
                    ++getter_calls;
                    return row;
                },
                [&](uint32_t) -> const float* {
                    ++fallback_calls;
                    return lg.data();
                },
                V, sp, rng, acc_toks, emitted);
            if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                valid = false;
                break;
            }
            ++cnt[size_t(emitted[0])];
        }
        const double tv = tv_distance(cnt, N_fb, pref_v);
        const bool cok = valid && !p_ref.empty() && tv < 0.01 && fallback_calls == N_fb &&
                         getter_calls == N_fb;
        std::printf("%s 9d) top64 Case B top_p=0.95 cert-miss fallback: N=%llu TV=%.6f "
                    "fallback=%llu\n",
                    cok ? "PASS" : "FAIL", (unsigned long long)N_fb, tv,
                    (unsigned long long)fallback_calls);
        if (!cok) {
            ok = false;
            ++g_failures;
        }
    }
    return ok;
}

bool test_top64_min_p() {
    bool ok = true;
    const uint64_t N = 100000;
    std::vector<int32_t> acc_toks, emitted;

    // 9e: covered Case B with min_p > 0 (min_p shrinks top_p prefix within certificate).
    {
        const size_t V = 128;
        std::vector<float> lg(V, -20.0f);
        lg[0] = 10.0f;
        lg[1] = 8.0f;
        lg[2] = 8.0f;
        for (size_t i = 3; i < 64; ++i) lg[i] = 5.0f;
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 0.95f;
        sp.min_p = 0.1f;
        auto p_ref = build_target_dist(lg.data(), V, sp);
        const std::vector<double> pref_v = ref_probs(V, p_ref);
        if (p_ref.size() != 3) {
            std::printf("FAIL 9e) top64 min_p setup: expected support 3, got %zu\n", p_ref.size());
            ok = false;
            ++g_failures;
        } else {
            TestTop64Row row = make_top64_row(lg, sp.temperature);
            MuseDraftBlock blk;
            blk.count = 1;
            blk.tokens[0] = 3;
            std::mt19937_64 rng(0x9E0001ull);
            std::vector<uint64_t> cnt(V, 0);
            uint64_t getter_calls = 0, fallback_calls = 0;
            bool valid = true;
            for (uint64_t t = 0; t < N; ++t) {
                muse_verify_sampled_top64(
                    blk,
                    [&](uint32_t) -> const TestTop64Row& {
                        ++getter_calls;
                        return row;
                    },
                    [&](uint32_t) -> const float* {
                        ++fallback_calls;
                        return lg.data();
                    },
                    V, sp, rng, acc_toks, emitted);
                if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                    valid = false;
                    break;
                }
                ++cnt[size_t(emitted[0])];
            }
            const double tv = tv_distance(cnt, N, pref_v);
            const bool cok = valid && tv < 0.01 && fallback_calls == 0 && getter_calls == N;
            std::printf("%s 9e) top64 min_p covered: N=%llu TV=%.6f fallback=%llu\n",
                        cok ? "PASS" : "FAIL", (unsigned long long)N, tv,
                        (unsigned long long)fallback_calls);
            if (!cok) {
                ok = false;
                ++g_failures;
            }
        }
    }

    // 9f: min_p threshold condition fails (thr_m < exp(bound/T - max_scaled)) -> fallback.
    {
        const size_t V = 128;
        std::vector<float> lg(V, 6.0f);
        for (size_t i = 0; i < 64; ++i) lg[i] = 10.0f;
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 0.95f;
        sp.min_p = 0.01f;
        TestTop64Row row = make_top64_row(lg, sp.temperature);
        MuseDraftBlock blk;
        blk.count = 4;
        blk.has_proposal_q = false;
        blk.tokens[0] = 3;
        blk.tokens[1] = 90;
        blk.tokens[2] = 91;
        blk.tokens[3] = 92;
        std::mt19937_64 r1(0x9F0002ull);
        std::mt19937_64 r2(0x9F0002ull);
        std::vector<int32_t> acc_a, emit_a, acc_b, emit_b;
        uint64_t fallback_calls = 0, getter_calls = 0;
        muse_verify_sampled(blk, [&](uint32_t) -> const float* { return lg.data(); },
                            V, sp, r1, acc_a, emit_a);
        muse_verify_sampled_top64(
            blk,
            [&](uint32_t) -> const TestTop64Row& {
                ++getter_calls;
                return row;
            },
            [&](uint32_t) -> const float* {
                ++fallback_calls;
                return lg.data();
            },
            V, sp, r2, acc_b, emit_b);
        const bool cok = fallback_calls >= 1 && fallback_calls == getter_calls &&
                         acc_a == acc_b && emit_a == emit_b;
        std::printf("%s 9f) top64 min_p threshold-miss fallback: deterministic_match=%d "
                    "getter=%llu fallback=%llu\n",
                    cok ? "PASS" : "FAIL", int(acc_a == acc_b && emit_a == emit_b),
                    (unsigned long long)getter_calls, (unsigned long long)fallback_calls);
        if (!cok) {
            ok = false;
            ++g_failures;
        }
    }
    return ok;
}

bool test_top64_fallback_deterministic() {
    bool ok = true;
    const uint64_t N = 100000;
    std::vector<int32_t> acc_toks, emitted;

    // 9g: Case A cert miss (ties at top_k boundary: logits[top_k-1] == max_bound) -> fallback.
    {
        const size_t V = 96;
        std::vector<float> lg(V, -5.0f);
        for (size_t i = 0; i < 8; ++i) lg[i] = 5.0f - 0.3f * float(i);
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 16;
        sp.top_p = 0.95f;
        sp.min_p = 0.0f;
        auto p_ref = build_target_dist(lg.data(), V, sp);
        const std::vector<double> pref_v = ref_probs(V, p_ref);
        TestTop64Row row = make_top64_row(lg, sp.temperature);
        MuseDraftBlock blk;
        blk.count = 1;
        blk.tokens[0] = 3;
        std::mt19937_64 rng(0x9A1001ull);
        std::vector<uint64_t> cnt(V, 0);
        uint64_t getter_calls = 0, fallback_calls = 0;
        bool valid = true;
        for (uint64_t t = 0; t < N; ++t) {
            muse_verify_sampled_top64(
                blk,
                [&](uint32_t) -> const TestTop64Row& {
                    ++getter_calls;
                    return row;
                },
                [&](uint32_t) -> const float* {
                    ++fallback_calls;
                    return lg.data();
                },
                V, sp, rng, acc_toks, emitted);
            if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                valid = false;
                break;
            }
            ++cnt[size_t(emitted[0])];
        }
        const double tv = tv_distance(cnt, N, pref_v);
        const bool cok = valid && !p_ref.empty() && tv < 0.01 && fallback_calls == N &&
                         getter_calls == N;
        std::printf("%s 9g) top64 Case A cert-miss fallback: N=%llu TV=%.6f fallback=%llu\n",
                    cok ? "PASS" : "FAIL", (unsigned long long)N, tv,
                    (unsigned long long)fallback_calls);
        if (!cok) {
            ok = false;
            ++g_failures;
        }
    }

    // 9h: invalid row / count < top_k / top_k > 64 / pure_temp all fall back seamlessly.
    {
        const size_t V = 96;
        std::vector<float> lg(V, -5.0f);
        for (size_t i = 0; i < 8; ++i) lg[i] = 5.0f - 0.3f * float(i);
        TestTop64Row row = make_top64_row(lg, 1.0f);
        TestTop64Row bad_valid = row;
        bad_valid.valid = false;
        TestTop64Row short_row = row;
        short_row.count = 8;
        MuseDraftBlock blk;
        blk.count = 1;
        blk.tokens[0] = 3;
        bool sub_ok = true;
        struct Case {
            size_t idx;
            int top_k;
            float top_p;
            float min_p;
            float temp;
        };
        const Case cases[] = {
            {0, 16, 1.0f, 0.0f, 1.0f},   // invalid row
            {1, 16, 1.0f, 0.0f, 1.0f},   // count < top_k
            {2, 65, 1.0f, 0.0f, 1.0f},   // top_k > 64
            {3, 0, 1.0f, 0.0f, 0.7f},    // pure_temp fallback
        };
        for (const auto& cs : cases) {
            SamplingParams sp;
            sp.temperature = cs.temp;
            sp.top_k = cs.top_k;
            sp.top_p = cs.top_p;
            sp.min_p = cs.min_p;
            const TestTop64Row* rp = &row;
            const std::vector<float>* lgp = &lg;
            if (cs.idx == 0) rp = &bad_valid;
            if (cs.idx == 1) rp = &short_row;
            if (cs.idx == 3) {
                // pure_temp certificate not covered: always uses fallback_row.
                lgp = &lg;
            }
            std::mt19937_64 rng(0xA11000ull + uint64_t(cs.idx));
            uint64_t fallback_calls = 0;
            std::vector<int32_t> acc_a, emit_a, acc_b, emit_b;
            for (int t = 0; t < 32; ++t) {
                muse_verify_sampled_top64(
                    blk,
                    [&](uint32_t) -> const TestTop64Row& { return *rp; },
                    [&](uint32_t) -> const float* {
                        ++fallback_calls;
                        return lgp->data();
                    },
                    V, sp, rng, acc_toks, emitted);
                if (emitted.empty() || emitted[0] < 0 || size_t(emitted[0]) >= V) {
                    sub_ok = false;
                    break;
                }
            }
            if (fallback_calls == 0) sub_ok = false;
            // Deterministic match against generic full-row verifier at the same RNG state is
            // checked on a fresh sequence after the 32-trial distribution check above.
            MuseDraftBlock seq;
            seq.count = 3;
            seq.has_proposal_q = false;
            seq.tokens[0] = 3;
            seq.tokens[1] = 5;
            seq.tokens[2] = 9;
            std::mt19937_64 r1(0xB22000ull + uint64_t(cs.idx));
            std::mt19937_64 r2(0xB22000ull + uint64_t(cs.idx));
            muse_verify_sampled(seq, [&](uint32_t) -> const float* { return lgp->data(); },
                                V, sp, r1, acc_a, emit_a);
            muse_verify_sampled_top64(
                seq,
                [&](uint32_t) -> const TestTop64Row& { return *rp; },
                [&](uint32_t) -> const float* { return lgp->data(); },
                V, sp, r2, acc_b, emit_b);
            if (acc_a != acc_b || emit_a != emit_b) sub_ok = false;
        }
        std::printf("%s 9h) top64 invalid/count/top_k>64/pure_temp fallbacks\n",
                    sub_ok ? "PASS" : "FAIL");
        if (!sub_ok) {
            ok = false;
            ++g_failures;
        }
    }
    return ok;
}

}  // namespace

int main() {
    std::printf("=== Muse speculative verification unit test ===\n");
    bool all = true;
    all = test_greedy_exactness() && all;
    all = test_case_a() && all;
    all = test_case_b() && all;
    all = test_case_c() && all;
    all = test_case_d() && all;
    all = test_nonfinite_node_q() && all;
    all = test_block_count_guards() && all;
    all = test_pure_temp_fast_path() && all;
    all = test_top64_case_a_covered() && all;
    all = test_top64_case_b_topp() && all;
    all = test_top64_min_p() && all;
    all = test_top64_fallback_deterministic() && all;
    if (all && g_failures == 0) {
        std::printf("ALL TESTS PASSED\n");
        return 0;
    }
    std::printf("TESTS FAILED (failures=%d)\n", g_failures);
    return 1;
}
