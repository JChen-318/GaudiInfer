// Isolated Muse-Glimmer-1.5 speculative verification helpers.
// Depends only on shared server utilities (common.hpp); zero per-model engine includes.
#pragma once

#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace g2e::server {

struct MuseDraftBlock {
    static constexpr uint32_t kMaxBlock = 16;
    static constexpr uint32_t kTopK = 16;
    uint32_t count = 16;  // 1 <= count <= 16; tokens[0] anchor, tokens[1..count-1] drafts
    std::array<int32_t, 16> tokens{};
    std::array<int32_t, 15 * 16> cand_ids{};  // [step][16] vocab IDs for step = 0..count-2
    std::array<float, 15 * 16> node_q{};     // [step][16] proposal q(x | prev), non-negative
    bool has_proposal_q = false;
};

namespace muse_verify_detail {
inline double u01(std::mt19937_64& rng) {
    return std::uniform_real_distribution<double>(0.0, 1.0)(rng);
}

// Build the exact filtered target distribution from an on-device Top-64 certificate row.
// Returns false whenever the certificate does not prove exactness, in which case the caller
// must fall back to the full logits row and build_target_dist()/pure_temp.
template <typename Row>
inline bool top64_cert_dist(const Row& row, const SamplingParams& sp,
                            std::vector<std::pair<int32_t, double>>& out) {
    if (!static_cast<bool>(row.valid)) return false;
    const uint32_t cnt = static_cast<uint32_t>(row.count);
    if (cnt == 0u || cnt > 64u) return false;
    if (!(sp.temperature > 0.0f) || !std::isfinite(sp.temperature)) return false;
    if (std::isnan(row.max_bound)) return false;
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    // Case A: exact top_k certificate (1 <= top_k <= 64).
    if (sp.top_k >= 1 && sp.top_k <= 64) {
        const uint32_t K = static_cast<uint32_t>(sp.top_k);
        if (cnt < K) return false;
        if (!(row.logits[K - 1] > row.max_bound)) return false;
        std::array<std::pair<float, int32_t>, 64> items{};
        for (uint32_t i = 0; i < K; ++i) {
            const float v = row.logits[i];
            if (!std::isfinite(v)) return false;
            items[i] = {v, static_cast<int32_t>(row.ids[i])};
        }
        std::sort(items.begin(), items.begin() + static_cast<long>(K), cmp);
        const float inv_t = 1.0f / sp.temperature;
        const float mx = items[0].first;
        std::array<std::pair<float, int32_t>, 64> c{};
        size_t n_c = 0;
        for (uint32_t i = 0; i < K; ++i) {
            const float z = (items[i].first - mx) * inv_t;
            if (z > -30.f) c[n_c++] = {z, items[i].second};
            else break;
        }
        if (n_c == 0) {
            out.clear();
            out.push_back({items[0].second, 1.0});
            return true;
        }
        std::array<double, 64> pr{};
        double sum = 0.0;
        for (size_t i = 0; i < n_c; ++i) {
            pr[i] = std::exp(double(c[i].first));
            sum += pr[i];
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) return false;
        size_t n = n_c;
        if (sp.top_p < 1.0f) {
            double acc = 0.0;
            for (size_t i = 0; i < n_c; ++i) {
                acc += pr[i] / sum;
                if (acc >= sp.top_p) {
                    n = i + 1;
                    break;
                }
            }
        }
        if (sp.min_p > 0.0f) {
            const double thr = double(sp.min_p) * pr[0];
            size_t m = 0;
            while (m < n && pr[m] >= thr) ++m;
            n = std::max<size_t>(m, 1u);
        }
        double tot = 0.0;
        for (size_t i = 0; i < n; ++i) tot += pr[i];
        if (!(tot > 0.0) || !std::isfinite(tot)) return false;
        out.clear();
        out.reserve(n);
        const double inv_tot = 1.0 / tot;
        for (size_t i = 0; i < n; ++i) out.push_back({c[i].second, pr[i] * inv_tot});
        return true;
    }
    // Case B: exact top_p certificate (top_k <= 0 and top_p < 1.0).
    if (sp.top_k <= 0 && sp.top_p < 1.0f) {
        if (!(row.sum_exp > 0.0f) || !std::isfinite(row.sum_exp)) return false;
        if (!std::isfinite(row.max_scaled)) return false;
        std::array<std::pair<float, int32_t>, 64> items{};
        size_t n_q = 0;
        for (uint32_t i = 0; i < cnt; ++i) {
            const float v = row.logits[i];
            if (!std::isfinite(v)) return false;
            if (v > row.max_bound) items[n_q++] = {v, static_cast<int32_t>(row.ids[i])};
        }
        if (n_q == 0) return false;
        std::sort(items.begin(), items.begin() + static_cast<long>(n_q), cmp);
        std::array<double, 64> pr{};
        const double temp_d = double(sp.temperature);
        const double max_scaled = double(row.max_scaled);
        for (size_t i = 0; i < n_q; ++i) {
            const double z = double(items[i].first) / temp_d - max_scaled;
            const double w = std::exp(z);
            if (!std::isfinite(w)) return false;
            pr[i] = w;
        }
        const double thr_p = double(sp.top_p) * double(row.sum_exp);
        double cum = 0.0;
        size_t n = 0;
        bool reached = false;
        for (size_t i = 0; i < n_q; ++i) {
            cum += pr[i];
            if (cum >= thr_p) {
                n = i + 1;
                reached = true;
                break;
            }
        }
        if (!reached) return false;
        if (sp.min_p > 0.0f) {
            const double bound_w = std::exp(double(row.max_bound) / temp_d - max_scaled);
            const double thr_m = double(sp.min_p) * pr[0];
            if (!std::isfinite(bound_w) || !std::isfinite(thr_m)) return false;
            if (!(thr_m >= bound_w)) return false;
            size_t m = 0;
            while (m < n && pr[m] >= thr_m) ++m;
            n = std::max<size_t>(m, 1u);
        }
        double tot = 0.0;
        for (size_t i = 0; i < n; ++i) tot += pr[i];
        if (!(tot > 0.0) || !std::isfinite(tot)) return false;
        out.clear();
        out.reserve(n);
        const double inv_tot = 1.0 / tot;
        for (size_t i = 0; i < n; ++i) out.push_back({items[i].second, pr[i] * inv_tot});
        return true;
    }
    return false;
}

}  // namespace muse_verify_detail

inline void muse_verify_greedy(const MuseDraftBlock& blk, const int32_t* target_argmax,
                               std::vector<int32_t>& acc_toks, std::vector<int32_t>& emitted) {
    if (blk.count == 0) {
        acc_toks.clear();
        emitted.clear();
        return;
    }
    const uint32_t n_blk = std::min(blk.count, MuseDraftBlock::kMaxBlock);
    acc_toks = {blk.tokens[0]};
    emitted.clear();
    for (uint32_t k = 0; k < n_blk; ++k) {
        const int32_t tok = target_argmax[k];
        emitted.push_back(tok);
        if (k + 1 < n_blk && tok == blk.tokens[k + 1]) {
            acc_toks.push_back(tok);
            continue;
        }
        break;
    }
}

template <typename DistBuilder>
inline void muse_verify_sampled_dist(const MuseDraftBlock& blk, DistBuilder&& build_dist,
                                     std::mt19937_64& rng,
                                     std::vector<int32_t>& acc_toks,
                                     std::vector<int32_t>& emitted) {
    if (blk.count == 0) {
        acc_toks.clear();
        emitted.clear();
        return;
    }
    const uint32_t n_blk = std::min(blk.count, MuseDraftBlock::kMaxBlock);
    acc_toks = {blk.tokens[0]};
    emitted.clear();
    for (uint32_t k = 0; k < n_blk; ++k) {
        auto p = build_dist(k);
        if (k + 1 == n_blk) {
            emitted.push_back(draw_dist(p, rng));
            return;
        }
        const int32_t x = blk.tokens[k + 1];
        if (blk.has_proposal_q) {
            const size_t base = size_t(k) * size_t(MuseDraftBlock::kTopK);
            double q_sum = 0.0;
            for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
                const double qv = double(blk.node_q[base + j]);
                if (std::isfinite(qv) && qv > 0.0) q_sum += qv;
            }
            if (q_sum <= 1e-12 || !std::isfinite(q_sum)) {
                // Zero or non-finite proposal mass: skip rejection sampling and sample from target.
                emitted.push_back(draw_dist(p, rng));
                return;
            }
            const double inv_q = 1.0 / q_sum;
            double q_x = 0.0;
            for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
                const double qv = double(blk.node_q[base + j]);
                if (std::isfinite(qv) && qv > 0.0 && blk.cand_ids[base + j] == x) {
                    q_x += qv * inv_q;
                }
            }
            double p_x = 0.0;
            for (const auto& e : p) {
                if (e.first == x) {
                    p_x = e.second;
                    break;
                }
            }
            if (q_x > 0.0 && muse_verify_detail::u01(rng) < std::min(1.0, p_x / q_x)) {
                emitted.push_back(x);
                acc_toks.push_back(x);
                continue;
            }
            std::vector<std::pair<int32_t, double>> res;
            res.reserve(p.size());
            double s_res = 0.0;
            for (const auto& e : p) {
                double q_t = 0.0;
                for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
                    const double qv = double(blk.node_q[base + j]);
                    if (std::isfinite(qv) && qv > 0.0 && blk.cand_ids[base + j] == e.first) {
                        q_t += qv * inv_q;
                    }
                }
                const double r = std::max(0.0, e.second - q_t);
                if (r > 0.0) res.push_back({e.first, r});
                s_res += r;
            }
            if (s_res > 1e-12) {
                const double inv_s = 1.0 / s_res;
                for (auto& e : res) e.second *= inv_s;
                emitted.push_back(draw_dist(res, rng));
            } else {
                emitted.push_back(draw_dist(p, rng));
            }
            return;
        } else {
            double p_x = 0.0;
            for (const auto& e : p) {
                if (e.first == x) {
                    p_x = e.second;
                    break;
                }
            }
            if (muse_verify_detail::u01(rng) < p_x) {
                emitted.push_back(x);
                acc_toks.push_back(x);
                continue;
            }
            double rem_mass = 0.0;
            for (const auto& e : p) {
                if (e.first != x) rem_mass += e.second;
            }
            if (rem_mass > 1e-12) {
                const double inv_m = 1.0 / rem_mass;
                for (auto& e : p) {
                    if (e.first == x) e.second = 0.0;
                    else e.second *= inv_m;
                }
            }
            emitted.push_back(draw_dist(p, rng));
            return;
        }
    }
}

// AVX2 pure-temperature fast path: exact rejection sampling min(1,p/q) + residual (p-q)_+/Z
// without building the full-vocab sorted distribution vector. Used when top_k <= 0,
// top_p >= 1.0 and min_p <= 0 (temperature-only sampling).
template <typename RowFetcher>
inline void muse_verify_sampled_pure_temp(const MuseDraftBlock& blk, RowFetcher&& fetch_row, size_t V,
                                          const SamplingParams& sp, std::mt19937_64& rng,
                                          std::vector<int32_t>& acc_toks, std::vector<int32_t>& emitted) {
    if (blk.count == 0) {
        acc_toks.clear();
        emitted.clear();
        return;
    }
    const uint32_t n_blk = std::min(blk.count, MuseDraftBlock::kMaxBlock);
    acc_toks = {blk.tokens[0]};
    emitted.clear();
    const float inv_t = 1.0f / sp.temperature;
    for (uint32_t k = 0; k < n_blk; ++k) {
        const float* lp = fetch_row(k);
        const auto [mx, best_id] = fast_max_and_argmax(lp, V);
        const float cut_lg = mx - 30.0f * sp.temperature;
        const double Z = fast_softmax_sum_collect(lp, V, mx, inv_t, cut_lg, 1e30f, nullptr);
        const double inv_Z = (Z > 0.0 && std::isfinite(Z)) ? (1.0 / Z) : 0.0;
        auto scaled_weight = [&](int32_t tok) -> double {
            if (tok < 0 || size_t(tok) >= V) return 0.0;
            const float v = lp[size_t(tok)];
            if (!(v > cut_lg)) return 0.0;
            const float z = (v - mx) * inv_t;
            return std::exp(double(z));
        };
        auto prob_of = [&](int32_t tok) -> double {
            if (!(inv_Z > 0.0)) return (tok == best_id) ? 1.0 : 0.0;
            return scaled_weight(tok) * inv_Z;
        };
        auto draw_p = [&]() -> int32_t {
            if (!(inv_Z > 0.0)) return best_id;
            const double rem = muse_verify_detail::u01(rng) * Z;
            return fast_softmax_draw_bg(lp, V, mx, inv_t, cut_lg, rem, best_id, nullptr, 0);
        };
        if (k + 1 == n_blk) {
            emitted.push_back(draw_p());
            return;
        }
        const int32_t x = blk.tokens[k + 1];
        if (blk.has_proposal_q) {
            const size_t base = size_t(k) * size_t(MuseDraftBlock::kTopK);
            double q_sum = 0.0;
            for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
                const double qv = double(blk.node_q[base + j]);
                if (std::isfinite(qv) && qv > 0.0) q_sum += qv;
            }
            if (q_sum <= 1e-12 || !std::isfinite(q_sum)) {
                emitted.push_back(draw_p());
                return;
            }
            const double inv_q = 1.0 / q_sum;
            double q_x = 0.0;
            for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
                const double qv = double(blk.node_q[base + j]);
                if (std::isfinite(qv) && qv > 0.0 && blk.cand_ids[base + j] == x)
                    q_x += qv * inv_q;
            }
            const double p_x = prob_of(x);
            if (q_x > 0.0 && muse_verify_detail::u01(rng) < std::min(1.0, p_x / q_x)) {
                emitted.push_back(x);
                acc_toks.push_back(x);
                continue;
            }
            // Aggregate proposal q over unique candidate IDs.
            std::array<int32_t, MuseDraftBlock::kTopK> q_ids{};
            std::array<double, MuseDraftBlock::kTopK> q_pr{};
            uint32_t nq = 0;
            for (uint32_t j = 0; j < MuseDraftBlock::kTopK; ++j) {
                const double qv = double(blk.node_q[base + j]);
                if (!(std::isfinite(qv) && qv > 0.0)) continue;
                const int32_t id = blk.cand_ids[base + j];
                uint32_t f = 0;
                for (; f < nq; ++f) {
                    if (q_ids[f] == id) {
                        q_pr[f] += qv * inv_q;
                        break;
                    }
                }
                if (f == nq) {
                    q_ids[nq] = id;
                    q_pr[nq] = qv * inv_q;
                    ++nq;
                }
            }
            // Residual r(t) = max(0, p(t) - q(t)) in unnormalized exp-weight units:
            // q-support tokens get max(0, w(t) - Z*q(t)); all other tokens keep w(t).
            std::array<int32_t, MuseDraftBlock::kTopK> q_skip_ids{};
            uint32_t n_skip = 0;
            std::array<int32_t, MuseDraftBlock::kTopK> res_ids{};
            std::array<double, MuseDraftBlock::kTopK> res_w{};
            uint32_t n_res = 0;
            double sum_min = 0.0;
            for (uint32_t u = 0; u < nq; ++u) {
                const int32_t id = q_ids[u];
                const double w = scaled_weight(id);
                const double sub = std::min(w, Z * q_pr[u]);
                sum_min += sub;
                const double rw = w - sub;
                if (rw > 0.0) {
                    res_ids[n_res] = id;
                    res_w[n_res] = rw;
                    ++n_res;
                }
                if (id >= 0 && size_t(id) < V) q_skip_ids[n_skip++] = id;
            }
            std::sort(q_skip_ids.begin(), q_skip_ids.begin() + static_cast<long>(n_skip));
            const double total_res_w = Z - sum_min;
            const double s_res = total_res_w * inv_Z;
            if (!(s_res > 1e-12) || !std::isfinite(s_res)) {
                emitted.push_back(draw_p());
                return;
            }
            double u = muse_verify_detail::u01(rng) * total_res_w;
            int32_t chosen = -1;
            for (uint32_t i = 0; i < n_res; ++i) {
                if (u < res_w[i]) {
                    chosen = res_ids[i];
                    break;
                }
                u -= res_w[i];
            }
            if (chosen < 0) {
                chosen = fast_softmax_draw_bg(lp, V, mx, inv_t, cut_lg, u, best_id,
                                              n_skip ? q_skip_ids.data() : nullptr, int(n_skip));
            }
            emitted.push_back(chosen);
            return;
        } else {
            const double p_x = prob_of(x);
            if (muse_verify_detail::u01(rng) < p_x) {
                emitted.push_back(x);
                acc_toks.push_back(x);
                continue;
            }
            const double rem_mass = 1.0 - p_x;
            if (rem_mass > 1e-12) {
                const double w_x = scaled_weight(x);
                const double denom = Z - w_x;
                if (denom > 0.0 && std::isfinite(denom)) {
                    const int32_t skip_id = x;
                    const double u = muse_verify_detail::u01(rng) * denom;
                    emitted.push_back(fast_softmax_draw_bg(lp, V, mx, inv_t, cut_lg, u, best_id,
                                                           &skip_id, 1));
                } else {
                    emitted.push_back(draw_p());
                }
            } else {
                emitted.push_back(draw_p());
            }
            return;
        }
    }
}

template <typename RowFetcher>
inline void muse_verify_sampled(const MuseDraftBlock& blk, RowFetcher&& fetch_row, size_t V,
                                const SamplingParams& sp, std::mt19937_64& rng,
                                std::vector<int32_t>& acc_toks, std::vector<int32_t>& emitted) {
    if (blk.count == 0) {
        acc_toks.clear();
        emitted.clear();
        return;
    }
    const uint32_t n_blk = std::min(blk.count, MuseDraftBlock::kMaxBlock);
    if (sp.greedy()) {
        acc_toks = {blk.tokens[0]};
        emitted.clear();
        for (uint32_t k = 0; k < n_blk; ++k) {
            const float* lp = fetch_row(k);
            const int32_t tok = fast_max_and_argmax(lp, V).second;
            emitted.push_back(tok);
            if (k + 1 < n_blk && tok == blk.tokens[k + 1]) {
                acc_toks.push_back(tok);
                continue;
            }
            break;
        }
        return;
    }
    if (sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f) {
        muse_verify_sampled_pure_temp(blk, fetch_row, V, sp, rng, acc_toks, emitted);
        return;
    }
    muse_verify_sampled_dist(
        blk,
        [&](uint32_t k) { return build_target_dist(fetch_row(k), V, sp); },
        rng, acc_toks, emitted);
}

// Exact sampled speculative verification from on-device Top-64 certificate rows.
// Top64RowGetter(k) returns a duck-typed row with fields:
//   ids (int32 array/span), logits (float array/span), count (<=64), max_bound,
//   max_scaled, sum_exp, valid.
// RowFallbackFn(k) returns the full-vocab const float* row used when the certificate misses.
template <typename Top64RowGetter, typename RowFallbackFn>
inline void muse_verify_sampled_top64(const MuseDraftBlock& blk, Top64RowGetter&& get_top64,
                                      RowFallbackFn&& fallback_row, size_t V,
                                      const SamplingParams& sp, std::mt19937_64& rng,
                                      std::vector<int32_t>& acc_toks, std::vector<int32_t>& emitted) {
    if (blk.count == 0) {
        acc_toks.clear();
        emitted.clear();
        return;
    }
    const uint32_t n_blk = std::min(blk.count, MuseDraftBlock::kMaxBlock);
    if (sp.greedy()) {
        acc_toks = {blk.tokens[0]};
        emitted.clear();
        for (uint32_t k = 0; k < n_blk; ++k) {
            int32_t tok = 0;
            bool certified = false;
            auto&& row = get_top64(k);
            if (row.valid && row.count > 0 && row.count <= 64 &&
                row.logits[0] > row.max_bound) {
                tok = static_cast<int32_t>(row.ids[0]);
                certified = true;
            }
            if (!certified) tok = fast_max_and_argmax(fallback_row(k), V).second;
            emitted.push_back(tok);
            if (k + 1 < n_blk && tok == blk.tokens[k + 1]) {
                acc_toks.push_back(tok);
                continue;
            }
            break;
        }
        return;
    }
    if (sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f) {
        muse_verify_sampled_pure_temp(
            blk, [&](uint32_t k) -> const float* { return fallback_row(k); },
            V, sp, rng, acc_toks, emitted);
        return;
    }
    muse_verify_sampled_dist(
        blk,
        [&](uint32_t k) {
            auto&& row = get_top64(k);
            std::vector<std::pair<int32_t, double>> dist;
            if (muse_verify_detail::top64_cert_dist(row, sp, dist)) return dist;
            return build_target_dist(fallback_row(k), V, sp);
        },
        rng, acc_toks, emitted);
}

}  // namespace g2e::server
