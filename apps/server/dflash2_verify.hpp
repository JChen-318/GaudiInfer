// Shared lossless Eq.11 tree rejection-sampling verification helpers for DFlash2 (Qwen4-MoE & Qwen4-Exp).
#pragma once

#include "common.hpp"
#include "g2e/qwen4_dflash2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace g2e::server {

// 100% lossless Eq.11 multi-child without-replacement recursive residual rejection sampling for on-device Top-64 (0 < top_k <= 64).
template <typename DistBuilder>
inline void q4e_eq11_verify_tree_dist(const Qwen4ExpDFlash2::Draft16Output& d16, DistBuilder&& build_dist,
                                      std::mt19937_64& rng,
                                      std::vector<int32_t>& acc_path, std::vector<int32_t>& acc_toks,
                                      std::vector<int32_t>& emitted, int32_t N = 16) {
    if (N > 16) N = 16;
    std::array<std::vector<int32_t>, 16> children{};
    for (int32_t n = 1; n < N; ++n) {
        const int32_t p = d16.par[size_t(n)];
        if (p >= 0 && p < N && d16.rank[size_t(n)] < 100) children[size_t(p)].push_back(n);
    }
    for (auto& ch : children) {
        std::sort(ch.begin(), ch.end(), [&](int32_t a, int32_t b) {
            if (d16.rank[size_t(a)] != d16.rank[size_t(b)]) return d16.rank[size_t(a)] < d16.rank[size_t(b)];
            return a < b;
        });
    }
    acc_path.clear();
    acc_toks.clear();
    emitted.clear();
    acc_path.push_back(0);
    acc_toks.push_back(d16.tokens[0]);

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int32_t cur = 0;
    while (true) {
        const auto& ch = children[size_t(cur)];
        const uint32_t slot = d16.depth[size_t(cur)];
        auto p_rem = build_dist(cur);
        if (ch.empty()) {
            emitted.push_back(draw_dist(p_rem, rng));
            return;
        }
        int32_t accepted_child = -1;
        if (d16.has_eq11_q && (d16.per_node_cands || slot < d16.s_max)) {
            std::array<int32_t, 16> q_id{};
            std::array<double, 16> q_val{};
            std::array<bool, 16> q_alive{};
            for (int k = 0; k < 16; ++k) {
                q_id[size_t(k)] = d16.per_node_cands ? d16.node_cands[size_t(cur) * 16 + size_t(k)]
                                                     : d16.cands[size_t(slot) * 16 + size_t(k)];
                const double v = double(d16.node_q[size_t(cur) * 16 + size_t(k)]);
                q_val[size_t(k)] = v > 0.0 ? v : 0.0;
                q_alive[size_t(k)] = (q_val[size_t(k)] > 0.0);
            }
            std::vector<double> res(p_rem.size());
            for (int32_t c : ch) {
                const int32_t x = d16.tokens[size_t(c)];
                if (cur == 0 && d16.root_alt_child == c) {
                    double alt_sum = 0.0;
                    for (int k = 0; k < 16; ++k) if (d16.root_alt_q[size_t(k)] > 0.0f) alt_sum += double(d16.root_alt_q[size_t(k)]);
                    if (alt_sum <= 1e-12) continue;
                    const double inv_a = 1.0 / alt_sum;
                    double q_x = 0.0;
                    for (int k = 0; k < 16; ++k)
                        if (d16.root_alt_cands[size_t(k)] == x && d16.root_alt_q[size_t(k)] > 0.0f) { q_x = double(d16.root_alt_q[size_t(k)]) * inv_a; break; }
                    double p_x = 0.0;
                    for (const auto& [tid, pr] : p_rem) if (tid == x) { p_x = pr; break; }
                    if (q_x > 0.0 && u01(rng) <= std::min(1.0, p_x / q_x)) {
                        accepted_child = c;
                        emitted.push_back(x);
                        break;
                    }
                    double s_res = 0.0;
                    for (size_t i = 0; i < p_rem.size(); ++i) {
                        const int32_t tid = p_rem[i].first;
                        double qt = 0.0;
                        for (int k = 0; k < 16; ++k)
                            if (d16.root_alt_cands[size_t(k)] == tid && d16.root_alt_q[size_t(k)] > 0.0f) { qt = double(d16.root_alt_q[size_t(k)]) * inv_a; break; }
                        res[i] = std::max(0.0, p_rem[i].second - qt);
                        s_res += res[i];
                    }
                    if (s_res > 1e-12) {
                        const double inv_s = 1.0 / s_res;
                        for (size_t i = 0; i < p_rem.size(); ++i) p_rem[i].second = res[i] * inv_s;
                    }
                    continue;
                }
                double q_sum = 0.0;
                for (int k = 0; k < 16; ++k) if (q_alive[size_t(k)]) q_sum += q_val[size_t(k)];
                if (q_sum <= 1e-12) break;
                const double inv_q = 1.0 / q_sum;
                double q_x = 0.0;
                for (int k = 0; k < 16; ++k) {
                    if (q_alive[size_t(k)] && q_id[size_t(k)] == x) { q_x = q_val[size_t(k)] * inv_q; break; }
                }
                double p_x = 0.0;
                for (const auto& [tid, pr] : p_rem) {
                    if (tid == x) { p_x = pr; break; }
                }
                if (q_x > 0.0 && u01(rng) <= std::min(1.0, p_x / q_x)) {
                    accepted_child = c;
                    emitted.push_back(x);
                    break;
                }
                double s_res = 0.0;
                for (size_t i = 0; i < p_rem.size(); ++i) {
                    const int32_t tid = p_rem[i].first;
                    double qt = 0.0;
                    for (int k = 0; k < 16; ++k) {
                        if (q_alive[size_t(k)] && q_id[size_t(k)] == tid) { qt = q_val[size_t(k)] * inv_q; break; }
                    }
                    res[i] = std::max(0.0, p_rem[i].second - qt);
                    s_res += res[i];
                }
                if (s_res > 1e-12) {
                    const double inv_s = 1.0 / s_res;
                    for (size_t i = 0; i < p_rem.size(); ++i) p_rem[i].second = res[i] * inv_s;
                }
                for (int k = 0; k < 16; ++k) {
                    if (q_id[size_t(k)] == x) q_alive[size_t(k)] = false;
                }
            }
        } else {
            std::array<int32_t, 16> seen{};
            int n_seen = 0;
            for (int32_t c : ch) {
                const int32_t x = d16.tokens[size_t(c)];
                bool dup = false;
                for (int k = 0; k < n_seen; ++k) if (seen[size_t(k)] == x) { dup = true; break; }
                if (dup) continue;
                seen[size_t(n_seen++)] = x;
                double p_x = 0.0;
                for (const auto& [tid, pr] : p_rem) {
                    if (tid == x) { p_x = pr; break; }
                }
                if (u01(rng) < p_x) {
                    accepted_child = c;
                    emitted.push_back(x);
                    break;
                }
                double s_res = 0.0;
                for (const auto& [tid, pr] : p_rem) if (tid != x) s_res += pr;
                if (s_res > 1e-12) {
                    const double inv_s = 1.0 / s_res;
                    for (auto& [tid, pr] : p_rem) pr = (tid == x) ? 0.0 : (pr * inv_s);
                } else {
                    break;
                }
            }
        }
        if (accepted_child >= 0) {
            acc_path.push_back(accepted_child);
            acc_toks.push_back(d16.tokens[size_t(accepted_child)]);
            cur = accepted_child;
            continue;
        }
        emitted.push_back(draw_dist(p_rem, rng));
        return;
    }
}

// 100% lossless Eq.11 multi-child without-replacement recursive residual rejection sampling for 0Tr-FGCB-Tree (N=16 or N=8).
template <typename RowFetcher>
inline void q4e_eq11_verify_tree(const Qwen4ExpDFlash2::Draft16Output& d16, RowFetcher&& fetch_row,
                                 size_t V, const SamplingParams& sp, std::mt19937_64& rng,
                                 std::vector<int32_t>& acc_path, std::vector<int32_t>& acc_toks,
                                 std::vector<int32_t>& emitted, int32_t N = 16) {
    if (N > 16) N = 16;
    std::array<std::vector<int32_t>, 16> children{};
    for (int32_t n = 1; n < N; ++n) {
        const int32_t p = d16.par[size_t(n)];
        if (p >= 0 && p < N && d16.rank[size_t(n)] < 100) children[size_t(p)].push_back(n);
    }
    for (auto& ch : children) {
        std::sort(ch.begin(), ch.end(), [&](int32_t a, int32_t b) {
            if (d16.rank[size_t(a)] != d16.rank[size_t(b)]) return d16.rank[size_t(a)] < d16.rank[size_t(b)];
            return a < b;
        });
    }
    acc_path.clear();
    acc_toks.clear();
    emitted.clear();
    acc_path.push_back(0);
    acc_toks.push_back(d16.tokens[0]);

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const bool pure_temp = !sp.greedy() && sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f;
    int32_t cur = 0;
    while (true) {
        const auto& ch = children[size_t(cur)];
        const uint32_t slot = d16.depth[size_t(cur)];
        if (pure_temp) {
            const float* lp = fetch_row(cur);
            const auto [mx, best_id] = fast_max_and_argmax(lp, V);
            const float inv_t = 1.0f / sp.temperature;
            const float cut_lg = mx - 30.0f * sp.temperature;
            const double Z = fast_softmax_sum_collect(lp, V, mx, inv_t, cut_lg, 1e30f, nullptr);
            const double inv_Z = (Z > 0.0) ? (1.0 / Z) : 0.0;
            std::array<int32_t, 32> u_id{};
            std::array<double, 32> p_cand{};
            int M = 0;
            auto add_tracked = [&](int32_t tid) -> int {
                if (tid < 0 || size_t(tid) >= V) return -1;
                for (int m = 0; m < M; ++m) if (u_id[size_t(m)] == tid) return m;
                if (M >= 32) return -1;
                u_id[size_t(M)] = tid;
                const float v = lp[size_t(tid)];
                p_cand[size_t(M)] = (inv_Z > 0.0 && v > cut_lg) ? std::exp(double((v - mx) * inv_t)) * inv_Z : 0.0;
                return M++;
            };
            for (int32_t c : ch) add_tracked(d16.tokens[size_t(c)]);
            std::array<int32_t, 16> q_id{};
            std::array<double, 16> q_val{};
            std::array<bool, 16> q_alive{};
            std::array<int, 16> q_u{};
            const bool use_eq11 = d16.has_eq11_q && (d16.per_node_cands || slot < d16.s_max) && !ch.empty();
            if (use_eq11) {
                for (int k = 0; k < 16; ++k) {
                    q_id[size_t(k)] = d16.per_node_cands ? d16.node_cands[size_t(cur) * 16 + size_t(k)]
                                                         : d16.cands[size_t(slot) * 16 + size_t(k)];
                    const double v = double(d16.node_q[size_t(cur) * 16 + size_t(k)]);
                    q_val[size_t(k)] = v > 0.0 ? v : 0.0;
                    q_alive[size_t(k)] = (q_val[size_t(k)] > 0.0);
                    q_u[size_t(k)] = q_alive[size_t(k)] ? add_tracked(q_id[size_t(k)]) : -1;
                }
            }
            double cand_sum = 0.0;
            for (int m = 0; m < M; ++m) cand_sum += p_cand[size_t(m)];
            double bg_scale = inv_Z;
            double bg_mass = std::max(0.0, 1.0 - cand_sum);

            auto draw_pure = [&]() -> int32_t {
                if (!(inv_Z > 0.0)) return best_id;
                double u = u01(rng);
                for (int m = 0; m < M; ++m) {
                    u -= p_cand[size_t(m)];
                    if (u <= 0.0) return u_id[size_t(m)];
                }
                if (bg_scale > 0.0 && bg_mass > 0.0) {
                    std::array<int32_t, 32> skip_sorted{};
                    for (int m = 0; m < M; ++m) skip_sorted[size_t(m)] = u_id[size_t(m)];
                    std::sort(skip_sorted.begin(), skip_sorted.begin() + M);
                    return fast_softmax_draw_bg(lp, V, mx, inv_t, cut_lg, u / bg_scale, best_id, skip_sorted.data(), M);
                }
                return (M > 0) ? u_id[size_t(M - 1)] : best_id;
            };

            if (ch.empty()) {
                emitted.push_back(draw_pure());
                return;
            }
            int32_t accepted_child = -1;
            if (use_eq11) {
                std::array<double, 32> res{};
                for (int32_t c : ch) {
                    const int32_t x = d16.tokens[size_t(c)];
                    double q_sum = 0.0;
                    for (int k = 0; k < 16; ++k) if (q_alive[size_t(k)]) q_sum += q_val[size_t(k)];
                    if (q_sum <= 1e-12) break;
                    const double inv_q = 1.0 / q_sum;
                    double q_x = 0.0;
                    for (int k = 0; k < 16; ++k) {
                        if (q_alive[size_t(k)] && q_id[size_t(k)] == x) { q_x = q_val[size_t(k)] * inv_q; break; }
                    }
                    double p_x = 0.0;
                    for (int m = 0; m < M; ++m) if (u_id[size_t(m)] == x) { p_x = p_cand[size_t(m)]; break; }
                    if (q_x > 0.0 && u01(rng) <= std::min(1.0, p_x / q_x)) {
                        accepted_child = c;
                        emitted.push_back(x);
                        break;
                    }
                    std::array<double, 32> q_u_val{};
                    for (int k = 0; k < 16; ++k) {
                        if (q_alive[size_t(k)] && q_u[size_t(k)] >= 0) q_u_val[size_t(q_u[size_t(k)])] = q_val[size_t(k)] * inv_q;
                    }
                    double s_res = bg_mass;
                    for (int m = 0; m < M; ++m) {
                        res[size_t(m)] = std::max(0.0, p_cand[size_t(m)] - q_u_val[size_t(m)]);
                        s_res += res[size_t(m)];
                    }
                    if (s_res > 1e-12) {
                        const double inv_s = 1.0 / s_res;
                        for (int m = 0; m < M; ++m) p_cand[size_t(m)] = res[size_t(m)] * inv_s;
                        bg_scale *= inv_s;
                        bg_mass *= inv_s;
                    }
                    for (int k = 0; k < 16; ++k) if (q_id[size_t(k)] == x) q_alive[size_t(k)] = false;
                }
            } else {
                std::array<int32_t, 16> seen{};
                int n_seen = 0;
                for (int32_t c : ch) {
                    const int32_t x = d16.tokens[size_t(c)];
                    bool dup = false;
                    for (int k = 0; k < n_seen; ++k) if (seen[size_t(k)] == x) { dup = true; break; }
                    if (dup) continue;
                    seen[size_t(n_seen++)] = x;
                    int mx_idx = -1;
                    for (int m = 0; m < M; ++m) if (u_id[size_t(m)] == x) { mx_idx = m; break; }
                    const double p_x = (mx_idx >= 0) ? p_cand[size_t(mx_idx)] : 0.0;
                    if (u01(rng) < p_x) {
                        accepted_child = c;
                        emitted.push_back(x);
                        break;
                    }
                    if (mx_idx >= 0) {
                        p_cand[size_t(mx_idx)] = 0.0;
                        double s_res = bg_mass;
                        for (int m = 0; m < M; ++m) s_res += p_cand[size_t(m)];
                        if (s_res > 1e-12) {
                            const double inv_s = 1.0 / s_res;
                            for (int m = 0; m < M; ++m) p_cand[size_t(m)] *= inv_s;
                            bg_scale *= inv_s;
                            bg_mass *= inv_s;
                        } else {
                            break;
                        }
                    }
                }
            }
            if (accepted_child >= 0) {
                acc_path.push_back(accepted_child);
                acc_toks.push_back(d16.tokens[size_t(accepted_child)]);
                cur = accepted_child;
                continue;
            }
            emitted.push_back(draw_pure());
            return;
        }
        auto p_rem = build_target_dist(fetch_row(cur), V, sp);
        if (ch.empty()) {
            emitted.push_back(draw_dist(p_rem, rng));
            return;
        }
        int32_t accepted_child = -1;
        if (d16.has_eq11_q && (d16.per_node_cands || slot < d16.s_max)) {
            std::array<int32_t, 16> q_id{};
            std::array<double, 16> q_val{};
            std::array<bool, 16> q_alive{};
            for (int k = 0; k < 16; ++k) {
                q_id[size_t(k)] = d16.per_node_cands ? d16.node_cands[size_t(cur) * 16 + size_t(k)]
                                                     : d16.cands[size_t(slot) * 16 + size_t(k)];
                const double v = double(d16.node_q[size_t(cur) * 16 + size_t(k)]);
                q_val[size_t(k)] = v > 0.0 ? v : 0.0;
                q_alive[size_t(k)] = (q_val[size_t(k)] > 0.0);
            }
            std::vector<double> res(p_rem.size());
            for (int32_t c : ch) {
                const int32_t x = d16.tokens[size_t(c)];
                double q_sum = 0.0;
                for (int k = 0; k < 16; ++k) if (q_alive[size_t(k)]) q_sum += q_val[size_t(k)];
                if (q_sum <= 1e-12) break;
                const double inv_q = 1.0 / q_sum;
                double q_x = 0.0;
                for (int k = 0; k < 16; ++k) {
                    if (q_alive[size_t(k)] && q_id[size_t(k)] == x) { q_x = q_val[size_t(k)] * inv_q; break; }
                }
                double p_x = 0.0;
                for (const auto& [tid, pr] : p_rem) {
                    if (tid == x) { p_x = pr; break; }
                }
                if (q_x > 0.0 && u01(rng) <= std::min(1.0, p_x / q_x)) {
                    accepted_child = c;
                    emitted.push_back(x);
                    break;
                }
                double s_res = 0.0;
                for (size_t i = 0; i < p_rem.size(); ++i) {
                    const int32_t tid = p_rem[i].first;
                    double qt = 0.0;
                    for (int k = 0; k < 16; ++k) {
                        if (q_alive[size_t(k)] && q_id[size_t(k)] == tid) { qt = q_val[size_t(k)] * inv_q; break; }
                    }
                    res[i] = std::max(0.0, p_rem[i].second - qt);
                    s_res += res[i];
                }
                if (s_res > 1e-12) {
                    const double inv_s = 1.0 / s_res;
                    for (size_t i = 0; i < p_rem.size(); ++i) p_rem[i].second = res[i] * inv_s;
                }
                for (int k = 0; k < 16; ++k) {
                    if (q_id[size_t(k)] == x) q_alive[size_t(k)] = false;
                }
            }
        } else {
            std::array<int32_t, 16> seen{};
            int n_seen = 0;
            for (int32_t c : ch) {
                const int32_t x = d16.tokens[size_t(c)];
                bool dup = false;
                for (int k = 0; k < n_seen; ++k) if (seen[size_t(k)] == x) { dup = true; break; }
                if (dup) continue;
                seen[size_t(n_seen++)] = x;
                double p_x = 0.0;
                for (const auto& [tid, pr] : p_rem) {
                    if (tid == x) { p_x = pr; break; }
                }
                if (u01(rng) < p_x) {
                    accepted_child = c;
                    emitted.push_back(x);
                    break;
                }
                double s_res = 0.0;
                for (const auto& [tid, pr] : p_rem) if (tid != x) s_res += pr;
                if (s_res > 1e-12) {
                    const double inv_s = 1.0 / s_res;
                    for (auto& [tid, pr] : p_rem) pr = (tid == x) ? 0.0 : (pr * inv_s);
                } else {
                    break;
                }
            }
        }
        if (accepted_child >= 0) {
            acc_path.push_back(accepted_child);
            acc_toks.push_back(d16.tokens[size_t(accepted_child)]);
            cur = accepted_child;
            continue;
        }
        emitted.push_back(draw_dist(p_rem, rng));
        return;
    }
}

}  // namespace g2e::server
