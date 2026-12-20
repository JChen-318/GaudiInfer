// Shared OpenAI-compatible HTTP frontend, AVX2 vectorized sampler, and CLI option parser.
#include "common.hpp"

#include "g2e/inkling_parser.hpp"
#include "g2e/mistral_parser.hpp"
#include "g2e/muse15_parser.hpp"
#include "g2e/qwen3_parser.hpp"
#include "httplib/httplib.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <sstream>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace g2e::server {

std::string error_json(const std::string& msg, const std::string& type, int code) {
    ojson e;
    e["error"] = {{"message", msg}, {"type", type}, {"param", nullptr}, {"code", code}};
    return e.dump();
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// ---- Fast exact vectorized softmax helpers (AVX2+FMA on x86_64, scalar fallback elsewhere) --------------------
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
namespace {
static inline bool has_avx2_fma() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

__attribute__((target("avx2,fma")))
static inline __m256 avx2_expf_neg(__m256 x) {
    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.42860676533018705e-6f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2k);
}

__attribute__((target("avx2,fma")))
static inline double avx2_hsum8(__m256 v) {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    return (double(tmp[0]) + double(tmp[1])) + (double(tmp[2]) + double(tmp[3])) +
           (double(tmp[4]) + double(tmp[5])) + (double(tmp[6]) + double(tmp[7]));
}

__attribute__((target("avx2,fma")))
static std::pair<float, int32_t> fast_max_avx2(const float* lp, size_t V) {
    __m256 vmax = _mm256_set1_ps(lp[0]);
    size_t i = 0;
    for (; i + 32 <= V; i += 32) {
        __m256 m0 = _mm256_max_ps(_mm256_loadu_ps(lp + i),      _mm256_loadu_ps(lp + i + 8));
        __m256 m1 = _mm256_max_ps(_mm256_loadu_ps(lp + i + 16), _mm256_loadu_ps(lp + i + 24));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(m0, m1));
    }
    alignas(32) float mb[8];
    _mm256_store_ps(mb, vmax);
    float mx = mb[0];
    for (int k = 1; k < 8; ++k) if (mb[k] > mx) mx = mb[k];
    for (; i < V; ++i) if (lp[i] > mx) mx = lp[i];
    const __m256 vmx = _mm256_set1_ps(mx);
    for (size_t j = 0; j + 8 <= V; j += 8) {
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lp + j), vmx, _CMP_EQ_OQ));
        if (__builtin_expect(mask != 0, 0)) return {mx, int32_t(j + size_t(__builtin_ctz(uint32_t(mask))))};
    }
    for (size_t j = V & ~size_t(7); j < V; ++j) if (lp[j] == mx) return {mx, int32_t(j)};
    return {mx, 0};
}

__attribute__((target("avx2,fma")))
static double softmax_sum_collect_avx2(const float* lp, size_t V, float mx, float inv_t,
                                       float cut_lg, float hi_lg,
                                       std::vector<std::pair<float, int32_t>>* hi_out) {
    const __m256 v_mx    = _mm256_set1_ps(mx);
    const __m256 v_inv_t = _mm256_set1_ps(inv_t);
    const __m256 v_cut   = _mm256_set1_ps(cut_lg);
    const __m256 v_hi    = _mm256_set1_ps(hi_lg);
    const __m256 v_m30   = _mm256_set1_ps(-30.0f);
    double Z = 0.0;
    size_t i = 0;
    while (i + 8 <= V) {
        const size_t blk_end = std::min(V & ~size_t(7), i + 2048);
        __m256 vsum = _mm256_setzero_ps();
        for (; i < blk_end; i += 8) {
            const __m256 v = _mm256_loadu_ps(lp + i);
            const __m256 m_cut = _mm256_cmp_ps(v, v_cut, _CMP_GT_OQ);
            if (__builtin_expect(_mm256_movemask_ps(m_cut) == 0, 0)) continue;
            const __m256 z = _mm256_mul_ps(_mm256_sub_ps(v, v_mx), v_inv_t);
            const __m256 e = _mm256_and_ps(avx2_expf_neg(_mm256_max_ps(z, v_m30)), m_cut);
            vsum = _mm256_add_ps(vsum, e);
            if (hi_out) {
                uint32_t hm = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(v, v_hi, _CMP_GT_OQ)));
                if (__builtin_expect(hm != 0u, 0)) {
                    while (hm) {
                        const uint32_t b = uint32_t(__builtin_ctz(hm));
                        hm &= hm - 1u;
                        hi_out->push_back({(lp[i + b] - mx) * inv_t, int32_t(i + b)});
                    }
                }
            }
        }
        Z += avx2_hsum8(vsum);
    }
    for (; i < V; ++i) {
        const float v = lp[i];
        if (v > cut_lg) {
            const float z = (v - mx) * inv_t;
            Z += std::exp(double(z));
            if (hi_out && v > hi_lg) hi_out->push_back({z, int32_t(i)});
        }
    }
    return Z;
}

__attribute__((target("avx2,fma")))
static int32_t softmax_draw_bg_avx2(const float* lp, size_t V, float mx, float inv_t, float cut_lg,
                                    double rem, int32_t fallback, const int32_t* skip_sorted, int n_skip) {
    const __m256 v_mx    = _mm256_set1_ps(mx);
    const __m256 v_inv_t = _mm256_set1_ps(inv_t);
    const __m256 v_cut   = _mm256_set1_ps(cut_lg);
    const __m256 v_m30   = _mm256_set1_ps(-30.0f);
    int sp = 0;
    int32_t last_ok = fallback;
    size_t i = 0;
    for (; i + 8 <= V; i += 8) {
        const __m256 v = _mm256_loadu_ps(lp + i);
        const __m256 m_cut = _mm256_cmp_ps(v, v_cut, _CMP_GT_OQ);
        const int cm = _mm256_movemask_ps(m_cut);
        if (__builtin_expect(cm == 0, 0)) {
            while (sp < n_skip && skip_sorted[sp] < int32_t(i + 8)) ++sp;
            continue;
        }
        const __m256 z = _mm256_mul_ps(_mm256_sub_ps(v, v_mx), v_inv_t);
        const __m256 e = _mm256_and_ps(avx2_expf_neg(_mm256_max_ps(z, v_m30)), m_cut);
        const bool has_skip = (sp < n_skip && skip_sorted[sp] < int32_t(i + 8));
        if (!has_skip) {
            const double cs = avx2_hsum8(e);
            if (rem > cs) {
                rem -= cs;
                last_ok = int32_t(i + 7);
                continue;
            }
        }
        alignas(32) float ev[8];
        _mm256_store_ps(ev, e);
        for (int b = 0; b < 8; ++b) {
            const int32_t idx = int32_t(i + size_t(b));
            if (sp < n_skip && skip_sorted[sp] == idx) { ++sp; continue; }
            if (cm & (1 << b)) {
                last_ok = idx;
                rem -= double(ev[b]);
                if (rem <= 0.0) return idx;
            }
        }
    }
    for (; i < V; ++i) {
        const int32_t idx = int32_t(i);
        if (sp < n_skip && skip_sorted[sp] == idx) { ++sp; continue; }
        if (lp[i] > cut_lg) {
            last_ok = idx;
            rem -= std::exp(double((lp[i] - mx) * inv_t));
            if (rem <= 0.0) return idx;
        }
    }
    return last_ok;
}
}  // namespace
#endif

std::pair<float, int32_t> fast_max_and_argmax(const float* lp, size_t V) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx2_fma()) return fast_max_avx2(lp, V);
#endif
    float mx = lp[0];
    int32_t best = 0;
    for (size_t i = 1; i < V; ++i) {
        if (lp[i] > mx) { mx = lp[i]; best = int32_t(i); }
    }
    return {mx, best};
}

double fast_softmax_sum_collect(const float* lp, size_t V, float mx, float inv_t,
                                float cut_lg, float hi_lg,
                                std::vector<std::pair<float, int32_t>>* hi_out) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx2_fma()) return softmax_sum_collect_avx2(lp, V, mx, inv_t, cut_lg, hi_lg, hi_out);
#endif
    double Z = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const float v = lp[i];
        if (v > cut_lg) {
            const float z = (v - mx) * inv_t;
            Z += std::exp(double(z));
            if (hi_out && v > hi_lg) hi_out->push_back({z, int32_t(i)});
        }
    }
    return Z;
}

int32_t fast_softmax_draw_bg(const float* lp, size_t V, float mx, float inv_t, float cut_lg,
                             double rem, int32_t fallback, const int32_t* skip_sorted, int n_skip) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx2_fma()) return softmax_draw_bg_avx2(lp, V, mx, inv_t, cut_lg, rem, fallback, skip_sorted, n_skip);
#endif
    int sp = 0;
    int32_t last_ok = fallback;
    for (size_t i = 0; i < V; ++i) {
        const int32_t idx = int32_t(i);
        if (sp < n_skip && skip_sorted[sp] == idx) { ++sp; continue; }
        if (lp[i] > cut_lg) {
            last_ok = idx;
            rem -= std::exp(double((lp[i] - mx) * inv_t));
            if (rem <= 0.0) return idx;
        }
    }
    return last_ok;
}

std::vector<std::pair<int32_t, double>> build_target_dist(const float* lg, size_t V, const SamplingParams& p) {
    if (p.greedy()) {
        return {{fast_max_and_argmax(lg, V).second, 1.0}};
    }
    const float inv_t = 1.0f / p.temperature;
    std::vector<std::pair<float, int32_t>> c;
    auto cmp = [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    if (p.top_k > 0 && size_t(p.top_k) <= 512 && size_t(p.top_k) < V) {
        const size_t K = size_t(p.top_k);
        std::vector<std::pair<float, int32_t>> h(K);
        for (size_t i = 0; i < K; ++i) h[i] = {lg[i], int32_t(i)};
        auto worse = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first < b.first || (a.first == b.first && a.second > b.second);
        };
        auto sift_down = [&](size_t pos) {
            const auto val = h[pos];
            while (true) {
                const size_t l = 2 * pos + 1;
                if (l >= K) break;
                const size_t r = l + 1;
                const size_t sm = (r < K && worse(h[r], h[l])) ? r : l;
                if (!worse(h[sm], val)) break;
                h[pos] = h[sm];
                pos = sm;
            }
            h[pos] = val;
        };
        for (size_t i = K / 2; i-- > 0;) sift_down(i);
        float thresh = h[0].first;
        for (size_t i = K; i < V; ++i) {
            const float v = lg[i];
            if (__builtin_expect(v > thresh, 0)) {
                h[0] = {v, int32_t(i)};
                sift_down(0);
                thresh = h[0].first;
            }
        }
        std::sort(h.begin(), h.end(), cmp);
        const float mx = h[0].first;
        c.reserve(K);
        for (const auto& [v, id] : h) {
            const float z = (v - mx) * inv_t;
            if (z > -30.f) c.push_back({z, id});
            else break;
        }
    } else {
        const auto [mx, best_id] = fast_max_and_argmax(lg, V);
        float cut_z = -30.f;
        if (p.top_k <= 0 && p.top_p >= 1.0f && p.min_p > 0.0f)
            cut_z = std::max(cut_z, std::log(p.min_p) - 1e-4f);
        const float cut_lg = mx + cut_z * p.temperature;
        if (p.top_k <= 0 && p.top_p < 1.0f) {
            auto finish_exact_topp = [&](double Z_total) -> std::vector<std::pair<int32_t, double>> {
                std::sort(c.begin(), c.end(), cmp);
                std::vector<double> pr(c.size());
                const double thr_p = double(p.top_p) * Z_total;
                double acc = 0.0;
                size_t n = c.size();
                for (size_t i = 0; i < c.size(); ++i) {
                    pr[i] = std::exp(double(c[i].first));
                    acc += pr[i];
                    if (acc >= thr_p) { n = i + 1; break; }
                }
                if (p.min_p > 0.0f) {
                    const double thr_m = double(p.min_p) * pr[0];
                    size_t m = 0;
                    while (m < n && pr[m] >= thr_m) ++m;
                    n = std::max<size_t>(m, 1);
                }
                double tot = 0.0;
                for (size_t i = 0; i < n; ++i) tot += pr[i];
                std::vector<std::pair<int32_t, double>> dist;
                dist.reserve(n);
                const double inv_tot = 1.0 / tot;
                for (size_t i = 0; i < n; ++i) dist.push_back({c[i].second, pr[i] * inv_tot});
                return dist;
            };
            c.reserve(512);
            const float hi_z1 = -8.0f;
            const double Z_total = fast_softmax_sum_collect(lg, V, mx, inv_t, cut_lg, mx + hi_z1 * p.temperature, &c);
            if (!(Z_total > 0.0)) return {{best_id, 1.0}};
            const double thr_p = double(p.top_p) * Z_total;
            const bool minp_ok1 = (p.min_p <= 0.0f || double(p.min_p) > std::exp(double(hi_z1)));
            if (minp_ok1 && !c.empty()) {
                double sum_hi = 0.0;
                for (const auto& [z, _] : c) sum_hi += std::exp(double(z));
                if (sum_hi >= thr_p) return finish_exact_topp(Z_total);
            }
            const float hi_z2 = -12.0f;
            const bool minp_ok2 = (p.min_p <= 0.0f || double(p.min_p) > std::exp(double(hi_z2)));
            if (minp_ok2) {
                c.clear();
                const float hi_lg2 = mx + hi_z2 * p.temperature;
                double sum_hi = 0.0;
                for (size_t i = 0; i < V; ++i) {
                    if (__builtin_expect(lg[i] > hi_lg2, 0)) {
                        const float z = (lg[i] - mx) * inv_t;
                        c.push_back({z, int32_t(i)});
                        sum_hi += std::exp(double(z));
                    }
                }
                if (!c.empty() && sum_hi >= thr_p) return finish_exact_topp(Z_total);
            }
            c.clear();
        }
        c.reserve(4096);
        for (size_t i = 0; i < V; ++i) {
            if (lg[i] > cut_lg) c.push_back({(lg[i] - mx) * inv_t, int32_t(i)});
        }
        if (c.empty()) return {{best_id, 1.0}};
        if (p.top_k > 0 && size_t(p.top_k) < c.size()) {
            std::nth_element(c.begin(), c.begin() + long(p.top_k), c.end(), cmp);
            c.resize(size_t(p.top_k));
        }
        std::sort(c.begin(), c.end(), cmp);
    }
    if (c.empty()) return {{0, 1.0}};
    double sum = 0;
    std::vector<double> pr(c.size());
    for (size_t i = 0; i < c.size(); ++i) sum += pr[i] = std::exp(double(c[i].first));
    size_t n = c.size();
    if (p.top_p < 1.0f) {
        double acc = 0;
        for (size_t i = 0; i < c.size(); ++i) {
            acc += pr[i] / sum;
            if (acc >= p.top_p) { n = i + 1; break; }
        }
    }
    if (p.min_p > 0.0f) {
        const double thr = p.min_p * pr[0];
        size_t m = 0;
        while (m < n && pr[m] >= thr) ++m;
        n = std::max<size_t>(m, 1);
    }
    double tot = 0;
    for (size_t i = 0; i < n; ++i) tot += pr[i];
    std::vector<std::pair<int32_t, double>> dist;
    dist.reserve(n);
    const double inv_tot = 1.0 / tot;
    for (size_t i = 0; i < n; ++i) dist.push_back({c[i].second, pr[i] * inv_tot});
    return dist;
}

int32_t draw_dist(const std::vector<std::pair<int32_t, double>>& dist, std::mt19937_64& rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (const auto& [id, pr] : dist) {
        u -= pr;
        if (u <= 0.0) return id;
    }
    return dist.back().first;
}

int32_t sample_logits(const std::vector<float>& lg, const SamplingParams& p, std::mt19937_64& rng) {
    if (p.greedy()) return fast_max_and_argmax(lg.data(), lg.size()).second;
    if (p.top_k <= 0 && p.top_p >= 1.0f && p.min_p <= 0.0f) {
        const size_t V = lg.size();
        const float* lp = lg.data();
        const auto [mx, best] = fast_max_and_argmax(lp, V);
        const float inv_t = 1.0f / p.temperature;
        const float cut_lg = mx - 30.0f * p.temperature;
        const double Z = fast_softmax_sum_collect(lp, V, mx, inv_t, cut_lg, 1e30f, nullptr);
        if (!(Z > 0.0)) return best;
        const double rem = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * Z;
        return fast_softmax_draw_bg(lp, V, mx, inv_t, cut_lg, rem, best, nullptr, 0);
    }
    return draw_dist(build_target_dist(lg.data(), lg.size(), p), rng);
}

uint64_t job_image_salt(const Job& job) {
    uint64_t salt = 0;
    for (const auto& im : job.images) {
        uint64_t hh = 0x9e3779b97f4a7c15ull ^ (uint64_t(im.grid_h) << 32 | im.grid_w);
        const auto* wds = reinterpret_cast<const uint32_t*>(im.patches.data());
        for (size_t i = 0; i < im.patches.size(); ++i) hh = (hh ^ wds[i]) * 0x100000001b3ull;
        if (im.has_content_hash)
            for (uint8_t b : im.content_hash) hh = (hh ^ uint64_t(b)) * 0x100000001b3ull;
        salt = (salt ^ hh) * 0xff51afd7ed558ccdull;
    }
    return salt;
}

namespace {

SamplingParams decode_sampling(const ServerBackend& S, const ojson& req, uint32_t prompt_len) {
    SamplingParams p;
    auto num = [&](const char* k, double dflt) {
        if (req.contains(k) && !req[k].is_null()) return req[k].get<double>();
        if (S.gen_defaults.contains(k)) return S.gen_defaults[k].get<double>();
        return dflt;
    };
    p.temperature = float(num("temperature", 1.0));
    p.top_p = float(num("top_p", 1.0));
    p.top_k = int(num("top_k", 0));
    if (p.top_k < 0) p.top_k = 0;
    p.min_p = float(num("min_p", 0.0));
    if (req.contains("seed") && !req["seed"].is_null()) p.seed = req["seed"].get<int64_t>();
    if (req.contains("stop_token_ids") && req["stop_token_ids"].is_array())
        for (auto& t : req["stop_token_ids"]) p.stop_token_ids.push_back(t.get<int32_t>());
    p.ignore_eos = req.value("ignore_eos", false);
    const uint32_t room = S.opt.max_model_len > prompt_len ? S.opt.max_model_len - prompt_len : 0;
    int64_t mt = -1;
    for (const char* k : {"max_completion_tokens", "max_tokens"})
        if (req.contains(k) && !req[k].is_null()) { mt = req[k].get<int64_t>(); break; }
    if (prompt_len >= S.opt.max_model_len)
        throw HttpError(400, "This model's maximum context length is " + std::to_string(S.opt.max_model_len) +
                                 " tokens. However, your request has " + std::to_string(prompt_len) +
                                 " input tokens. Please reduce the length of the input messages.");
    if (mt == -1) {
        p.max_tokens = room;
    } else {
        if (mt < 1) throw HttpError(400, "max_tokens must be at least 1, got " + std::to_string(mt) + ".");
        if (uint64_t(mt) > room)
            throw HttpError(400, "This model's maximum context length is " + std::to_string(S.opt.max_model_len) +
                                     " tokens. However, you requested " + std::to_string(prompt_len + mt) + " tokens (" +
                                     std::to_string(prompt_len) + " in the messages, " + std::to_string(mt) +
                                     " in the completion). Please reduce the length of the messages or completion.");
        p.max_tokens = uint32_t(mt);
    }
    return p;
}

VisionImage load_image_url(const ServerBackend& S, const std::string& url) {
    static const std::string b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (url.rfind("data:", 0) != 0)
        throw HttpError(400, "only data: image URLs (base64) are supported by this server");
    const size_t comma = url.find(',');
    if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
        throw HttpError(400, "image data URL must be base64-encoded");
    std::vector<uint8_t> bytes;
    bytes.reserve((url.size() - comma) * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = comma + 1; i < url.size(); ++i) {
        const char c = url[i];
        if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        const auto v = b64.find(c == '-' ? '+' : c == '_' ? '/' : c);
        if (v == std::string::npos) throw HttpError(400, "invalid base64 in the image data URL");
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back(uint8_t((acc >> bits) & 0xFF));
        }
    }
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    try {
        rgb = decode_image(bytes.data(), bytes.size(), w, h);
    } catch (const std::exception& e) {
        throw HttpError(400, e.what());
    }
    return S.preprocess_rgb(rgb.data(), w, h);
}

std::vector<std::string> stop_strings(const ojson& req) {
    std::vector<std::string> s;
    if (req.contains("stop")) {
        if (req["stop"].is_string()) s.push_back(req["stop"]);
        else if (req["stop"].is_array()) for (auto& x : req["stop"]) s.push_back(x);
    }
    s.erase(std::remove(s.begin(), s.end(), std::string()), s.end());
    return s;
}

ojson chat_vars(const ServerBackend& S, const ojson& req, std::vector<std::string>* images = nullptr) {
    if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].empty())
        throw HttpError(400, "messages must be a non-empty list");
    ojson msgs = ojson::array();
    for (auto m : req["messages"]) {
        if (m.contains("content") && m["content"].is_array()) {
            for (auto& part : m["content"]) {
                const std::string type = part.value("type", "text");
                if (type == "image_url" || type == "image") {
                    if (!S.has_vision()) throw HttpError(400, "this server was started without image input (--vision-pack)");
                    std::string url;
                    if (part.contains("image_url") && !part["image_url"].is_null()) {
                        const auto& iu = part["image_url"];
                        url = iu.is_string() ? iu.get<std::string>() : (iu.is_object() ? iu.value("url", "") : "");
                    } else if (part.contains("image") && part["image"].is_string()) {
                        url = part["image"].get<std::string>();
                    }
                    if (url.empty()) throw HttpError(400, "image content without a url");
                    if (images) images->push_back(url);
                } else if (type == "text") {
                    if (part.contains("image_url") && part["image_url"].is_null()) part.erase("image_url");
                    if (part.contains("image") && part["image"].is_null()) part.erase("image");
                } else {
                    throw HttpError(400, "content type '" + type + "' is not supported by this server");
                }
            }
        }
        if (m.contains("tool_calls") && m["tool_calls"].is_array())
            for (auto& tc : m["tool_calls"])
                if (tc.contains("function") && tc["function"].contains("arguments") && tc["function"]["arguments"].is_string()) {
                    auto parsed = ojson::parse(tc["function"]["arguments"].get<std::string>(), nullptr, false);
                    if (!parsed.is_discarded()) tc["function"]["arguments"] = parsed;
                }
        if ((!m.contains("reasoning_content") || m["reasoning_content"].is_null()) &&
            m.contains("reasoning") && m["reasoning"].is_string()) {
            m["reasoning_content"] = m["reasoning"];
        }
        msgs.push_back(m);
    }
    ojson v;
    v["messages"] = msgs;
    if (req.contains("tools") && req["tools"].is_array() && !req["tools"].empty()) v["tools"] = req["tools"];
    const bool cont = req.value("continue_final_message", false);
    v["add_generation_prompt"] = req.value("add_generation_prompt", !cont);
    if (S.is_inkling() && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
        auto e = req["reasoning_effort"];
        if (e.is_string()) {
            std::string x = e.get<std::string>();
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "off") x = "none";
            e = x;
        }
        v["reasoning_effort"] = e;
    } else if (S.is_qwen4() && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
        if (req["reasoning_effort"].is_string()) {
            std::string x = req["reasoning_effort"].get<std::string>();
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "off" || x == "none") {
                v["enable_thinking"] = false;
            } else if (x == "minimal" || x == "low") {
                v["enable_thinking"] = true;
                v["reasoning_effort"] = "low";
            } else if (x == "medium") {
                v["enable_thinking"] = true;
                v["reasoning_effort"] = "medium";
            } else if (x == "high" || x == "xhigh" || x == "max") {
                v["enable_thinking"] = true;
                v["reasoning_effort"] = "xhigh";
            }
        }
    } else if (S.is_mistral5() && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
        if (req["reasoning_effort"].is_string()) {
            std::string x = req["reasoning_effort"].get<std::string>();
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "off" || x == "none" || x == "minimal" || x == "low") v["reasoning_effort"] = "low";
            else if (x == "max" || x == "xhigh") v["reasoning_effort"] = "max";
            else v["reasoning_effort"] = "high";
        }
    } else if (S.is_muse15() && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
        if (req["reasoning_effort"].is_string()) {
            std::string x = req["reasoning_effort"].get<std::string>();
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "off" || x == "none" || x == "minimal" || x == "low") v["reasoning_effort"] = "low";
            else if (x == "medium") v["reasoning_effort"] = "medium";
            else if (x == "high") v["reasoning_effort"] = "high";
            else v["reasoning_effort"] = "xhigh";
        }
    }
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object())
        for (auto& [k, val] : req["chat_template_kwargs"].items()) v[k] = val;
    return v;
}

struct TextResult {
    GenerationResult gen;
    std::string text;
    ojson stop_reason = nullptr;
    std::string finish;
};

TextResult run_request(ServerBackend& S, const std::vector<int32_t>& prompt, const SamplingParams& sp,
                       const std::vector<std::string>& stops, bool skip_special, bool include_stop,
                       const std::function<bool(const std::string&, uint32_t)>& on_text,
                       const std::vector<VisionImage>& images = {},
                       const std::vector<JobImageSpan>& image_spans = {},
                       const std::function<bool()>& on_keepalive = {}) {
    TextResult out;
    Detokenizer detok(*S.tok, skip_special);
    size_t sent = 0, hold = 0;
    for (const auto& s : stops) hold = std::max(hold, s.size() - 1);
    bool stop_hit = false, client_gone = false;
    auto check_stop = [&]() {
        for (const auto& s : stops) {
            const size_t from = sent > s.size() ? sent - s.size() : 0;
            const size_t at = out.text.find(s, from);
            if (at != std::string::npos) {
                out.text.resize(include_stop ? at + s.size() : at);
                out.stop_reason = s;
                return true;
            }
        }
        return false;
    };
    uint32_t generated = 0;
    auto emit = [&](size_t upto) {
        if (upto > sent) {
            if (!on_text(out.text.substr(sent, upto - sent), generated)) client_gone = true;
            sent = upto;
        }
    };
    auto job = std::make_shared<Job>();
    job->prompt = prompt;
    job->sp = sp;
    job->images = images;
    job->image_spans = image_spans;
    S.submit(job);
    bool cancelled = false;
    while (true) {
        std::vector<int32_t> toks;
        bool fin;
        bool woke = true;
        {
            std::unique_lock lk(job->mu);
            if (on_keepalive) {
                woke = job->cv.wait_for(lk, std::chrono::seconds(5),
                                        [&] { return !job->tokens.empty() || job->done; });
            } else {
                job->cv.wait(lk, [&] { return !job->tokens.empty() || job->done; });
            }
            toks.swap(job->tokens);
            fin = job->done;
        }
        if (!woke && !fin && !stop_hit && !client_gone && on_keepalive) {
            if (!on_keepalive()) client_gone = true;
        }
        if (!stop_hit && !client_gone) {
            generated += uint32_t(toks.size());
            for (auto t : toks) out.text += detok.push(t);
            if (!stops.empty() && check_stop()) {
                stop_hit = true;
                emit(out.text.size());
            } else {
                emit(out.text.size() > hold ? out.text.size() - hold : 0);
            }
        }
        if ((stop_hit || client_gone) && !cancelled) {
            std::lock_guard lk(job->mu);
            job->cancel = true;
            cancelled = true;
        }
        if (fin) break;
    }
    if (!job->error.empty()) throw std::runtime_error(job->error);
    out.gen = std::move(job->gen);
    if (!stop_hit) {
        out.text += detok.flush();
        if (!stops.empty() && check_stop()) stop_hit = true;
        emit(out.text.size());
    }
    out.finish = stop_hit ? "stop" : out.gen.finish;
    if (!stop_hit && out.gen.stop_token >= 0) out.stop_reason = out.gen.stop_token;
    const double tps = out.gen.decode_ms > 0 ? out.gen.tokens.size() / out.gen.decode_ms * 1e3 : 0;
    std::lock_guard slk(S.stats_mu);
    ++S.totals.requests;
    S.totals.prompt_tokens += out.gen.prompt_tokens;
    S.totals.cached_tokens += out.gen.reused_tokens;
    S.totals.cached_requests += out.gen.reused_tokens > 0;
    std::fprintf(stderr, "[g2e] prompt %u (cached %u, %.0f%%; all requests %.1f%%) %.0f ms | generated %zu in %.0f ms (%.1f tok/s) | rounds %u, %.2f tokens/round | %s\n",
                 out.gen.prompt_tokens, out.gen.reused_tokens,
                 out.gen.prompt_tokens ? 100.0 * out.gen.reused_tokens / out.gen.prompt_tokens : 0.0,
                 S.totals.prompt_tokens ? 100.0 * double(S.totals.cached_tokens) / double(S.totals.prompt_tokens) : 0.0,
                 out.gen.prompt_ms, out.gen.tokens.size(), out.gen.decode_ms,
                 tps, out.gen.rounds, out.gen.rounds ? double(out.gen.drafts_accepted + out.gen.rounds) / out.gen.rounds : 0.0,
                 out.finish.c_str());
    return out;
}

ojson usage_json(const TextResult& r) {
    const uint32_t c = uint32_t(r.gen.tokens.size());
    return {{"prompt_tokens", r.gen.prompt_tokens}, {"total_tokens", r.gen.prompt_tokens + c}, {"completion_tokens", c},
            {"prompt_tokens_details", {{"cached_tokens", r.gen.reused_tokens}}}};
}

ojson timings_json(const TextResult& r) {
    const uint32_t p_fresh = r.gen.prompt_tokens > r.gen.reused_tokens ? r.gen.prompt_tokens - r.gen.reused_tokens : 0u;
    const uint32_t c = uint32_t(r.gen.tokens.size());
    return {{"prompt_n", p_fresh}, {"cache_n", r.gen.reused_tokens}, {"prompt_ms", r.gen.prompt_ms},
            {"prompt_per_second", r.gen.prompt_ms > 0.0 ? double(p_fresh) / (r.gen.prompt_ms * 1e-3) : 0.0},
            {"predicted_n", c}, {"predicted_ms", r.gen.decode_ms},
            {"predicted_per_second", r.gen.decode_ms > 0.0 ? double(c) / (r.gen.decode_ms * 1e-3) : 0.0}};
}

std::string sse(const ojson& j) {
    return "data: " + j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}

struct OutputParser {
    std::unique_ptr<Qwen3Parser> qwen;
    std::unique_ptr<InklingParser> ink;
    std::unique_ptr<MistralParser> mistral;
    std::unique_ptr<Muse15Parser> muse15;
    OutputParser(bool inkling, bool is_mistral, bool is_muse15, bool reasoning, bool thinking, const ojson& tools) {
        if (inkling) ink = std::make_unique<InklingParser>();
        else if (is_mistral) mistral = std::make_unique<MistralParser>(reasoning);
        else if (is_muse15) muse15 = std::make_unique<Muse15Parser>(reasoning, tools);
        else qwen = std::make_unique<Qwen3Parser>(reasoning, thinking, tools);
    }
    ParserDelta feed(const std::string& text, bool final) {
        if (ink) return ink->feed(text, final);
        if (mistral) return mistral->feed(text, final);
        if (muse15) return muse15->feed(text, final);
        return qwen->feed(text, final);
    }
    int tool_calls_seen() const {
        if (ink) return ink->tool_calls_seen();
        if (mistral) return mistral->tool_calls_seen();
        if (muse15) return muse15->tool_calls_seen();
        return qwen->tool_calls_seen();
    }
};

}  // namespace

int parse_server_options(int argc, char** argv, Options& opt) {
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[++i];
            };
            if (a == "--model-dir") opt.model_dir = next();
            else if (a == "--target-pack") opt.target_pack = next();
            else if (a == "--draft-pack") opt.draft_pack = next();
            else if (a == "--served-model-name") opt.served_name = next();
            else if (a == "--host") opt.host = next();
            else if (a == "--port") opt.port = std::stoi(next());
            else if (a == "--max-model-len") opt.max_model_len = uint32_t(std::stoul(next()));
            else if (a == "--slots") opt.slots = std::max<uint32_t>(1, uint32_t(std::stoul(next())));
            else if (a == "--kv-cache-gib") opt.kv_gib = std::stod(next());
            else if (a == "--api-key") opt.api_key = next();
            else if (a == "--reasoning-parser") opt.reasoning_parser = next();
            else if (a == "--vision-pack") opt.vision_pack = next();
            else if (a == "--max-image-pixels") opt.max_image_pixels = std::stoull(next());
            else if (a == "--spec-mode") opt.spec_mode = next();
            else if (a == "--mtp-k") opt.mtp_k = uint32_t(std::stoul(next()));
            else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "option error: %s\n", e.what());
        return 2;
    }
    if (opt.model_dir.empty() || opt.target_pack.empty()) {
        std::fprintf(stderr, "usage: %s --model-dir DIR --target-pack T.g2w [--draft-pack D.g2w] ...\n", argv[0]);
        return 2;
    }
    opt.max_model_len = (opt.max_model_len + 127) / 128 * 128;
    if (opt.served_name.empty()) opt.served_name = opt.model_dir;
    return 0;
}

int run_http_server(std::unique_ptr<ServerBackend> backend) {
    setvbuf(stderr, nullptr, _IOLBF, 0);
    if (!std::getenv("G2E_NO_DIRECT_MME")) DirectRuntime::ensure_scal_config();
    ServerBackend& S = *backend;
    try {
        S.load();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[g2e] startup failed: %s\n", e.what());
        return 1;
    }
    const Options& opt = S.opt;
    httplib::Server http;
    http.set_read_timeout(600, 0);
    http.set_write_timeout(600, 0);
    http.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        if (!opt.api_key.empty() && req.path.rfind("/v1/", 0) == 0 && req.get_header_value("Authorization") != "Bearer " + opt.api_key) {
            res.status = 401;
            res.set_content(R"({"error":"Unauthorized"})", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    http.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.status = 200; });
    http.Get("/version", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"version":"g2e-0.1"})", "application/json");
    });
    http.Get("/stats", [&](const httplib::Request&, httplib::Response& res) {
        ojson j;
        {
            std::lock_guard lock(S.stats_mu);
            const auto& t = S.totals;
            j["requests"] = t.requests;
            j["prompt_tokens"] = t.prompt_tokens;
            j["cached_tokens"] = t.cached_tokens;
            j["token_hit_rate"] = t.prompt_tokens ? double(t.cached_tokens) / double(t.prompt_tokens) : 0.0;
            j["request_hit_rate"] = t.requests ? double(t.cached_requests) / double(t.requests) : 0.0;
            j["live"] = {{"decode_tokens", S.live_decode_tokens.load(std::memory_order_relaxed)},
                         {"decode_rounds", S.live_decode_rounds.load(std::memory_order_relaxed)},
                         {"prefill_tokens", S.live_prefill_tokens.load(std::memory_order_relaxed)},
                         {"decoding_slots", S.slots_decoding.load(std::memory_order_relaxed)},
                         {"prefilling_slots", S.slots_prefilling.load(std::memory_order_relaxed)}};
            S.fill_stats(j);
        }
        res.set_content(j.dump(), "application/json");
    });
    auto handle_prefix_budget = [&](const httplib::Request& hreq, httplib::Response& res) {
        try {
            auto req = ojson::parse(hreq.body, nullptr, false);
            if (req.is_discarded() || !req.contains("host_gib") || !req["host_gib"].is_number()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"expected numeric host_gib"})", "application/json");
                return;
            }
            const double gb = std::clamp(req["host_gib"].get<double>(), 0.0, 512.0);
            S.set_host_prefix_budget(uint64_t(gb * double(1ull << 30)));
            res.set_content(S.prefix_budget_response(gb).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(ojson({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    };
    http.Post("/v1/prefix_cache", handle_prefix_budget);
    http.Post("/admin/prefix_cache", handle_prefix_budget);
    http.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        ojson perm = {{"id", random_id("modelperm-")}, {"object", "model_permission"}, {"created", S.started},
                      {"allow_create_engine", false}, {"allow_sampling", true}, {"allow_logprobs", true},
                      {"allow_search_indices", false}, {"allow_view", true}, {"allow_fine_tuning", false},
                      {"organization", "*"}, {"group", nullptr}, {"is_blocking", false}};
        ojson m = {{"id", opt.served_name}, {"object", "model"}, {"created", S.started}, {"owned_by", "g2e"},
                   {"root", opt.model_dir}, {"parent", nullptr}, {"max_model_len", opt.max_model_len},
                   {"context_length", opt.max_model_len},
                   {"capabilities", {{"vision", S.has_vision()}}},
                   {"permission", ojson::array({perm})}};
        res.set_content(ojson({{"object", "list"}, {"data", ojson::array({m})}}).dump(), "application/json");
    });

    auto handle = [&](const httplib::Request& hreq, httplib::Response& res, bool chat) {
        try {
            auto req = ojson::parse(hreq.body, nullptr, false);
            if (req.is_discarded() || !req.is_object()) throw HttpError(400, "the request body is not a JSON object");
            if (req.contains("n") && !req["n"].is_null() && req["n"].get<int>() != 1) throw HttpError(400, "only n=1 is supported");
            const bool inkling = S.is_inkling();
            const bool is_mistral = S.is_mistral5();
            const bool is_muse15 = S.is_muse15();
            const bool reasoning = chat && (S.opt.reasoning_parser == "qwen3" || S.opt.reasoning_parser == "mistral" || inkling || is_mistral || is_muse15);
            std::vector<int32_t> prompt;
            std::vector<VisionImage> images;
            std::vector<JobImageSpan> image_spans;
            ojson tools = nullptr;
            bool thinking = true;
            if (chat) {
                std::vector<std::string> urls;
                const auto vars = chat_vars(S, req, &urls);
                if (vars.contains("enable_thinking") && vars["enable_thinking"].is_boolean()) thinking = vars["enable_thinking"];
                const std::string tool_choice = req.contains("tool_choice") && req["tool_choice"].is_string() ? req["tool_choice"].get<std::string>() : "auto";
                if (vars.contains("tools") && tool_choice != "none") tools = vars["tools"];
                images.reserve(urls.size());
                for (const auto& u : urls) images.push_back(load_image_url(S, u));
                prompt = S.render_chat_tokens(vars, images, image_spans);
            } else {
                if (!req.contains("prompt")) throw HttpError(400, "prompt is required");
                const auto& p = req["prompt"];
                if (p.is_string()) prompt = S.tok->encode(p.get<std::string>());
                else if (p.is_array() && !p.empty() && p[0].is_number_integer()) for (auto& t : p) prompt.push_back(t.get<int32_t>());
                else if (p.is_array() && p.size() == 1 && p[0].is_string()) prompt = S.tok->encode(p[0].get<std::string>());
                else throw HttpError(400, "prompt must be a string, a list with one string, or a list of token ids");
            }
            if (prompt.empty()) throw HttpError(400, "the prompt is empty");
            const auto sp = decode_sampling(S, req, uint32_t(prompt.size()));
            const auto stops = stop_strings(req);
            const bool skip_special = (chat && (inkling || is_mistral || is_muse15)) ? false : req.value("skip_special_tokens", true);
            const bool include_stop = req.value("include_stop_str_in_output", false);
            const bool stream = req.value("stream", false);
            const bool include_usage = stream && req.contains("stream_options") && req["stream_options"].is_object() &&
                                       req["stream_options"].value("include_usage", false);
            const bool continuous_usage = include_usage && req["stream_options"].value("continuous_usage_stats", false);
            const std::string id = random_id(chat ? "chatcmpl-" : "cmpl-");
            const int64_t created = std::time(nullptr);
            const std::string object = chat ? "chat.completion" : "text_completion";
            const std::string model_name = req.value("model", S.opt.served_name);

            if (!stream) {
                auto r = run_request(S, prompt, sp, stops, skip_special, include_stop,
                                     [](const std::string&, uint32_t) { return true; }, images, image_spans);
                ojson choice = {{"index", 0}};
                std::string finish = r.finish == "abort" ? "stop" : r.finish;
                if (chat) {
                    OutputParser parser(inkling, is_mistral, is_muse15, reasoning, thinking, tools);
                    const auto d = parser.feed(r.text, true);
                    ojson msg = {{"role", "assistant"}};
                    const bool called = !d.tool_calls.empty();
                    const std::string content = called && d.content.find_first_not_of(" \t\r\n") == std::string::npos ? "" : d.content;
                    msg["content"] = content.empty() && called ? ojson(nullptr) : ojson(content);
                    msg["refusal"] = nullptr;
                    msg["annotations"] = nullptr;
                    msg["audio"] = nullptr;
                    msg["function_call"] = nullptr;
                    if (called) {
                        ojson calls = ojson::array();
                        for (const auto& c : d.tool_calls)
                            calls.push_back({{"id", c.id}, {"type", "function"}, {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
                        msg["tool_calls"] = calls;
                        finish = "tool_calls";
                    }
                    const ojson rval = reasoning && !d.reasoning.empty() ? ojson(d.reasoning) : ojson(nullptr);
                    msg["reasoning"] = rval;
                    msg["reasoning_content"] = rval;
                    choice["message"] = msg;
                } else {
                    choice["text"] = r.text;
                }
                choice["logprobs"] = nullptr;
                choice["finish_reason"] = finish;
                choice["stop_reason"] = r.stop_reason;
                if (!chat) choice["prompt_logprobs"] = nullptr;
                ojson resp = {{"id", id}, {"object", object}, {"created", created}, {"model", model_name},
                              {"choices", ojson::array({choice})}};
                if (chat) {
                    resp["service_tier"] = nullptr;
                    resp["system_fingerprint"] = nullptr;
                }
                resp["usage"] = usage_json(r);
                resp["timings"] = timings_json(r);
                resp["prompt_logprobs"] = nullptr;
                resp["prompt_token_ids"] = nullptr;
                resp["kv_transfer_params"] = nullptr;
                res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
                return;
            }
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider("text/event-stream", [&S, prompt, sp, stops, skip_special, include_stop, include_usage, continuous_usage, id,
                                                                    created, model_name, chat, inkling, is_mistral, is_muse15, reasoning, thinking, tools, images, image_spans](size_t, httplib::DataSink& sink) {
                const std::string obj = chat ? "chat.completion.chunk" : "text_completion";
                const uint32_t prompt_tokens = uint32_t(prompt.size());
                uint32_t done_tokens = 0;
                auto chunk = [&](ojson choice) {
                    ojson c = {{"id", id}, {"object", obj}, {"created", created}, {"model", model_name}, {"choices", ojson::array({choice})}};
                    if (continuous_usage)
                        c["usage"] = {{"prompt_tokens", prompt_tokens}, {"total_tokens", prompt_tokens + done_tokens},
                                      {"completion_tokens", done_tokens}};
                    return c;
                };
                auto write = [&](const std::string& s) { return sink.write(s.data(), s.size()); };
                bool alive = true;
                if (chat) alive = write(sse(chunk({{"index", 0}, {"delta", {{"role", "assistant"}, {"content", ""}}}, {"logprobs", nullptr}, {"finish_reason", nullptr}})));
                OutputParser parser(inkling, is_mistral, is_muse15, reasoning, thinking, tools);
                int tool_index = 0;
                auto delta_json = [&](const ParserDelta& d) {
                    ojson delta = ojson::object();
                    if (!d.reasoning.empty()) {
                        delta["reasoning"] = d.reasoning;
                        delta["reasoning_content"] = d.reasoning;
                    }
                    if (!d.content.empty()) delta["content"] = d.content;
                    if (!d.tool_calls.empty()) {
                        ojson calls = ojson::array();
                        for (const auto& c : d.tool_calls)
                            calls.push_back({{"index", tool_index++}, {"id", c.id}, {"type", "function"},
                                             {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
                        delta["tool_calls"] = calls;
                    }
                    return delta;
                };
                auto r = run_request(S, prompt, sp, stops, skip_special, include_stop, [&](const std::string& text, uint32_t generated) {
                    if (!alive) return false;
                    done_tokens = generated;
                    if (chat) {
                        const auto d = parser.feed(text, false);
                        if (!d.empty())
                            alive = write(sse(chunk({{"index", 0}, {"delta", delta_json(d)}, {"logprobs", nullptr}, {"finish_reason", nullptr}})));
                    } else {
                        alive = write(sse(chunk({{"index", 0}, {"text", text}, {"logprobs", nullptr}, {"finish_reason", nullptr}, {"stop_reason", nullptr}})));
                    }
                    return alive;
                }, images, image_spans, [&]() {
                    if (!alive) return false;
                    alive = write(": keep-alive\n\n");
                    return alive;
                });
                if (alive) {
                    done_tokens = uint32_t(r.gen.tokens.size());
                    std::string finish = r.finish == "abort" ? "stop" : r.finish;
                    if (chat) {
                        const auto d = parser.feed("", true);
                        if (parser.tool_calls_seen() > 0) finish = "tool_calls";
                        write(sse(chunk({{"index", 0}, {"delta", delta_json(d)}, {"logprobs", nullptr}, {"finish_reason", finish},
                                         {"stop_reason", r.stop_reason}})));
                    } else {
                        write(sse(chunk({{"index", 0}, {"text", ""}, {"logprobs", nullptr}, {"finish_reason", finish}, {"stop_reason", r.stop_reason}})));
                    }
                    if (include_usage)
                        write(sse({{"id", id}, {"object", obj}, {"created", created}, {"model", model_name}, {"choices", ojson::array()},
                                   {"usage", usage_json(r)}, {"timings", timings_json(r)}}));
                    write("data: [DONE]\n\n");
                }
                sink.done();
                return true;
            });
        } catch (const HttpError& e) {
            res.status = e.status;
            res.set_content(error_json(e.what(), e.type, e.status), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(error_json(e.what(), "InternalServerError", 500), "application/json");
        }
    };
    http.Post("/v1/chat/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, true); });
    http.Post("/v1/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, false); });
    http.Post("/v1/tokenize", [&](const httplib::Request& hreq, httplib::Response& res) {
        try {
            auto req = ojson::parse(hreq.body, nullptr, false);
            if (req.is_discarded() || !req.is_object()) throw HttpError(400, "the request body is not a JSON object");
            std::vector<int32_t> toks;
            if (req.contains("messages")) {
                std::vector<std::string> urls;
                const auto vars = chat_vars(S, req, &urls);
                std::vector<VisionImage> imgs;
                imgs.reserve(urls.size());
                for (const auto& u : urls) imgs.push_back(load_image_url(S, u));
                std::vector<JobImageSpan> spans;
                toks = S.render_chat_tokens(vars, imgs, spans);
            } else if (req.contains("prompt") && req["prompt"].is_string()) {
                toks = S.tok->encode(req["prompt"].get<std::string>());
            } else {
                throw HttpError(400, "messages or prompt is required");
            }
            ojson out = {{"count", toks.size()}, {"max_model_len", opt.max_model_len}};
            res.set_content(out.dump(), "application/json");
        } catch (const HttpError& e) {
            res.status = e.status;
            res.set_content(error_json(e.what(), e.type, e.status), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(error_json(e.what(), "InternalServerError", 500), "application/json");
        }
    });
    const std::string suffix = S.banner_suffix();
    std::fprintf(stderr, "[g2e] serving %s on %s:%d (max_model_len %u%s)\n",
                 opt.served_name.c_str(), opt.host.c_str(), opt.port, opt.max_model_len, suffix.c_str());
    if (!http.listen(opt.host, opt.port)) {
        std::fprintf(stderr, "[g2e] cannot listen on %s:%d\n", opt.host.c_str(), opt.port);
        return 1;
    }
    return 0;
}

}  // namespace g2e::server
