// g2e_server: OpenAI-compatible HTTP server (the request/response format of vLLM's OpenAI entrypoints) for
// Qwen3.8-27B on one Gaudi2, with DSpine speculative decoding (greedy, and sampled via rejection sampling).
//
//   g2e_server --model-dir DIR --target-pack T.g2w [--draft-pack D.g2w] [--vision-pack V.g2w] [--served-model-name NAME]
//              [--host 0.0.0.0] [--port 8000] [--max-model-len 32768] [--slots 8] [--kv-cache-gib G]
//              [--reasoning-parser qwen3] [--max-image-pixels N] [--api-key KEY]
//
// Endpoints: GET /health, /v1/models, /version, /stats; POST /v1/chat/completions, /v1/completions (stream or not).
// Up to --slots requests are resident at once (dynamic KV slots within one budget); the scheduler thread runs every
// decoding request's speculative round (batched across requests), then one prefill segment of the oldest prompt.
#include "g2e/direct_mme.hpp"
#include "g2e/dspine.hpp"
#include "g2e/dspeed.hpp"
#include "g2e/generator.hpp"
#include "g2e/inkling2.hpp"
#include "g2e/inkling2_dspark.hpp"
#include "g2e/inkling_parser.hpp"
#include "g2e/prefix_cache.hpp"
#include "g2e/vision.hpp"
#include "g2e/inkling_vision.hpp"
#include "g2e/qwen3_parser.hpp"
#include "g2e/qwen35.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/qwen4_exp.hpp"
#include "g2e/qwen4_exp_direct.hpp"
#include "g2e/qwen4_moe.hpp"
#include "g2e/qwen4_moe_direct.hpp"
#include "g2e/tokenizer.hpp"
#include "g2e/weights.hpp"

#include "httplib/httplib.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <deque>
#include <condition_variable>
#include <cstdlib>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <random>
#include <sstream>
#include <unordered_map>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

using namespace g2e;
using ojson = nlohmann::ordered_json;

namespace {

struct Options {
    std::string model_dir, target_pack, draft_pack, served_name, host = "0.0.0.0", api_key, reasoning_parser;
    int port = 8000;
    uint32_t max_model_len = 32768;
    std::string vision_pack;        // image input (vision encoder pack); none: text only
    uint64_t max_image_pixels = 0;  // 0: the processor's limit
    uint32_t slots = 1;             // requests resident at once (model slots), interleaved step by step
    double kv_gib = 0;              // KV cache budget of all slots; 0: the device memory left after loading, less 4 GiB
    std::string spec_mode = "auto"; // auto | dflash2 | mtp | off (for qwen4_moe)
    uint32_t mtp_k = 3;             // Native 1L MTP lookahead K in [1..5]
};

struct HttpError : std::runtime_error {
    int status;
    std::string type;
    HttpError(int s, const std::string& msg, std::string t = "BadRequestError") : std::runtime_error(msg), status(s), type(std::move(t)) {}
};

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

// Fast exact vectorized softmax helpers (AVX2+FMA on x86_64, scalar fallback elsewhere).
// Eliminates multi-ms single-threaded scalar std::exp() and 100K-element sorting on top_k=0 sampling.
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static inline bool has_avx2_fma() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

__attribute__((target("avx2,fma")))
static inline __m256 avx2_expf_neg(__m256 x) {
    // Cody-Waite range reduction + degree-6 minimax/Taylor polynomial for x in [-30, 0] (max rel err < 3e-7).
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
    // Find first index matching mx (fast early-exit scan)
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
    // Accumulate into FP32 vector in 2048-float blocks, flushing to double Z to prevent rounding drift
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
#endif

static std::pair<float, int32_t> fast_max_and_argmax(const float* lp, size_t V) {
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

static double fast_softmax_sum_collect(const float* lp, size_t V, float mx, float inv_t,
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

static int32_t fast_softmax_draw_bg(const float* lp, size_t V, float mx, float inv_t, float cut_lg,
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

// ---------------------------------------------------------------------------------------------------------------
struct Server {
    Options opt;
    std::unique_ptr<WeightPack> target, draft;
    std::unique_ptr<Device> dev;
    std::unique_ptr<Stream> stream;
    std::unique_ptr<Qwen35> model;
    std::unique_ptr<DSpine> drafter;
    std::unique_ptr<DSpeed> dspeed;
    std::unique_ptr<Generator> gen;
    std::unique_ptr<PrefixCache> prefix;
    int32_t im_start = -1;  // the chat template's message start token
    std::unique_ptr<WeightPack> vpack;
    std::unique_ptr<Vision> vision;
    std::unique_ptr<DeviceBuffer> image_feats;  // features of the current request's images
    std::unique_ptr<Tokenizer> tok;
    std::unique_ptr<ChatTemplate> tpl;
    ojson gen_defaults = ojson::object();  // generation_config.json sampling defaults (vLLM's override-generation-config)
    std::vector<int32_t> eos;
    // Inkling-2 (model_type inkling2_loop packs): up to 8 concurrent dynamic-KV slots (1M ctx), Bp in {2,4,8} batched Direct decode
    bool inkling = false;
    std::unique_ptr<Inkling2> ink;
    std::unique_ptr<InklingVision> ink_vision;  // Inkling image input (--vision-pack with an inkling2_vision pack)
    std::unique_ptr<InkDSpark> ink_drafter;     // DSpark speculative decoding for solo greedy & sampled requests (--draft-pack)
    int ink_taps_owner = -1;                    // slot whose latest taps currently live in ink->taps()
    // adaptive speculation: separate decayed acceptance counts & round costs (ms) for greedy vs sampled requests
    double spec_succ_g = 2.6, spec_tri_g = 4.0, spec_cost_g[5] = {0, 8.6, 13.5, 15.7, 17.3};
    double spec_succ_s = 2.4, spec_tri_s = 4.0, spec_cost_s[5] = {0, 9.2, 14.5, 16.5, 18.0};
    uint32_t ink_max_image_tokens = 4096;
    std::string ink_bf16_mode;
    uint32_t ink_bf16_cached = 0, ink_bf16_total = 0;
    bool ink_bf16_staging = false;
    uint64_t ink_bf16_bytes = 0, ink_kv_budget_tokens = 0, ink_dspark_kv_reserve = 0;
    struct Job;
    struct InkSlot {
        enum Phase : uint8_t { Idle = 0, Prefill = 1, Decode = 2 };
        Phase phase = Idle;
        std::shared_ptr<Job> job;
        std::vector<int32_t> history;
        uint64_t salt = 0;
        bool history_draft = false;
        uint64_t used = 0;
        GenerationResult r;
        std::chrono::steady_clock::time_point t0{}, t1{};
        size_t at = 0, pi = 0;
        std::vector<size_t> points;
        bool spec = false;
        uint32_t last_rows = 0;
        uint64_t tap_row_off = 0;
        uint32_t plain_left = 0;
        bool probe = false;
        int32_t pending_tok = 0;
        std::mt19937_64 rng;
        std::unique_ptr<DeviceBuffer> image_feats;
        struct PendingImg { uint32_t pos, rows; uint64_t off; };
        std::vector<PendingImg> pending_imgs;
    };
    std::vector<InkSlot> ink_slots;
    // state snapshots in pinned host memory (zero HBM pressure, fast PCIe DMA): LRU within G2E_INK_SNAPSHOT_GB (default 32)
    struct InkSnap {
        std::vector<int32_t> tokens;
        uint64_t salt = 0, used = 0, bytes = 0, draft_off = 0;  // draft_off: the drafter's context rows after the state
        bool has_draft = false;
        std::vector<float> last_logits;     // populated at prompt end for 100% exact-prompt reuse
        std::vector<uint16_t> last_taps;    // [4 * H] bf16 taps of row n-1 (for exact-prompt reuse with DSpark)
        std::unique_ptr<HostBuffer> buf;
    };
    std::vector<InkSnap> ink_snaps;
    uint64_t ink_snap_budget = 0, ink_snap_tick = 0;
    // Qwen3.8-Flash-Next (model_type qwen4_exp packs): 512E NVFP4 MoE + QSA sparse + Host-RAM PLE, multi-slot dynamic KV
    bool qwen4_exp = false;
    std::unique_ptr<Qwen4Exp> q4e;
    uint64_t q4e_kv_budget_tokens = 0;
    struct Q4eSlot {
        enum Phase : uint8_t { Idle = 0, Prefill = 1, Decode = 2 };
        Phase phase = Idle;
        std::shared_ptr<Job> job;
        std::vector<int32_t> history;
        uint64_t salt = 0, used = 0;
        GenerationResult r;
        std::chrono::steady_clock::time_point t0{}, t1{};
        size_t at = 0, pi = 0;
        std::vector<size_t> points;
        int32_t pending_tok = 0;
        bool snap_pending = false;
        std::vector<float> snap_end_logits;
        std::mt19937_64 rng;
        std::unique_ptr<DeviceBuffer> image_feats;
        std::vector<Qwen4Exp::ImageSpan> img_spans;
        bool has_next_d16 = false;
        uint32_t next_d16_pos = 0;
        int32_t next_d16_anchor = 0;
        Qwen4ExpDFlash2::Draft16Output next_d16;
    };
    std::vector<Q4eSlot> q4e_slots;
    struct FreeDeleter {
        void operator()(uint8_t* p) const noexcept { std::free(p); }
    };
    static std::unique_ptr<uint8_t[], FreeDeleter> alloc_snap_host(uint64_t bytes) {
        void* p = nullptr;
        const size_t align = (bytes >= (2u << 20)) ? (2u << 20) : 4096u;
        const size_t sz = size_t(((bytes + align - 1) / align) * align);
        if (posix_memalign(&p, align, sz) != 0 || !p) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (bytes >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
#endif
        return std::unique_ptr<uint8_t[], FreeDeleter>(static_cast<uint8_t*>(p));
    }
    struct Q4eSnap {
        std::vector<int32_t> tokens;
        uint64_t salt = 0, used = 0, bytes = 0;
        std::array<int64_t, 2> ple_ctx{};
        int64_t mrope_delta = 0;
        std::vector<float> last_logits;
        std::unique_ptr<uint8_t[], FreeDeleter> buf;
    };
    std::vector<Q4eSnap> q4e_snaps;
    uint64_t q4e_snap_budget = 0, q4e_snap_tick = 0;
    // Qwen4-35B-A3B-FP8 (model_type qwen4_moe packs): 256E native FP8 MoE + QSA sparse + PLE + Native 1L MTP / RadixArk DFlash2
    bool qwen4_moe = false;
    std::unique_ptr<Qwen4Moe> q4m;
    uint64_t q4m_kv_budget_tokens = 0;
    std::string q4m_active_spec = "none";
    bool q4m_use_dflash2 = false, q4m_use_mtp = false;
    uint32_t q4m_mtp_k = 3;
    struct Q4mSlot {
        enum Phase : uint8_t { Idle = 0, Prefill = 1, Decode = 2 };
        Phase phase = Idle;
        std::shared_ptr<Job> job;
        std::vector<int32_t> history;
        uint64_t salt = 0, used = 0;
        GenerationResult r;
        std::chrono::steady_clock::time_point t0{}, t1{};
        size_t at = 0, pi = 0;
        std::vector<size_t> points;
        int32_t pending_tok = 0;
        bool snap_pending = false;
        std::vector<float> snap_end_logits;
        std::mt19937_64 rng;
        std::unique_ptr<DeviceBuffer> image_feats;
        std::vector<Qwen4Moe::ImageSpan> img_spans;
        bool has_next_d16 = false;
        uint32_t next_d16_pos = 0;
        int32_t next_d16_anchor = 0;
        Qwen4ExpDFlash2::Draft16Output next_d16;
        bool has_next_mtp = false;
        uint32_t next_mtp_pos = 0;
        int32_t next_mtp_anchor = 0;
        Qwen4MoeDirect::MtpDraftOutput next_mtp;
        std::vector<std::vector<std::pair<int32_t, double>>> next_mtp_q;
        // Per-slot Adaptive DF2+MTP+NG16 router state (0.00 ms mutual background KV sync)
        bool adapt_use_df2 = true;
        bool adapt_cur_was_suffix = false;
        bool adapt_cur_was_df2 = true;
        bool adapt_mtp_synced = false;
        float adapt_ema_df2 = 290.0f;
        float adapt_ema_mtp = 215.0f;
        int adapt_df2_rds = 0, adapt_mtp_rds = 0;
        int adapt_probe_iv = 48, adapt_probe_cd = 48, adapt_mtp_hi = 0, adapt_ng_cd = 0;
        bool adapt_in_probe = false;
        std::unordered_map<uint64_t, uint32_t> adapt_ng16;
        size_t adapt_ng_indexed = 0;
        void reset_adapt(bool init_use_df2) {
            adapt_use_df2 = init_use_df2;
            adapt_cur_was_suffix = false;
            adapt_cur_was_df2 = init_use_df2;
            adapt_mtp_synced = false;
            adapt_ema_df2 = 290.0f;
            adapt_ema_mtp = 215.0f;
            adapt_df2_rds = 0;
            adapt_mtp_rds = 0;
            adapt_probe_iv = 48;
            adapt_probe_cd = 48;
            adapt_mtp_hi = 0;
            adapt_ng_cd = 0;
            adapt_in_probe = false;
            adapt_ng16.clear();
            adapt_ng_indexed = 0;
        }
    };
    std::vector<Q4mSlot> q4m_slots;
    struct Q4mSnap {
        std::vector<int32_t> tokens;
        uint64_t salt = 0, used = 0, bytes = 0;
        std::array<int64_t, 2> ple_ctx{};
        int64_t mrope_delta = 0;
        std::vector<float> last_logits;
        std::unique_ptr<uint8_t[], FreeDeleter> buf;
    };
    std::vector<Q4mSnap> q4m_snaps;
    uint64_t q4m_snap_budget = 0, q4m_snap_tick = 0;
    std::mutex engine;
    int64_t started = std::time(nullptr);
    // ---- scheduler: one engine thread, requests on model slots, one step (a prefill segment or a decoding
    // round) per running request in turn
    struct Job {
        std::vector<int32_t> prompt;
        SamplingParams sp;
        std::vector<VisionImage> images;
        std::mutex mu;
        std::condition_variable cv;
        std::vector<int32_t> tokens;  // delivered, not taken by the request thread yet
        bool done = false, cancel = false;
        GenerationResult gen;
        std::string error;
    };
    std::vector<std::unique_ptr<Generator>> gens;    // one per model slot
    std::vector<std::shared_ptr<Job>> running;      // per slot
    std::vector<uint64_t> slot_used;                // last use (slot choice among equals)
    std::deque<std::shared_ptr<Job>> queue;
    std::mutex sched_mu;
    std::condition_variable sched_cv;
    std::thread sched_thread;
    uint64_t sched_tick = 0;
    uint64_t kv_budget = 0;                      // device bytes for the KV caches of all slots
    std::atomic<uint64_t> kv_used{0}, kv_evictions{0}, device_free_bytes{0}, device_total_bytes{0};
    std::atomic<uint32_t> slots_active{0}, slots_decoding{0}, slots_prefilling{0};
    std::atomic<uint64_t> live_decode_tokens{0}, live_decode_rounds{0}, live_prefill_tokens{0};
    static constexpr uint32_t kPrefillStep = 2048;      // concurrent prefill step: caps decode inter-token stall
    static constexpr uint32_t kPrefillStepSolo = 4096;  // solo prefill step: unlocks full T=4096 prefill throughput
    std::mutex stats_mu;
    PrefixCache::Stats prefix_stats;
    std::atomic<uint64_t> ink_snap_used_bytes{0}, ink_snap_budget_live{0};
    std::atomic<size_t> ink_snap_count{0};
    std::atomic<uint64_t> ink_snap_hits{0}, ink_snap_misses{0}, ink_snap_restored_tokens{0};
    std::mutex cfg_mu;
    std::condition_variable cfg_cv;
    bool prefix_budget_pending = false;
    uint64_t prefix_budget_req = 0;

    bool has_pending_prefix_budget() {
        std::lock_guard lk(cfg_mu);
        return prefix_budget_pending;
    }
    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
        if (inkling) {
            ink_snap_budget = req;
            ink_snap_budget_live.store(req, std::memory_order_relaxed);
            uint64_t held = 0;
            for (const auto& sn : ink_snaps) held += sn.bytes;
            if (held > ink_snap_budget) {
                stream->synchronize();
                while (held > ink_snap_budget && !ink_snaps.empty()) {
                    size_t v = 0;
                    for (size_t i = 1; i < ink_snaps.size(); ++i)
                        if (ink_snaps[i].used < ink_snaps[v].used) v = i;
                    held -= ink_snaps[v].bytes;
                    ink_snaps.erase(ink_snaps.begin() + long(v));
                }
            }
            ink_snap_used_bytes.store(held, std::memory_order_relaxed);
            ink_snap_count.store(ink_snaps.size(), std::memory_order_relaxed);
            std::fprintf(stderr, "[g2e] inkling2 host-RAM prefix cache budget updated: %.1f GiB (resident %.2f GiB)\n",
                         double(ink_snap_budget) / double(1ull << 30), double(held) / double(1ull << 30));
        } else if (qwen4_exp) {
            q4e_snap_budget = req;
            ink_snap_budget_live.store(req, std::memory_order_relaxed);
            if (!q4e_snap_budget) {
                for (auto& st : q4e_slots) {
                    st.snap_pending = false;
                    st.snap_end_logits.clear();
                }
            }
            uint64_t held = 0;
            for (const auto& sn : q4e_snaps) held += sn.bytes;
            if (held > q4e_snap_budget) {
                stream->synchronize();
                while (held > q4e_snap_budget && !q4e_snaps.empty()) {
                    size_t v = 0;
                    for (size_t i = 1; i < q4e_snaps.size(); ++i)
                        if (q4e_snaps[i].used < q4e_snaps[v].used) v = i;
                    held -= q4e_snaps[v].bytes;
                    q4e_snaps.erase(q4e_snaps.begin() + long(v));
                }
            }
            ink_snap_used_bytes.store(held, std::memory_order_relaxed);
            ink_snap_count.store(q4e_snaps.size(), std::memory_order_relaxed);
            std::fprintf(stderr, "[g2e] qwen4_exp host-RAM prefix cache budget updated: %.1f GiB (resident %.2f GiB)\n",
                         double(q4e_snap_budget) / double(1ull << 30), double(held) / double(1ull << 30));
        } else if (qwen4_moe) {
            q4m_snap_budget = req;
            ink_snap_budget_live.store(req, std::memory_order_relaxed);
            if (!q4m_snap_budget) {
                for (auto& st : q4m_slots) {
                    st.snap_pending = false;
                    st.snap_end_logits.clear();
                }
            }
            uint64_t held = 0;
            for (const auto& sn : q4m_snaps) held += sn.bytes;
            if (held > q4m_snap_budget) {
                stream->synchronize();
                while (held > q4m_snap_budget && !q4m_snaps.empty()) {
                    size_t v = 0;
                    for (size_t i = 1; i < q4m_snaps.size(); ++i)
                        if (q4m_snaps[i].used < q4m_snaps[v].used) v = i;
                    held -= q4m_snaps[v].bytes;
                    q4m_snaps.erase(q4m_snaps.begin() + long(v));
                }
            }
            ink_snap_used_bytes.store(held, std::memory_order_relaxed);
            ink_snap_count.store(q4m_snaps.size(), std::memory_order_relaxed);
            std::fprintf(stderr, "[g2e] qwen4_moe host-RAM prefix cache budget updated: %.1f GiB (resident %.2f GiB)\n",
                         double(q4m_snap_budget) / double(1ull << 30), double(held) / double(1ull << 30));
        } else if (prefix) {
            prefix->set_host_budget(req);
            const auto st = prefix->stats();
            {
                std::lock_guard slk(stats_mu);
                prefix_stats = st;
            }
            std::fprintf(stderr, "[g2e] prefix cache budget updated: %.1f GiB host (resident %.2f GiB, spare %.2f GiB)\n",
                         double(st.host_budget) / double(1ull << 30), double(st.host_bytes) / double(1ull << 30),
                         double(st.spare_bytes) / double(1ull << 30));
        }
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
    }
    void set_host_prefix_budget(uint64_t bytes) {
        {
            std::lock_guard slk(sched_mu);
            std::lock_guard clk(cfg_mu);
            prefix_budget_req = bytes;
            prefix_budget_pending = true;
        }
        sched_cv.notify_one();
        std::unique_lock lk(cfg_mu);
        cfg_cv.wait_for(lk, std::chrono::seconds(60), [&] { return !prefix_budget_pending; });
    }

    static constexpr uint64_t kMarginBytes = 4ull << 30;  // device memory kept free for workspace growth
    size_t queued() {
        std::lock_guard lk(sched_mu);
        return queue.size();
    }
    void submit(std::shared_ptr<Job> job) {
        {
            std::lock_guard lk(sched_mu);
            queue.push_back(std::move(job));
        }
        sched_cv.notify_one();
    }
    // a free slot for the job: the one whose history it extends the most, else one without KV caches, else the least
    // recently used (its state is in the prefix cache); -1: none free
    int pick_slot(const Job& job) const {
        int best = -1;
        size_t best_match = 0;
        bool best_empty = false;
        for (size_t s = 0; s < gens.size(); ++s) {
            if (running[s]) continue;
            const auto& h = gens[s]->history();
            const size_t match = job.images.empty() && h.size() < job.prompt.size() &&
                                 std::equal(h.begin(), h.end(), job.prompt.begin()) ? h.size() : 0;
            const bool empty = model->slot_kv(uint32_t(s)) == 0;
            const bool better = best < 0 || match > best_match ||
                                (match == best_match && (empty > best_empty ||
                                                         (empty == best_empty && slot_used[s] < slot_used[size_t(best)])));
            if (better) {
                best = int(s);
                best_match = match;
                best_empty = empty;
            }
        }
        return best;
    }
    // dynamic KV: make room for `extra` more bytes on `slot` by freeing idle slots, least recently used first
    bool reserve_kv(uint32_t slot, uint64_t extra) {
        while (model->kv_total() + extra > kv_budget) {
            int v = -1;
            for (size_t s = 0; s < gens.size(); ++s)
                if (s != slot && !running[s] && model->slot_kv(uint32_t(s)) &&
                    (v < 0 || slot_used[s] < slot_used[size_t(v)]))
                    v = int(s);
            if (v < 0) return false;
            gens[size_t(v)]->release();
            ++kv_evictions;
        }
        return true;
    }
    // the KV bytes a job takes at its start (Generator::begin)
    uint64_t kv_estimate(const Job& job) const {
        const uint32_t P = uint32_t(job.prompt.size());
        const uint32_t want = std::min<uint32_t>(opt.max_model_len, P + std::min<uint32_t>(job.sp.max_tokens, 2048) + 17);
        return model->kv_bytes_for(model->round_capacity(want));
    }
    void begin_job(size_t s, const std::shared_ptr<Job>& job) {
        Generator& g = *gens[s];
        // images: features of every image, then one span per placeholder run (in prompt order); the image prefill
        // runs in the generator's first step, right below (the feature buffer is shared)
        std::vector<Qwen35::ImageSpan> spans;
        const auto& prompt = job->prompt;
        if (!job->images.empty()) {
            if (dspeed) dspeed->flush_pending();
            const auto& images = job->images;
            uint64_t rows = 0;
            for (const auto& im : images) rows += im.tokens();
            const uint64_t bytes = rows * vision->out_hidden() * 2;
            if (!image_feats || image_feats->size() < bytes) image_feats = std::make_unique<DeviceBuffer>(*dev, bytes);
            uint64_t at = 0;
            size_t k = 0;
            for (size_t i = 0; i < prompt.size() && k < images.size();) {
                if (prompt[i] != vision->image_token()) { ++i; continue; }
                const auto& im = images[k++];
                vision->encode(im, *image_feats, at * vision->out_hidden() * 2);
                spans.push_back({uint32_t(i), im.grid_h / 2, im.grid_w / 2, image_feats.get(), at * vision->out_hidden() * 2});
                at += im.tokens();
                i += im.tokens();
            }
        }
        if (prefix && im_start >= 0) {  // snapshots at the last two message starts (last user message, assistant header)
            std::vector<uint32_t> points;
            for (size_t i = prompt.size(); i-- > 0 && points.size() < 2;)
                if (prompt[i] == im_start) points.push_back(uint32_t(i));
            g.set_snapshot_points(std::move(points));
        }
        Job* jp = job.get();
        g.start(prompt, job->sp, [this, jp](std::span<const int32_t> toks) {
            if (!toks.empty()) {
                live_decode_tokens.fetch_add(toks.size(), std::memory_order_relaxed);
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
            }
            std::lock_guard lk(jp->mu);
            jp->tokens.insert(jp->tokens.end(), toks.begin(), toks.end());
            jp->cv.notify_one();
            return !jp->cancel;
        }, spans);
        running[s] = job;
        slot_used[s] = ++sched_tick;
        if (!spans.empty()) step_job(s);  // the image prefill while the features are in place
    }
    void finish_job(size_t s, GenerationResult gen, std::string error) {
        auto job = std::move(running[s]);
        running[s].reset();
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(gen);
            job->error = std::move(error);
            job->done = true;
            job->cv.notify_one();
        }
    }
    void save_slot_prefix(size_t s) {
        if (!prefix) return;
        try {
            gens[s]->save_prefix();
            std::lock_guard lk(stats_mu);
            prefix_stats = prefix->stats();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] slot %zu: prefix cache save failed: %s\n", s, e.what());
        }
    }
    void step_job(size_t s, uint32_t prefill_step = kPrefillStep) {
        Generator& g = *gens[s];
        try {
            const size_t p0 = g.prefill_done();
            const bool done = g.step(prefill_step);
            const size_t p1 = g.prefill_done();
            if (p1 > p0) live_prefill_tokens.fetch_add(p1 - p0, std::memory_order_relaxed);
            if (done) {
                finish_job(s, g.take_result(), "");
                save_slot_prefix(s);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] slot %zu: %s\n", s, e.what());
            try { g.abort(); } catch (...) {}
            finish_job(s, {}, e.what());
        }
    }
    void step_batch_jobs(const std::vector<size_t>& group) {
        std::vector<Generator*> gp;
        for (size_t s : group) gp.push_back(gens[s].get());
        try {
            const auto done = Generator::step_batch(gp);
            std::vector<size_t> to_save;
            for (size_t k = 0; k < group.size(); ++k)
                if (done[k]) {
                    finish_job(group[k], gens[group[k]]->take_result(), "");
                    to_save.push_back(group[k]);
                }
            for (size_t s : to_save) save_slot_prefix(s);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] batched round: %s\n", e.what());
            for (size_t s : group) {
                if (!running[s]) continue;
                try { gens[s]->abort(); } catch (...) {}
                finish_job(s, {}, e.what());
            }
        }
    }
    void scheduler() {
        while (true) {
            std::vector<std::shared_ptr<Job>> starting;
            std::vector<size_t> where;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&] {
                    if (has_pending_prefix_budget()) return true;
                    if (!queue.empty()) return true;
                    for (const auto& r : running) if (r) return true;
                    return false;
                });
                uint64_t held = 0;  // KV of the running requests (and of those admitted now)
                for (size_t s = 0; s < gens.size(); ++s)
                    if (running[s]) held += model->slot_kv(uint32_t(s));
                while (!queue.empty()) {
                    auto& job = queue.front();
                    const uint64_t need = kv_estimate(*job);
                    if (need > kv_budget) {  // never fits
                        std::lock_guard jl(job->mu);
                        job->error = "not enough device memory for the KV cache of this request";
                        job->done = true;
                        job->cv.notify_one();
                        queue.pop_front();
                        continue;
                    }
                    if (held + need > kv_budget) break;  // wait for running requests to finish
                    const int s = pick_slot(*job);
                    if (s < 0) break;
                    held += need;
                    running[size_t(s)] = job;  // reserved (begin_job below, outside the lock)
                    starting.push_back(job);
                    where.push_back(size_t(s));
                    queue.pop_front();
                }
            }
            apply_pending_prefix_budget();
            for (size_t k = 0; k < starting.size(); ++k) {
                try {
                    begin_job(where[k], starting[k]);
                } catch (const std::exception& e) {
                    try { gens[where[k]]->abort(); } catch (...) {}
                    finish_job(where[k], {}, e.what());
                }
            }
            // decoding first (one round each), then one prefill segment of the oldest prompt (first come first
            // served: its first token comes as early as possible, later prompts wait their turn instead of all
            // finishing together; the decoding requests stall for at most one segment per pass)
            // the decoding rounds of greedy text requests are batched: one verification forward for up to
            // kMaxBatch slots (the dense layers read their weights once); the others step one by one
            static const bool no_batch = std::getenv("G2E_NO_BATCH") != nullptr;
            int oldest = -1;
            bool has_decoding = false;
            std::vector<size_t> batch;
            for (size_t s = 0; s < gens.size(); ++s) {
                if (!running[s] || !gens[s]->busy()) continue;
                if (gens[s]->prefilling()) {
                    if (oldest < 0 || slot_used[s] < slot_used[size_t(oldest)]) oldest = int(s);
                } else if (!no_batch && gens[s]->batchable()) {
                    has_decoding = true;
                    batch.push_back(s);
                } else {
                    has_decoding = true;
                    step_job(s);
                }
            }
            for (size_t k = 0; k < batch.size(); k += Qwen35::kMaxBatch) {
                const std::vector<size_t> group(batch.begin() + long(k),
                                                batch.begin() + long(std::min<size_t>(batch.size(), k + Qwen35::kMaxBatch)));
                if (group.size() == 1) step_job(group[0]);
                else step_batch_jobs(group);
            }
            if (oldest >= 0) step_job(size_t(oldest), has_decoding ? kPrefillStep : kPrefillStepSolo);
            uint32_t active = 0, decoding = 0, prefilling = 0;
            for (size_t s = 0; s < running.size(); ++s) {
                if (!running[s]) continue;
                ++active;
                if (gens[s]->busy() && gens[s]->prefilling()) ++prefilling;
                else ++decoding;
            }
            kv_used = model->kv_total();
            slots_active = active;
            slots_decoding = decoding;
            slots_prefilling = prefilling;
        }
    }

    struct Totals {  // since start (updated under stats_mu)
        uint64_t requests = 0, cached_requests = 0, prompt_tokens = 0, cached_tokens = 0;
    } totals;

    void load() {
        if (inkling) return load_inkling();
        if (qwen4_exp) return load_q4e();
        if (qwen4_moe) return load_q4m();
        tok = std::make_unique<Tokenizer>(opt.model_dir + "/tokenizer.json");
        tpl = std::make_unique<ChatTemplate>(read_file(opt.model_dir + "/chat_template.jinja"));
        const auto gc = ojson::parse(read_file(opt.model_dir + "/generation_config.json"));
        for (const char* k : {"temperature", "top_p", "top_k", "min_p"})
            if (gc.contains(k)) gen_defaults[k] = gc[k];
        if (gc.contains("eos_token_id")) {
            if (gc["eos_token_id"].is_array()) for (auto& e : gc["eos_token_id"]) eos.push_back(e.get<int32_t>());
            else eos.push_back(gc["eos_token_id"].get<int32_t>());
        }
        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const auto up = target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] target weights %.2f GiB in %.1f s\n", up.gib, up.seconds);
        model = std::make_unique<Qwen35>(*dev, *stream, *target, opt.max_model_len, 1);
        if (!opt.draft_pack.empty()) {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto du = draft->upload(*dev, *stream);
            if (DSpeed::is_dspeed_pack(*draft)) {
                dspeed = std::make_unique<DSpeed>(*dev, *stream, *draft, *target, opt.max_model_len);
                model->set_capture(dspeed->target_layers());
                std::fprintf(stderr, "[g2e] DSpeed drafter weights %.2f GiB in %.1f s\n", du.gib, du.seconds);
            } else {
                drafter = std::make_unique<DSpine>(*dev, *stream, *draft, *target, opt.max_model_len);
                model->set_capture(drafter->target_layers());
                std::fprintf(stderr, "[g2e] drafter weights %.2f GiB in %.1f s\n", du.gib, du.seconds);
            }
        }
        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            vision = std::make_unique<Vision>(*dev, *stream, *vpack);
            if (!opt.max_image_pixels) opt.max_image_pixels = std::min<uint64_t>(vision->max_pixels(), 4194304ull);
            std::fprintf(stderr, "[g2e] vision weights %.2f GiB in %.1f s (images up to %llu pixels)\n", vu.gib, vu.seconds,
                         (unsigned long long)opt.max_image_pixels);
        }
        gen = std::make_unique<Generator>(*model, drafter.get(), eos, opt.max_model_len);
        if (dspeed) gen->set_dspeed(dspeed.get());
        {   // prefix cache: G2E_PREFIX_CACHE_GB of host memory (default 64, 0: off, live-resizable via /v1/prefix_cache),
            // G2E_PREFIX_DISK_DIR + G2E_PREFIX_DISK_GB for a disk tier
            const char* gb = std::getenv("G2E_PREFIX_CACHE_GB");
            const double host_gb = std::max(0.0, gb ? std::atof(gb) : 64.0);
            const char* dir = std::getenv("G2E_PREFIX_DISK_DIR");
            const char* dgb = std::getenv("G2E_PREFIX_DISK_GB");
            prefix = std::make_unique<PrefixCache>(*dev, *model, drafter.get(), uint64_t(host_gb * (1ull << 30)),
                                                   dir ? dir : "", uint64_t((dgb ? std::atof(dgb) : 0.0) * (1ull << 30)),
                                                   dspeed.get());
            gen->set_prefix_cache(prefix.get());
            prefix_stats = prefix->stats();
            const auto ims = tok->encode("<|im_start|>");
            if (ims.size() == 1) im_start = ims[0];
            std::fprintf(stderr, "[g2e] prefix cache: %.0f GiB host%s%s\n", host_gb, dir ? ", disk " : "", dir ? dir : "");
        }
        // every recipe a request can need (compiled once, then loaded from the recipe cache)
        const auto p0 = std::chrono::steady_clock::now();
        auto report = [&](const char* what) {
            return [what, p0](size_t done, size_t total) {
                if (done == total || done % 20 == 0)
                    std::fprintf(stderr, "[g2e] %s recipes %zu/%zu (%.0f s)\n", what, done, total,
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count());
            };
        };
        model->precompile(report("target"));
        if (drafter) drafter->precompile(report("drafter"));
        if (dspeed) dspeed->precompile(report("dspeed"));
        // warm-up: load (or compile) the recipes of a short request, greedy and sampled
        const auto w0 = std::chrono::steady_clock::now();
        const auto ids = tok->encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
        SamplingParams sp;
        sp.temperature = 0;
        sp.max_tokens = 40;
        gen->generate(ids, sp, [](std::span<const int32_t>) { return true; });
        sp.temperature = 1;
        sp.top_k = 20;
        sp.max_tokens = 4;
        gen->generate(ids, sp, [](std::span<const int32_t>) { return true; });
        gen->reset();
        std::fprintf(stderr, "[g2e] warm-up %.1f s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count());
        // slots: up to opt.slots requests at once, each up to max_model_len; the KV caches are allocated as the
        // requests need them, within one budget (the device memory left, less a margin for workspace growth)
        gens.push_back(std::move(gen));
        for (uint32_t k = 1; k < opt.slots; ++k) {
            const uint32_t s = model->add_slot(0);
            if (drafter) drafter->add_slot();
            if (dspeed) dspeed->add_slot();
            auto g = std::make_unique<Generator>(*model, drafter.get(), eos, opt.max_model_len);
            if (dspeed) g->set_dspeed(dspeed.get());
            g->set_slot(s);
            if (prefix) g->set_prefix_cache(prefix.get());
            gens.push_back(std::move(g));
        }
        running.resize(gens.size());
        slot_used.assign(gens.size(), 0);
        const uint64_t held = model->kv_total(), free_now = dev->info().free_bytes;
        kv_budget = opt.kv_gib > 0 ? uint64_t(opt.kv_gib * double(1ull << 30))
                                   : held + (free_now > kMarginBytes ? free_now - kMarginBytes : 0);
        gens[0]->release();  // slot 0's warm-up caches go back to the budget
        for (auto& g : gens) {
            g->set_kv_reserve([this](uint32_t slot, uint64_t extra) { return reserve_kv(slot, extra); });
            g->set_defer_prefix_save(true);
        }
        std::fprintf(stderr, "[g2e] %u slots, dynamic KV caches: budget %.1f GiB = %.0fK context rows in all (device free %.1f GiB)\n",
                     opt.slots, double(kv_budget) / (1ull << 30),
                     double(kv_budget) / double(model->kv_bytes_for(1)) / 1024.0, double(free_now) / (1ull << 30));
        sched_thread = std::thread([this] { scheduler(); });
        sched_thread.detach();
    }


    // ---- Inkling-2 engine --------------------------------------------------------------------------------------
    void load_inkling() {
        opt.max_model_len = (opt.max_model_len + 1023u) / 1024u * 1024u;
        opt.slots = std::clamp(opt.slots, 1u, 8u);
        tok = std::make_unique<Tokenizer>(opt.model_dir + "/tokenizer.json");
        tpl = std::make_unique<ChatTemplate>(read_file(opt.model_dir + "/chat_template.jinja"));
        const auto gc = ojson::parse(read_file(opt.model_dir + "/generation_config.json"));
        for (const char* k : {"temperature", "top_p", "top_k", "min_p"})
            if (gc.contains(k)) gen_defaults[k] = gc[k];
        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const auto up = target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] inkling2 weights %.2f GiB in %.1f s\n", up.gib, up.seconds);
        const uint32_t init_cap = std::min<uint32_t>(opt.max_model_len, 16384u);
        ink = std::make_unique<Inkling2>(*dev, *stream, *target, opt.max_model_len, opt.slots, init_cap);
        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            ink_vision = std::make_unique<InklingVision>(*dev, *stream, *vpack);
            // one image token per 40x40 cell; larger images are shrunk to fit (default 4096 tokens)
            if (opt.max_image_pixels) ink_max_image_tokens = uint32_t(std::max<uint64_t>(1, opt.max_image_pixels / 1600));
            std::fprintf(stderr, "[g2e] inkling vision weights %.2f GiB in %.1f s (images up to %u tokens)\n", vu.gib, vu.seconds,
                         ink_max_image_tokens);
        }
        eos = {ink->config().eos};
        if (gc.contains("eos_token_id")) {
            eos.clear();
            if (gc["eos_token_id"].is_array()) for (auto& e : gc["eos_token_id"]) eos.push_back(e.get<int32_t>());
            else eos.push_back(gc["eos_token_id"].get<int32_t>());
        }
        const std::string eng_summary = ink->engine_summary();
        std::fprintf(stderr, "[g2e] inkling2 engine: %s\n", eng_summary.c_str());
        // the drafts are verified through the Direct engine: without it the drafter would only take device memory
        const bool can_spec = ink_spec_on();
        if (!opt.draft_pack.empty() && !can_spec)
            std::fprintf(stderr, "[g2e] inkling2: --draft-pack ignored (speculation needs the Direct engine)\n");
        if (!opt.draft_pack.empty() && can_spec && !std::getenv("G2E_INK_NO_SPEC")) {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto du = draft->upload(*dev, *stream);
            ink_drafter = std::make_unique<InkDSpark>(*dev, *stream, *draft, *target, opt.max_model_len);
            std::fprintf(stderr, "[g2e] inkling2 DSpark drafter %.2f GiB in %.1f s (max ctx %u)\n", du.gib, du.seconds,
                         ink_drafter->max_context());
        }
        // warm-up: Direct decode + DSpark first (allocates Synapse workspace before BF16 cache sizing), then
        // explicit BF16 cache sizing once all packs are loaded, then prefill warm-up
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> ids = tok->encode(tpl->render({{"messages", ojson::array({{{"role", "user"}, {"content", "Hello"}}})},
                                                           {"add_generation_prompt", true}}));
        while (ids.size() < 511) ids.push_back(ids.back());
        const bool direct_active = ink->direct_engine();
        const bool direct_full_dec = ink->direct_full_decode();
        if (direct_full_dec) {
            if (ink_drafter) {
                ink->set_aux_capture(true);
                ink->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
                ink_drafter->precompile();
                ink_drafter->append(ink->taps(), 0, ink->tap_stride(), 1, 0);
                ink->invalidate_sram();
                const auto d = ink_drafter->draft(ids.back(), ink->position(), ink->taps(), 0, ink->tap_stride(), 3);
                ink->invalidate_sram();
                {
                    std::mt19937_64 warm_rng(42);
                    (void)ink_drafter->draft_sampled(ids.back(), ink->position(), ink->taps(), 0, ink->tap_stride(),
                                                     0.7f, 50, 0.95f, 0.0f, warm_rng, 3);
                    ink->invalidate_sram();
                }
                for (uint32_t T = 2; T <= 4; ++T) {
                    if (!ink->can_verify(T)) continue;
                    std::vector<int32_t> blk = {ids.back()};
                    blk.insert(blk.end(), d.begin(), d.begin() + (T - 1));
                    ink->verify(blk);
                    ink->accept(1);
                }
                ink->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
                ink->set_aux_capture(false);
                ink_drafter->reset();
            } else {
                for (int i = 0; i < 3; ++i) ink->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
            }
            ink->reset();
        }
        // Size the static BF16 expert cache once all packs and non-prefill workspaces are resident.
        // InkDirect::init_bf16_cache reserves kMarginBytes (4 GiB) + max(0, kv_need_bytes - ink->kv_total());
        // pass target KV need plus any unallocated lazy DSpark KV slots. No-op in Synapse-only mode (24/24 expanded at load).
        const uint64_t dspark_kv_total = ink_drafter ? uint64_t(opt.slots) * ink_drafter->slot_bytes() : 0;
        const uint64_t dspark_kv_held = (ink_drafter && ink_drafter->slot_allocated(0)) ? ink_drafter->slot_bytes() : 0;
        const uint64_t dspark_kv_unalloc = dspark_kv_total - dspark_kv_held;
        const uint64_t kv_rows_need = std::min<uint64_t>(uint64_t(opt.slots) * opt.max_model_len, 1048576ull);
        const uint64_t target_kv_need = opt.kv_gib > 0 ? uint64_t(opt.kv_gib * double(1ull << 30))
                                                       : ink->kv_bytes_for(uint32_t(kv_rows_need));
        ink->init_bf16_cache(target_kv_need + dspark_kv_unalloc);
        // Prefill warm-up: masked short/tail prefill, full 1024-token chunk, and (when Direct decode was off) decode
        ink->forward(ids, true);
        if (!direct_full_dec) {
            for (int i = 0; i < 3; ++i) ink->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
        }
        {
            std::vector<int32_t> big = ids;
            while (big.size() < 1024) big.push_back(ids.back());
            for (const size_t n : {size_t(17), size_t(1024)}) {
                ink->reset();
                ink->forward(std::span<const int32_t>(big.data(), n), true);
            }
            ink->reset();
        }
        if (ink_drafter) {
            ink->reset();
            ink->set_aux_capture(true);
            ink->set_tap_hook([&](uint32_t p0, uint32_t n) {
                ink_drafter->append(ink->taps(), 0, ink->tap_stride(), n, p0);
                ink->invalidate_sram();
            });
            ink->forward(ids, true);
            ink->set_tap_hook({});
            ink->set_aux_capture(false);
            ink_drafter->reset();
            ink_drafter->set_slot_allocated(0, false);
        }
        ink->reset();
        ink->set_capacity(0);
        // Create remaining slots lazily (0 KV bytes) and fix the shared dynamic KV budget from what is left
        for (uint32_t k = 1; k < opt.slots; ++k) {
            ink->add_slot(0);
            if (ink_drafter) ink_drafter->add_slot(false);
        }
        ink->select_slot(0);
        const auto dinfo = dev->info();
        const uint64_t free_now = dinfo.free_bytes;
        device_free_bytes = free_now;
        device_total_bytes = dinfo.total_bytes;
        const uint64_t reserve = kMarginBytes + dspark_kv_total;
        const uint64_t max_kv = free_now > reserve ? free_now - reserve : 0;
        if (opt.kv_gib > 0) {
            const uint64_t req_kv = uint64_t(opt.kv_gib * double(1ull << 30));
            if (req_kv > max_kv) {
                std::fprintf(stderr, "[g2e] inkling2: --kv-cache-gib %.2f exceeds available %.2f GiB (after %.0f GiB margin%s); clamping\n",
                             opt.kv_gib, double(max_kv) / double(1ull << 30), double(kMarginBytes) / double(1ull << 30),
                             dspark_kv_total ? " + drafter KV" : "");
                kv_budget = max_kv;
            } else {
                kv_budget = req_kv;
            }
        } else {
            kv_budget = max_kv;
        }
        ink_slots.resize(opt.slots);
        kv_used = ink->kv_total();
        const auto& icfg = ink->config();
        ink_bf16_cached = 0;
        ink_bf16_total = icfg.layers;
        for (uint32_t L = 0; L < icfg.layers; ++L)
            if (ink->bf16_layer(L).cached) ++ink_bf16_cached;
        ink_bf16_staging = ink->bf16_staging_w13() != 0;
        const uint64_t layer_bf16_bytes = ((ink->bf16_w13_bytes() + 255ull) & ~255ull) +
                                          ((ink->bf16_w2_bytes() + 255ull) & ~255ull);
        ink_bf16_bytes = uint64_t(ink_bf16_cached + (ink_bf16_staging ? 1u : 0u)) * layer_bf16_bytes;
        if (!direct_active) {
            ink_bf16_mode = "synapse";
        } else {
            const char* env = std::getenv("G2E_INK_BF16_CACHE");
            ink_bf16_mode = (env && *env) ? std::string(env) : std::string("auto");
        }
        ink_dspark_kv_reserve = dspark_kv_total;
        ink_kv_budget_tokens = kv_budget / ink->kv_bytes_for(1);
        std::fprintf(stderr, "[g2e] inkling2 warm-up %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count());
        const std::string dspark_note = dspark_kv_total
            ? ", drafter KV reserve " + std::to_string(uint64_t(std::llround(double(dspark_kv_total) / double(1ull << 20)))) + " MiB"
            : std::string();
        std::fprintf(stderr, "[g2e] inkling2 %u slots (max ctx %u, batched Direct=%d): bf16_cache mode=%s %u/%u layers%s (%.2f GiB), "
                             "KV budget %.2f GiB (%llu tokens = %.0fK)%s (device free %.2f GiB)\n",
                     opt.slots, opt.max_model_len, int(ink->can_decode_batch()),
                     ink_bf16_mode.c_str(), ink_bf16_cached, ink_bf16_total, ink_bf16_staging ? "+staging" : "",
                     double(ink_bf16_bytes) / double(1ull << 30),
                     double(kv_budget) / double(1ull << 30), (unsigned long long)ink_kv_budget_tokens,
                     double(ink_kv_budget_tokens) / 1024.0, dspark_note.c_str(), double(free_now) / double(1ull << 30));
        {
            const char* e = std::getenv("G2E_INK_SNAPSHOT_GB");
            ink_snap_budget = uint64_t(std::max(0.0, e ? std::atof(e) : 32.0) * double(1ull << 30));
            ink_snap_budget_live.store(ink_snap_budget, std::memory_order_relaxed);
            std::fprintf(stderr, "[g2e] inkling2 host-RAM prefix cache budget %.1f GiB\n", double(ink_snap_budget) / double(1ull << 30));
        }
        sched_thread = std::thread([this] { ink_scheduler(); });
        sched_thread.detach();
    }

    // Exact filtered target probability distribution (vLLM order: temperature, top_k, top_p, min_p).
    static std::vector<std::pair<int32_t, double>> build_target_dist(const float* lg, size_t V, const SamplingParams& p) {
        if (p.greedy()) {
            return {{fast_max_and_argmax(lg, V).second, 1.0}};
        }
        const float inv_t = 1.0f / p.temperature;
        std::vector<std::pair<float, int32_t>> c;
        auto cmp = [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        if (p.top_k > 0 && size_t(p.top_k) <= 512 && size_t(p.top_k) < V) {
            // Fast 1-pass exact min-heap for top_k (skips >99.7% of vocab with a single float compare).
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
                // Exact 2-stage AVX2 top-p: 1 vectorized pass gives exact full Z_total + small upper tail (z > -8).
                // Since every uncollected token has z <= hi_z, if sum(hi) >= top_p * Z_total, the exact top_p
                // prefix is mathematically guaranteed to lie inside c (sorting ~50-400 tokens instead of 100K!).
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
                // Stage 2: expand to z > -12.0 (Z_total already exact!)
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

    template <typename PartT, typename FallbackFn>
    static std::vector<std::pair<int32_t, double>> build_target_dist_topk64(
        const PartT& part, size_t V, const SamplingParams& p, FallbackFn&& fallback_row) {
        std::array<std::pair<float, int32_t>, 768> items;
        size_t n_pass = 0;
        const float mb = part.max_bound;
        for (size_t i = 0; i < 768; ++i) {
            const float v = part.val[i];
            if (v > mb) items[n_pass++] = {v, part.idx[i]};
        }
        auto cmp = [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        if (p.greedy()) {
            if (n_pass >= 1u) {
                const auto it = std::min_element(items.begin(), items.begin() + long(n_pass), cmp);
                return {{it->second, 1.0}};
            }
            const float* row = fallback_row(part.row_xsc);
            return {{fast_max_and_argmax(row, V).second, 1.0}};
        }
        const size_t K = std::clamp<size_t>(size_t(p.top_k), 1u, 64u);
        if (n_pass < K) {
            const float* row = fallback_row(part.row_xsc);
            return build_target_dist(row, V, p);
        }
        std::partial_sort(items.begin(), items.begin() + long(K), items.begin() + long(n_pass), cmp);
        const float inv_t = 1.0f / p.temperature;
        const float mx = items[0].first;
        std::vector<std::pair<float, int32_t>> c;
        c.reserve(K);
        for (size_t i = 0; i < K; ++i) {
            const float z = (items[i].first - mx) * inv_t;
            if (z > -30.f) c.push_back({z, items[i].second});
            else break;
        }
        if (c.empty()) return {{items[0].second, 1.0}};
        double sum = 0.0;
        std::vector<double> pr(c.size());
        for (size_t i = 0; i < c.size(); ++i) sum += pr[i] = std::exp(double(c[i].first));
        size_t n = c.size();
        if (p.top_p < 1.0f) {
            double acc = 0.0;
            for (size_t i = 0; i < c.size(); ++i) {
                acc += pr[i] / sum;
                if (acc >= p.top_p) { n = i + 1; break; }
            }
        }
        if (p.min_p > 0.0f) {
            const double thr = double(p.min_p) * pr[0];
            size_t m = 0;
            while (m < n && pr[m] >= thr) ++m;
            n = std::max<size_t>(m, 1u);
        }
        double tot = 0.0;
        for (size_t i = 0; i < n; ++i) tot += pr[i];
        std::vector<std::pair<int32_t, double>> dist;
        dist.reserve(n);
        const double inv_tot = 1.0 / tot;
        for (size_t i = 0; i < n; ++i) dist.push_back({c[i].second, pr[i] * inv_tot});
        return dist;
    }

    static int32_t draw_dist(const std::vector<std::pair<int32_t, double>>& dist, std::mt19937_64& rng) {
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        for (const auto& [id, pr] : dist) {
            u -= pr;
            if (u <= 0.0) return id;
        }
        return dist.back().first;
    }

    // temperature / top-k / top-p / min-p sampling over the logits (vLLM order: temperature, then the filters)
    static int32_t sample_logits(const std::vector<float>& lg, const SamplingParams& p, std::mt19937_64& rng) {
        if (p.greedy()) return fast_max_and_argmax(lg.data(), lg.size()).second;
        if (p.top_k <= 0 && p.top_p >= 1.0f && p.min_p <= 0.0f) {
            // Zero-sort exact O(V) AVX2+FMA fast path for pure temperature sampling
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

    uint64_t ink_job_salt(const Job& job) const {
        uint64_t salt = 0;
        for (const auto& im : job.images) {
            uint64_t hh = 0x9e3779b97f4a7c15ull ^ (uint64_t(im.grid_h) << 32 | im.grid_w);
            const auto* wds = reinterpret_cast<const uint32_t*>(im.patches.data());
            for (size_t i = 0; i < im.patches.size(); ++i) hh = (hh ^ wds[i]) * 0x100000001b3ull;
            salt = (salt ^ hh) * 0xff51afd7ed558ccdull;
        }
        return salt;
    }

    // speculation: on when the Direct engine verifies 4-token blocks (G2E_INK_SPEC=1 forces it on, 0 off)
    bool ink_spec_on() const {
        static const int spec_env = std::getenv("G2E_INK_SPEC") ? std::atoi(std::getenv("G2E_INK_SPEC")) : -1;
        return spec_env > 0 || (spec_env < 0 && ink->can_verify(4));
    }
    bool ink_job_spec(const Job& job) const {
        return ink_drafter && ink_spec_on() && job.prompt.size() + 16 < ink_drafter->max_context();
    }

    uint64_t ink_kv_estimate(const Job& job) const {
        const uint32_t P = uint32_t(job.prompt.size());
        const uint32_t want = std::min<uint32_t>(opt.max_model_len, P + std::min<uint32_t>(job.sp.max_tokens, 2048u) + 17u);
        return ink->kv_bytes_for(ink->round_capacity(want));
    }

    int pick_ink_slot(const Job& job, uint64_t salt, bool spec) const {
        int best = -1;
        size_t best_match = 0;
        int best_fit = -1;
        bool best_same = false;
        const uint32_t need_rows = uint32_t(job.prompt.size() + 16);
        const uint32_t cur_slot = ink->slot();
        for (uint32_t s = 0; s < ink_slots.size(); ++s) {
            const auto& st = ink_slots[s];
            if (st.phase != InkSlot::Idle) continue;
            const size_t match = job.images.empty() && st.salt == salt && !st.history.empty() &&
                                 (!spec || st.history_draft) && st.history.size() < job.prompt.size() &&
                                 ink->slot_position(s) == st.history.size() &&
                                 std::equal(st.history.begin(), st.history.end(), job.prompt.begin())
                                     ? st.history.size()
                                     : 0;
            const uint32_t cap = ink->slot_capacity(s);
            const int fit = cap >= need_rows ? 2 : (cap > 0 ? 1 : 0);
            // Among equally-fitting uncached slots, prefer the currently active slot whose prefill plans are already hot.
            const bool same = (s == cur_slot) && (fit == 2);
            const bool better = best < 0 || match > best_match ||
                                (match == best_match &&
                                 (fit > best_fit ||
                                  (fit == best_fit &&
                                   (same > best_same ||
                                    (same == best_same && st.used < ink_slots[size_t(best)].used)))));
            if (better) {
                best = int(s);
                best_match = match;
                best_fit = fit;
                best_same = same;
            }
        }
        return best;
    }

    bool reserve_ink_kv(uint32_t slot, uint32_t need_rows) {
        const uint32_t min_cap = ink->round_capacity(std::min<uint32_t>(need_rows, opt.max_model_len));
        const uint32_t cur_cap = ink->slot_capacity(slot);
        if (min_cap <= cur_cap) return true;
        const uint32_t grow_rows = std::max<uint32_t>(need_rows, cur_cap ? std::min<uint32_t>(cur_cap * 2u, opt.max_model_len) : 16384u);
        uint32_t want_cap = ink->round_capacity(std::min<uint32_t>(grow_rows, opt.max_model_len));
        if (want_cap > min_cap && ink->kv_total() + (ink->kv_bytes_for(want_cap) - ink->kv_bytes_for(cur_cap)) > kv_budget)
            want_cap = min_cap;
        const uint64_t delta = ink->kv_bytes_for(want_cap) - ink->kv_bytes_for(cur_cap);
        while (ink->kv_total() + delta > kv_budget) {
            int v = -1;
            for (uint32_t s = 0; s < ink_slots.size(); ++s) {
                if (s != slot && ink_slots[s].phase == InkSlot::Idle && ink->slot_capacity(s) > 0 &&
                    (v < 0 || ink_slots[s].used < ink_slots[size_t(v)].used))
                    v = int(s);
            }
            if (v < 0) return false;
            ink->select_slot(uint32_t(v));
            ink->set_capacity(0);
            ink_slots[size_t(v)].history.clear();
            ink_slots[size_t(v)].history_draft = false;
            if (ink_drafter) ink_drafter->set_slot_allocated(uint32_t(v), false);
            ++kv_evictions;
        }
        ink->select_slot(slot);
        ink->set_capacity(want_cap);
        kv_used = ink->kv_total();
        return true;
    }

    void ink_snapshot(uint32_t s, const std::vector<int32_t>& prompt, size_t n, uint64_t salt, bool with_draft,
                      uint32_t last_rows, const std::vector<float>* end_logits = nullptr) {
        if (!ink_snap_budget || n < 16) return;
        const bool want_draft = with_draft && ink_drafter != nullptr && ink_drafter->slot_allocated(s) &&
                                n <= ink_drafter->max_context();
        int existing = -1;
        for (size_t i = 0; i < ink_snaps.size(); ++i) {
            auto& sn = ink_snaps[i];
            if (sn.salt == salt && sn.tokens.size() == n && std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) {
                sn.used = ++ink_snap_tick;
                const bool need_draft = want_draft && !sn.has_draft;
                const bool need_logits = end_logits && !end_logits->empty() && sn.last_logits.empty();
                const bool need_taps = want_draft && end_logits && sn.last_taps.empty();
                if (!need_draft && !need_logits && !need_taps) return;
                existing = int(i);
                break;
            }
        }
        ink->select_slot(s);
        const uint64_t tbytes = (ink->state_bytes(uint32_t(n)) + 4095) / 4096 * 4096;
        const uint64_t bytes = tbytes + (want_draft ? ink_drafter->rows_bytes(uint32_t(n)) : 0);
        if (bytes > ink_snap_budget) return;
        try {
            if (existing >= 0) ink_snaps.erase(ink_snaps.begin() + existing);
            uint64_t held = 0;
            for (auto& sn : ink_snaps) held += sn.bytes;
            while (held + bytes > ink_snap_budget && !ink_snaps.empty()) {
                size_t v = 0;
                for (size_t i = 1; i < ink_snaps.size(); ++i) if (ink_snaps[i].used < ink_snaps[v].used) v = i;
                held -= ink_snaps[v].bytes;
                ink_snaps.erase(ink_snaps.begin() + long(v));
            }
            InkSnap sn;
            sn.tokens.assign(prompt.begin(), prompt.begin() + long(n));
            sn.salt = salt;
            sn.bytes = bytes;
            sn.used = ++ink_snap_tick;
            sn.has_draft = want_draft;
            sn.buf = std::make_unique<HostBuffer>(*dev, bytes);
            ink->save_state(*sn.buf, 0);
            sn.draft_off = want_draft ? tbytes : 0;
            if (want_draft) {
                ink_drafter->select_slot(s);
                ink_drafter->save_rows(*sn.buf, tbytes, uint32_t(n));
            }
            if (end_logits && !end_logits->empty()) {
                sn.last_logits = *end_logits;
                if (want_draft && last_rows > 0 && ink_taps_owner == int(s)) {
                    const uint64_t H = ink->config().hidden, rowb = H * 2;
                    const uint64_t row_off = uint64_t(last_rows - 1) * rowb;
                    HostBuffer th(*dev, 4 * rowb);
                    for (uint64_t k = 0; k < 4; ++k)
                        stream->download(ink->taps(), k * ink->tap_stride() + row_off, th, k * rowb, rowb);
                    stream->synchronize();
                    sn.last_taps.assign(th.as<uint16_t>(), th.as<uint16_t>() + 4 * H);
                } else {
                    stream->synchronize();
                }
            } else {
                stream->synchronize();
            }
            ink_snaps.push_back(std::move(sn));
            uint64_t held_now = 0;
            for (const auto& x : ink_snaps) held_now += x.bytes;
            ink_snap_used_bytes.store(held_now, std::memory_order_relaxed);
            ink_snap_count.store(ink_snaps.size(), std::memory_order_relaxed);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] inkling2: host snapshot skipped (%s)\n", e.what());
        }
    }

    bool ink_emit(uint32_t s, int32_t t) {
        auto& st = ink_slots[s];
        auto& job = *st.job;
        const auto& sp = job.sp;
        st.r.tokens.push_back(t);
        live_decode_tokens.fetch_add(1, std::memory_order_relaxed);
        bool cancel = false;
        {
            std::lock_guard lk(job.mu);
            job.tokens.push_back(t);
            job.cv.notify_one();
            cancel = job.cancel;
        }
        if (!sp.ignore_eos && std::find(eos.begin(), eos.end(), t) != eos.end()) { st.r.finish = "stop"; return false; }
        if (std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), t) != sp.stop_token_ids.end()) {
            st.r.finish = "stop";
            st.r.stop_token = t;
            return false;
        }
        if (cancel) { st.r.finish = "abort"; return false; }
        if (st.r.tokens.size() >= sp.max_tokens) { st.r.finish = "length"; return false; }
        return true;
    }

    void ink_finish_slot(uint32_t s, const std::string& error = "", bool drop_kv = false) {
        using clk = std::chrono::steady_clock;
        auto& st = ink_slots[s];
        auto job = std::move(st.job);
        st.phase = InkSlot::Idle;
        st.pending_imgs.clear();
        st.used = ++sched_tick;
        if (!error.empty()) {
            try {
                ink->select_slot(s);
                if (drop_kv) ink->set_capacity(0);
                else ink->reset();
            } catch (...) {}
            st.history.clear();
            st.history_draft = false;
            if (ink_drafter && drop_kv) {
                try { ink_drafter->set_slot_allocated(s, false); } catch (...) {}
            }
            if (ink_taps_owner == int(s)) ink_taps_owner = -1;
        }
        if (!job) return;
        st.r.decode_ms = st.t1.time_since_epoch().count()
                             ? std::chrono::duration<double, std::milli>(clk::now() - st.t1).count()
                             : 0.0;
        st.r.drafts_accepted = uint32_t(st.r.tokens.size()) > st.r.rounds
                                   ? uint32_t(st.r.tokens.size()) - st.r.rounds
                                   : 0u;
        const bool want_snap = error.empty() && st.r.finish != "abort" && job->images.empty() &&
                               !st.history.empty() && ink->slot_position(s) == st.history.size();
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(st.r);
            job->error = error;
            job->done = true;
            job->cv.notify_one();
        }
        if (want_snap) {
            const bool cap_draft = st.spec && st.history_draft && ink_drafter != nullptr &&
                                   ink_drafter->slot_allocated(s) && st.history.size() <= ink_drafter->max_context();
            ink_snapshot(s, st.history, st.history.size(), st.salt, cap_draft, st.last_rows, nullptr);
        }
    }

    void ink_begin_slot(uint32_t s, std::shared_ptr<Job> job) {
        using clk = std::chrono::steady_clock;
        auto& st = ink_slots[s];
        st.job = std::move(job);
        st.r = GenerationResult{};
        st.r.prompt_tokens = uint32_t(st.job->prompt.size());
        st.r.finish = "length";
        st.t0 = clk::now();
        st.t1 = {};
        st.at = 0;
        st.pi = 0;
        st.points.clear();
        st.pending_imgs.clear();
        st.last_rows = 0;
        st.tap_row_off = 0;
        st.plain_left = 0;
        st.probe = false;
        st.rng.seed(st.job->sp.seed >= 0 ? uint64_t(st.job->sp.seed) : std::random_device{}());
        st.used = ++sched_tick;
        st.phase = InkSlot::Prefill;

        const auto& prompt = st.job->prompt;
        const auto& sp = st.job->sp;
        const uint64_t salt = ink_job_salt(*st.job);
        const bool spec = ink_job_spec(*st.job);
        st.spec = spec;

        if (!reserve_ink_kv(s, uint32_t(prompt.size() + 16))) {
            ink_finish_slot(s, "not enough device memory for the KV cache of this request", true);
            return;
        }
        ink->select_slot(s);
        ink->set_aux_capture(false);
        const bool live = st.salt == salt && !st.history.empty() && (!spec || st.history_draft) &&
                          st.history.size() < prompt.size() &&
                          std::equal(st.history.begin(), st.history.end(), prompt.begin()) &&
                          ink->position() == st.history.size();
        int best = -1;
        for (size_t i = 0; i < ink_snaps.size(); ++i) {
            const auto& sn = ink_snaps[i];
            if (sn.salt != salt || sn.tokens.size() > prompt.size()) continue;
            if (spec && !sn.has_draft) continue;
            if (sn.tokens.size() == prompt.size()) {
                const bool can_exact = !sn.last_logits.empty() && (!spec || !sn.last_taps.empty());
                if (!can_exact) continue;
            }
            if ((live && sn.tokens.size() <= st.history.size()) ||
                (best >= 0 && sn.tokens.size() <= ink_snaps[size_t(best)].tokens.size()))
                continue;
            if (std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) best = int(i);
        }
        std::vector<float> exact_logits;
        if (best >= 0) {
            auto& sn = ink_snaps[size_t(best)];
            ink->load_state(*sn.buf, 0, uint32_t(sn.tokens.size()));
            if (spec && ink_drafter && sn.has_draft) {
                ink_drafter->select_slot(s);
                ink_drafter->set_slot_allocated(s, true);
                ink_drafter->load_rows(*sn.buf, sn.draft_off, uint32_t(sn.tokens.size()));
            }
            if (sn.tokens.size() == prompt.size()) {
                exact_logits = sn.last_logits;
                if (spec && !sn.last_taps.empty()) {
                    const uint64_t H = ink->config().hidden, rowb = H * 2;
                    HostBuffer th(*dev, 4 * rowb);
                    std::memcpy(th.data(), sn.last_taps.data(), 4 * rowb);
                    for (uint64_t k = 0; k < 4; ++k)
                        stream->upload(th, k * rowb, ink->taps(), k * ink->tap_stride(), rowb);
                    stream->synchronize();
                    st.last_rows = 1;
                    st.tap_row_off = 0;
                    ink_taps_owner = int(s);
                } else {
                    stream->synchronize();
                }
            } else {
                stream->synchronize();
            }
            st.history = sn.tokens;
            st.history_draft = spec && sn.has_draft;
            sn.used = ++ink_snap_tick;
            st.at = st.history.size();
        } else if (live) {
            st.at = st.history.size();
            if (!spec) st.history_draft = false;
        } else {
            // Reclaim stale giant KV buffers (>32K and >2x needed) when global KV exceeds 75% of budget
            const uint32_t need_cap = ink->round_capacity(std::min<uint32_t>(uint32_t(prompt.size() + 16), opt.max_model_len));
            const uint32_t shrink_to = std::max<uint32_t>(32768u, need_cap);
            if (ink->slot_capacity(s) > shrink_to * 2u && ink->kv_total() > (kv_budget * 3u) / 4u) {
                ink->set_capacity(shrink_to);
                kv_used = ink->kv_total();
            }
            ink->reset();
            st.history.clear();
            st.history_draft = spec;
            if (spec && ink_drafter) {
                ink_drafter->select_slot(s);
                ink_drafter->set_slot_allocated(s, true);
                ink_drafter->reset();
            }
        }
        st.salt = salt;
        st.r.reused_tokens = uint32_t(st.at);

        // Encode any images not yet in the reused prefix into this slot's private buffer
        if (!st.job->images.empty()) {
            const uint64_t rowb = uint64_t(ink_vision->out_hidden()) * 2;
            uint64_t rows = 0;
            for (const auto& im : st.job->images) rows += im.tokens();
            if (!st.image_feats || st.image_feats->size() < rows * rowb)
                st.image_feats = std::make_unique<DeviceBuffer>(*dev, rows * rowb);
            size_t k = 0;
            uint64_t off = 0;
            for (size_t i = 0; i < prompt.size() && k < st.job->images.size();) {
                if (prompt[i] != ink_vision->image_token()) { ++i; continue; }
                const auto& im = st.job->images[k++];
                const uint32_t n = im.tokens();
                if (i + n > st.at) {
                    ink_vision->encode(im, *st.image_feats, off);
                    ink->invalidate_sram();
                    st.pending_imgs.push_back({uint32_t(i), n, off});
                }
                off += n * rowb;
                i += n;
            }
        }

        if (prompt.size() > st.at + 2048) {
            for (size_t i = prompt.size() - 32; i-- > st.at + 1024;)
                if (prompt[i] >= 200000 && prompt[i] <= 200003) {
                    const size_t pt = (i / 1024u) * 1024u;
                    if (pt >= st.at + 1024u && pt + 1024u <= prompt.size()) st.points.push_back(pt);
                    break;
                }
        }
        if (st.at < prompt.size()) st.points.push_back(prompt.size());

        // 100% exact prefix cache hit: emit first token immediately and enter Decode!
        if (st.at == prompt.size()) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            const int32_t first = sample_logits(exact_logits, sp, st.rng);
            st.pending_tok = first;
            st.phase = InkSlot::Decode;
            if (!ink_emit(s, first) || ink->slot_position(s) + 1 >= opt.max_model_len)
                ink_finish_slot(s);
        }
    }

    void ink_step_prefill(uint32_t s, bool solo) {
        using clk = std::chrono::steady_clock;
        auto& st = ink_slots[s];
        auto& job = *st.job;
        const auto& prompt = job.prompt;
        const auto& sp = job.sp;

        ink->select_slot(s);
        const bool capture = st.spec && st.history_draft && ink_drafter != nullptr &&
                             ink_drafter->slot_allocated(s) && prompt.size() <= ink_drafter->max_context();
        if (capture) {
            ink_drafter->select_slot(s);
            ink->set_aux_capture(true);
            ink->set_tap_hook([&](uint32_t p0, uint32_t n) {
                ink_drafter->append(ink->taps(), 0, ink->tap_stride(), n, p0);
                ink->invalidate_sram();
                st.last_rows = n;
                ink_taps_owner = int(s);
            });
        } else {
            ink->set_aux_capture(false);
            ink->set_tap_hook({});
        }
        ink->clear_injections();
        for (const auto& im : st.pending_imgs)
            if (im.pos + im.rows > st.at)
                ink->inject_rows(st.image_feats.get(), im.off, im.pos, im.rows);

        constexpr size_t kSeg = 2048;
        std::vector<float> logits;
        bool aborted = false;
        while (st.at < prompt.size()) {
            while (st.pi < st.points.size() && st.points[st.pi] <= st.at) ++st.pi;
            size_t n = std::min(kSeg, prompt.size() - st.at);
            if (st.pi < st.points.size()) n = std::min(n, st.points[st.pi] - st.at);
            const bool last = st.at + n == prompt.size();
            logits = ink->forward(std::span<const int32_t>(prompt.data() + st.at, n), last);
            st.history.insert(st.history.end(), prompt.begin() + long(st.at), prompt.begin() + long(st.at + n));
            st.at += n;
            live_prefill_tokens.fetch_add(n, std::memory_order_relaxed);
            if (!last && st.pi < st.points.size() && st.points[st.pi] == st.at)
                ink_snapshot(s, prompt, st.at, st.salt, capture, st.last_rows, nullptr);
            bool cancel = false;
            {
                std::lock_guard lk(job.mu);
                cancel = job.cancel;
            }
            if (cancel) { st.r.finish = "abort"; aborted = true; break; }
            if (!solo) break;  // yield back to decoding requests after 1 segment!
            // If solo, yield immediately if a new request just arrived in queue so it can be admitted
            if (queued() > 0) break;
        }
        ink->clear_injections();
        ink->set_tap_hook({});
        ink->set_aux_capture(false);

        if (aborted) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            ink_finish_slot(s);
            return;
        }
        if (st.at == prompt.size()) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            st.pending_imgs.clear();
            st.tap_row_off = st.last_rows > 0 ? uint64_t(st.last_rows - 1) * ink->config().hidden * 2 : 0;
            const int32_t first = sample_logits(logits, sp, st.rng);
            st.pending_tok = first;
            st.phase = InkSlot::Decode;
            const bool keep = ink_emit(s, first) && ink->slot_position(s) + 1 < opt.max_model_len;
            if (!keep) ink_finish_slot(s);
        }
    }

    void ink_step_decode_solo(uint32_t s) {
        using clk = std::chrono::steady_clock;
        auto& st = ink_slots[s];
        auto& job = *st.job;
        const auto& sp = job.sp;
        const uint32_t apos = ink->slot_position(s);
        if (apos + 1 >= opt.max_model_len) { ink_finish_slot(s); return; }

        const bool can_spec = st.spec && st.history_draft && ink_drafter != nullptr &&
                              ink_drafter->slot_allocated(s) && apos + 9 < ink_drafter->max_context();
        if (!reserve_ink_kv(s, apos + (can_spec ? 10u : 1u))) {
            ink_finish_slot(s, "KV cache budget exceeded during decode", true);
            return;
        }
        ink->select_slot(s);
        if (can_spec) {
            ink_drafter->select_slot(s);
            ink->set_aux_capture(true);
            const auto c0 = clk::now();
            const bool greedy = sp.greedy();
            double& spec_succ = greedy ? spec_succ_g : spec_succ_s;
            double& spec_tri = greedy ? spec_tri_g : spec_tri_s;
            double* spec_cost = greedy ? spec_cost_g : spec_cost_s;
            const double q = std::clamp(spec_succ / std::max(spec_tri, 1e-9), 0.01, 0.99);
            uint32_t T = 1, Ts = 0;
            double best_s = 1e30;
            if (ink_taps_owner == int(s) && st.plain_left == 0 && apos + 9 < opt.max_model_len) {
                for (uint32_t t = 2; t <= 4; ++t) {
                    if (!ink->can_verify(t)) continue;
                    const double e = (1.0 - std::pow(q, double(t))) / (1.0 - q);
                    if (spec_cost[t] / e < best_s) { best_s = spec_cost[t] / e; Ts = t; }
                }
            }
            if (Ts && (best_s < spec_cost[1] || st.probe)) T = Ts;
            st.probe = false;
            if (T == 1 && st.plain_left == 0 && ink_taps_owner == int(s)) st.plain_left = 8;
            if (T == 1) {
                int32_t nt = 0;
                if (greedy) {
                    nt = ink->forward_argmax(std::span<const int32_t>(&st.pending_tok, 1));
                } else {
                    const auto lg = ink->forward(std::span<const int32_t>(&st.pending_tok, 1), true);
                    nt = sample_logits(lg, sp, st.rng);
                }
                ink_drafter->append(ink->taps(), 0, ink->tap_stride(), 1, apos);
                ink->invalidate_sram();
                ink_taps_owner = int(s);
                st.history.push_back(st.pending_tok);
                st.tap_row_off = 0;
                st.pending_tok = nt;
                spec_cost[1] = 0.9 * spec_cost[1] + 0.1 * std::chrono::duration<double, std::milli>(clk::now() - c0).count();
                if (st.plain_left > 0 && --st.plain_left == 0) st.probe = true;
                st.r.rounds++;
                ink->set_aux_capture(false);
                if (!ink_emit(s, nt) || ink->position() + 1 >= opt.max_model_len) ink_finish_slot(s);
                return;
            }
            const uint64_t V = ink->config().vocab;
            std::vector<int32_t> d;
            uint32_t j = 0;
            int32_t bonus = 0;
            if (greedy) {
                d = ink_drafter->draft(st.pending_tok, apos, ink->taps(), st.tap_row_off, ink->tap_stride(), T - 1);
                ink->invalidate_sram();
                std::vector<int32_t> blk = {st.pending_tok};
                blk.insert(blk.end(), d.begin(), d.end());
                const auto vl = ink->verify(blk);
                auto tgt = [&](uint32_t row) {
                    return int32_t(std::max_element(vl.begin() + long(row * V), vl.begin() + long((row + 1) * V)) -
                                   (vl.begin() + long(row * V)));
                };
                while (j + 1 < T && d[j] == tgt(j)) ++j;
                bonus = tgt(j);
            } else {
                const auto sd = ink_drafter->draft_sampled(st.pending_tok, apos, ink->taps(), st.tap_row_off, ink->tap_stride(),
                                                           sp.temperature, sp.top_k, sp.top_p, sp.min_p, st.rng, T - 1);
                ink->invalidate_sram();
                d = sd.drafts;
                std::vector<int32_t> blk = {st.pending_tok};
                blk.insert(blk.end(), d.begin(), d.end());
                const auto vl = ink->verify(blk);
                const uint32_t K = sd.k;
                auto q_of = [&](uint32_t step, int32_t id) {
                    double qp = 0.0;
                    const size_t base = size_t(step) * K;
                    for (uint32_t k = 0; k < K; ++k)
                        if (sd.cand_ids[base + k] == id) qp += double(sd.cand_q[base + k]);
                    return qp;
                };
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                std::vector<std::pair<int32_t, double>> rej_p;
                while (j + 1 < T) {
                    auto pa = build_target_dist(vl.data() + uint64_t(j) * V, V, sp);
                    double pd = 0.0;
                    for (const auto& [id, pr] : pa)
                        if (id == d[j]) { pd = pr; break; }
                    const double qd = q_of(j, d[j]);
                    if (u01(st.rng) < std::min(1.0, pd / std::max(qd, 1e-30))) {
                        ++j;
                    } else {
                        rej_p = std::move(pa);
                        break;
                    }
                }
                if (j + 1 == T) {
                    bonus = draw_dist(build_target_dist(vl.data() + uint64_t(j) * V, V, sp), st.rng);
                } else {
                    std::vector<double> w;
                    w.reserve(rej_p.size());
                    double total = 0.0;
                    for (const auto& [id, pr] : rej_p) {
                        const double rw = std::max(0.0, pr - q_of(j, id));
                        w.push_back(rw);
                        total += rw;
                    }
                    if (total <= 0.0) {
                        bonus = draw_dist(rej_p, st.rng);
                    } else {
                        double u = std::uniform_real_distribution<double>(0.0, total)(st.rng);
                        bonus = rej_p.back().first;
                        for (size_t idx = 0; idx < rej_p.size(); ++idx) {
                            u -= w[idx];
                            if (u <= 0.0) { bonus = rej_p[idx].first; break; }
                        }
                    }
                }
            }
            uint32_t m = 0;
            int32_t last = st.pending_tok;
            bool stop = false;
            for (uint32_t i = 0; i <= j; ++i) {
                last = i < j ? d[i] : bonus;
                ++m;
                if (!ink_emit(s, last)) { stop = true; break; }
            }
            ink->accept(m);
            ink_drafter->append(ink->taps(), 0, ink->tap_stride(), m, apos);
            ink->invalidate_sram();
            ink_taps_owner = int(s);
            st.history.push_back(st.pending_tok);
            for (uint32_t i = 0; i + 1 < m; ++i) st.history.push_back(d[i]);
            st.pending_tok = last;
            st.tap_row_off = uint64_t(m - 1) * ink->config().hidden * 2;
            spec_succ = 0.95 * spec_succ + j;
            spec_tri = 0.95 * spec_tri + (j + 1 < T ? j + 1 : T - 1);
            spec_cost[T] = 0.9 * spec_cost[T] + 0.1 * std::chrono::duration<double, std::milli>(clk::now() - c0).count();
            st.r.rounds++;
            ink->set_aux_capture(false);
            if (stop || ink->position() + 1 >= opt.max_model_len) ink_finish_slot(s);
            return;
        }
        // Plain Zero-Synapse Direct decode (greedy argmax or sampled logits)
        ink->set_aux_capture(false);
        int32_t nt = 0;
        if (sp.greedy()) {
            nt = ink->forward_argmax(std::span<const int32_t>(&st.pending_tok, 1));
        } else {
            const auto lg = ink->forward(std::span<const int32_t>(&st.pending_tok, 1), true);
            nt = sample_logits(lg, sp, st.rng);
        }
        st.history.push_back(st.pending_tok);
        st.history_draft = false;
        st.pending_tok = nt;
        st.r.rounds++;
        if (!ink_emit(s, nt) || ink->position() + 1 >= opt.max_model_len) ink_finish_slot(s);
    }

    void ink_step_decode_batch(const std::vector<uint32_t>& grp) {
        ink->set_aux_capture(false);
        std::vector<uint32_t> active;
        active.reserve(grp.size());
        for (uint32_t s : grp) {
            const uint32_t pos = ink->slot_position(s);
            if (pos + 1 >= opt.max_model_len) { ink_finish_slot(s); continue; }
            if (!reserve_ink_kv(s, pos + 1)) {
                ink_finish_slot(s, "KV cache budget exceeded during batched decode", true);
                continue;
            }
            active.push_back(s);
        }
        if (active.empty()) return;
        if (active.size() == 1) { ink_step_decode_solo(active[0]); return; }
        std::vector<int32_t> toks(active.size());
        std::vector<uint8_t> want_lg(active.size());
        for (size_t i = 0; i < active.size(); ++i) {
            auto& st = ink_slots[active[i]];
            toks[i] = st.pending_tok;
            want_lg[i] = st.job->sp.greedy() ? 0u : 1u;
            st.history_draft = false;
        }
        ink_taps_owner = -1;
        auto out = ink->decode_batch(active, toks, want_lg);
        for (size_t i = 0; i < active.size(); ++i) {
            const uint32_t s = active[i];
            auto& st = ink_slots[s];
            st.history.push_back(st.pending_tok);
            st.r.rounds++;
            const int32_t nt = want_lg[i] ? sample_logits(out.logits[i], st.job->sp, st.rng) : out.argmax[i];
            st.pending_tok = nt;
            if (!ink_emit(s, nt) || ink->slot_position(s) + 1 >= opt.max_model_len) ink_finish_slot(s);
        }
    }

    void ink_scheduler() {
        static const bool no_batch = std::getenv("G2E_NO_BATCH") != nullptr;
        while (true) {
            std::vector<std::pair<uint32_t, std::shared_ptr<Job>>> starting;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&] {
                    if (has_pending_prefix_budget()) return true;
                    if (!queue.empty()) return true;
                    for (const auto& st : ink_slots) if (st.phase != InkSlot::Idle) return true;
                    return false;
                });
                uint64_t held = 0;
                for (uint32_t s = 0; s < ink_slots.size(); ++s)
                    if (ink_slots[s].phase != InkSlot::Idle) held += ink->slot_kv(s);
                while (!queue.empty()) {
                    auto& job = queue.front();
                    const uint64_t need = ink_kv_estimate(*job);
                    if (need > kv_budget) {
                        std::lock_guard jl(job->mu);
                        job->error = "not enough device memory for the KV cache of this request";
                        job->done = true;
                        job->cv.notify_one();
                        queue.pop_front();
                        continue;
                    }
                    if (held + need > kv_budget) break;
                    const uint64_t salt = ink_job_salt(*job);
                    const bool spec = ink_job_spec(*job);
                    const int s = pick_ink_slot(*job, salt, spec);
                    if (s < 0) break;
                    held += need;
                    ink_slots[size_t(s)].phase = InkSlot::Prefill;  // reserve before unlocking
                    starting.push_back({uint32_t(s), job});
                    queue.pop_front();
                }
            }
            apply_pending_prefix_budget();
            for (auto& [s, job] : starting) {
                try {
                    ink_begin_slot(s, std::move(job));
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] inkling2 slot %u begin: %s\n", s, e.what());
                    ink_finish_slot(s, e.what(), true);
                }
            }
            // 1: collect active decoding slots & oldest prefilling slot
            std::vector<uint32_t> decoding;
            int oldest_pf = -1;
            for (uint32_t s = 0; s < ink_slots.size(); ++s) {
                if (ink_slots[s].phase == InkSlot::Decode) {
                    decoding.push_back(s);
                } else if (ink_slots[s].phase == InkSlot::Prefill) {
                    if (oldest_pf < 0 || ink_slots[s].used < ink_slots[size_t(oldest_pf)].used) oldest_pf = int(s);
                }
            }
            // 2: run decode step (batched Bp in {2,4,8} when >= 2 decoding, else solo Direct / DSpark)
            if (decoding.size() >= 2 && !no_batch && ink->can_decode_batch()) {
                try {
                    live_decode_rounds.fetch_add(decoding.size(), std::memory_order_relaxed);
                    ink_step_decode_batch(decoding);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] inkling2 batched decode: %s\n", e.what());
                    for (uint32_t s : decoding) ink_finish_slot(s, e.what(), true);
                }
            } else {
                for (uint32_t s : decoding) {
                    try {
                        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                        ink_step_decode_solo(s);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] inkling2 slot %u decode: %s\n", s, e.what());
                        ink_finish_slot(s, e.what(), true);
                    }
                }
            }
            // 3: advance oldest prefill slot (1 segment of 2048 if decoding is active, else continuous)
            if (oldest_pf >= 0) {
                const uint32_t s = uint32_t(oldest_pf);
                try {
                    ink_step_prefill(s, decoding.empty());
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] inkling2 slot %u prefill: %s\n", s, e.what());
                    ink_finish_slot(s, e.what(), true);
                }
            }
            uint32_t active = 0, ndec = 0, npf = 0;
            for (const auto& st : ink_slots) {
                active += (st.phase != InkSlot::Idle);
                ndec += (st.phase == InkSlot::Decode);
                npf += (st.phase == InkSlot::Prefill);
            }
            slots_active = active;
            slots_decoding = ndec;
            slots_prefilling = npf;
            const uint64_t kvu = ink->kv_total();
            if (kvu != kv_used.load(std::memory_order_relaxed) || !starting.empty() || active == 0) {
                kv_used = kvu;
                device_free_bytes = dev->info().free_bytes;
            }
        }
    }

    // ---- Qwen3.8-Flash-Next (Qwen4Exp) engine -------------------------------------------------------------------
    void load_q4e() {
        opt.max_model_len = (opt.max_model_len + 1023u) / 1024u * 1024u;
        opt.slots = std::clamp(opt.slots, 1u, 8u);
        tok = std::make_unique<Tokenizer>(opt.model_dir + "/tokenizer.json");
        tpl = std::make_unique<ChatTemplate>(read_file(opt.model_dir + "/chat_template.jinja"));
        const auto gc = ojson::parse(read_file(opt.model_dir + "/generation_config.json"));
        for (const char* k : {"temperature", "top_p", "top_k", "min_p"})
            if (gc.contains(k)) gen_defaults[k] = gc[k];
        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const bool compact_fp8 = !(std::getenv("G2E_Q4E_DIRECT") && std::string(std::getenv("G2E_Q4E_DIRECT")) == "0") &&
                                 !(std::getenv("G2E_Q4E_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DENSE_FP8")) == "0") &&
                                 !(std::getenv("G2E_Q4E_COMPACT_FP8") && std::string(std::getenv("G2E_Q4E_COMPACT_FP8")) == "0");
        const auto up = compact_fp8
            ? target->upload_compact(*dev, *stream, [](const WeightEntry& e) {
                  return !Qwen4Exp::is_fp8_only_dense_weight(e.name);
              })
            : target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] qwen4_exp weights %.2f GiB%s in %.1f s\n", up.gib,
                     compact_fp8 ? " (compact FP8-only dense)" : "", up.seconds);
        const uint32_t init_cap = std::min<uint32_t>(opt.max_model_len, 4096u);
        q4e = std::make_unique<Qwen4Exp>(*dev, *stream, *target, opt.model_dir, opt.max_model_len, opt.slots, init_cap);
        if (!opt.draft_pack.empty() && !std::getenv("G2E_Q4E_NO_SPEC")) {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto du = draft->upload(*dev, *stream);
            if (q4e->attach_dflash2(*draft)) {
                std::fprintf(stderr, "[g2e] qwen4_exp DFlash2 drafter %.2f GiB in %.1f s\n", du.gib, du.seconds);
            } else {
                std::fprintf(stderr, "[g2e] qwen4_exp: DFlash2 attach failed; running without speculation\n");
                draft.reset();
            }
        }
        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            vision = std::make_unique<Vision>(*dev, *stream, *vpack);
            if (!opt.max_image_pixels) opt.max_image_pixels = std::min<uint64_t>(vision->max_pixels(), 4194304ull);
            std::fprintf(stderr, "[g2e] qwen4_exp vision weights %.2f GiB in %.1f s (images up to %llu pixels)\n",
                         vu.gib, vu.seconds, (unsigned long long)opt.max_image_pixels);
        }
        eos = {q4e->config().eos_token_id};
        if (gc.contains("eos_token_id")) {
            eos.clear();
            if (gc["eos_token_id"].is_array()) for (auto& e : gc["eos_token_id"]) eos.push_back(e.get<int32_t>());
            else eos.push_back(gc["eos_token_id"].get<int32_t>());
        }
        const auto ims = tok->encode("<|im_start|>");
        if (ims.size() == 1) im_start = ims[0];
        std::fprintf(stderr, "[g2e] qwen4_exp engine: %s\n", q4e->engine_summary().c_str());

        // Warm-up: compile/load core recipes (short prefill + T=1 decode + DFlash2 B=8 verify + T=128/64 prefill)
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> ids = tok->encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
        q4e->forward(ids, true);
        for (int i = 0; i < 2; ++i) q4e->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
        if (q4e->dflash2_ready() && q4e->direct() && q4e->direct()->verify_ready()) {
            Qwen4ExpDFlash2::DraftOutput dout;
            q4e->dflash2()->draft(ids.back(), q4e->position(), dout);
            std::array<int32_t, 8> blk{};
            blk[0] = ids.back();
            for (int k = 0; k < 7; ++k) blk[size_t(k + 1)] = dout.draft_tokens[size_t(k)];
            std::array<std::array<int32_t, 3>, 8> pos3d{};
            const uint32_t p0 = q4e->position();
            for (int k = 0; k < 8; ++k) { const int32_t p = int32_t(p0 + uint32_t(k)); pos3d[size_t(k)] = {p, p, p}; }
            std::array<int32_t, 8> am{};
            q4e->direct()->verify_block(blk, pos3d, false, nullptr, &am);
            q4e->direct()->commit_verify(1, std::span<const int32_t>(blk.data(), 1));
            std::vector<float> vl;
            const uint32_t p1 = q4e->position();
            for (int k = 0; k < 8; ++k) { const int32_t p = int32_t(p1 + uint32_t(k)); pos3d[size_t(k)] = {p, p, p}; }
            q4e->direct()->verify_block(blk, pos3d, true, &vl, nullptr);
            q4e->direct()->commit_verify(1, std::span<const int32_t>(blk.data(), 1));
        }
        if (q4e->dflash2_ready() && q4e->dflash2()->draft16_ready() && q4e->direct() && q4e->direct()->verify16_ready()) {
            Qwen4ExpDFlash2::Draft16Output d16;
            q4e->dflash2()->draft16(ids.back(), q4e->position(), true, d16);
            // Warm up Verify16 regardless of whether adaptive draft16 returned 8 or 16 nodes
            if (d16.count != 16) {
                for (int k = 8; k < 16; ++k) {
                    d16.tokens[size_t(k)] = d16.tokens[size_t(k - 8)];
                    d16.par[size_t(k)]    = k - 1;
                    d16.depth[size_t(k)]  = d16.depth[size_t(k - 1)] + 1u;
                }
            }
            {
                std::array<std::array<int32_t, 3>, 16> pos3d{};
                const uint32_t p0 = q4e->position();
                for (int k = 0; k < 16; ++k) {
                    const int32_t p = int32_t(p0 + d16.depth[size_t(k)]);
                    pos3d[size_t(k)] = {p, p, p};
                }
                std::array<int32_t, 16> am16{};
                q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, false, nullptr, &am16);
                const int32_t pth[1] = {0};
                q4e->direct()->commit_verify16(1, pth, std::span<const int32_t>(d16.tokens.data(), 1));
                std::vector<float> vl16;
                const uint32_t p1 = q4e->position();
                for (int k = 0; k < 16; ++k) {
                    const int32_t p = int32_t(p1 + d16.depth[size_t(k)]);
                    pos3d[size_t(k)] = {p, p, p};
                }
                q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, true, &vl16, nullptr);
                q4e->direct()->commit_verify16(1, pth, std::span<const int32_t>(d16.tokens.data(), 1));
            }
        }
        {
            const size_t pf_w = (q4e->direct() && q4e->direct()->prefill_ready()) ? 128u : 64u;
            std::vector<int32_t> blk = ids;
            while (blk.size() < pf_w) blk.push_back(ids.back());
            q4e->reset();
            q4e->forward(std::span<const int32_t>(blk.data(), pf_w), true);
        }
        q4e->reset();
        q4e->set_capacity(0);
        for (uint32_t k = 1; k < opt.slots; ++k) q4e->add_slot(0);
        q4e->select_slot(0);

        const auto dinfo = dev->info();
        const uint64_t free_now = dinfo.free_bytes;
        device_free_bytes = free_now;
        device_total_bytes = dinfo.total_bytes;
        const double margin_gb = [&]() {
            if (const char* e = std::getenv("G2E_Q4E_HBM_MARGIN_GB"); e && *e)
                return std::clamp(std::atof(e), 0.5, 16.0);
            return (opt.slots <= 1) ? 1.0 : 1.5;
        }();
        const uint64_t kQ4eMargin = uint64_t(margin_gb * double(1ull << 30));
        const uint64_t max_kv = free_now > kQ4eMargin ? free_now - kQ4eMargin : 0;
        if (opt.kv_gib > 0) {
            const uint64_t req_kv = uint64_t(opt.kv_gib * double(1ull << 30));
            kv_budget = std::min(req_kv, max_kv);
        } else {
            kv_budget = max_kv;
        }
        q4e_slots.resize(opt.slots);
        kv_used = q4e->kv_total();
        q4e_kv_budget_tokens = kv_budget / std::max<uint64_t>(1, q4e->kv_bytes_for(1));
        std::fprintf(stderr, "[g2e] qwen4_exp warm-up %.1f s | %u slots, KV budget %.2f GiB (%.0fK tokens, device free %.2f GiB)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                     opt.slots, double(kv_budget) / double(1ull << 30),
                     double(q4e_kv_budget_tokens) / 1024.0, double(free_now) / double(1ull << 30));
        {
            const char* e = std::getenv("G2E_PREFIX_CACHE_GB");
            q4e_snap_budget = uint64_t(std::max(0.0, e ? std::atof(e) : 64.0) * double(1ull << 30));
            ink_snap_budget_live.store(q4e_snap_budget, std::memory_order_relaxed);
            std::fprintf(stderr, "[g2e] qwen4_exp host-RAM prefix cache budget %.1f GiB\n",
                         double(q4e_snap_budget) / double(1ull << 30));
        }
        sched_thread = std::thread([this] { q4e_scheduler(); });
        sched_thread.detach();
    }

    uint64_t q4e_kv_estimate(const Job& job) const {
        const uint32_t P = uint32_t(job.prompt.size());
        const uint32_t want = std::min<uint32_t>(opt.max_model_len, P + std::min<uint32_t>(job.sp.max_tokens, 2048u) + 17u);
        return q4e->kv_bytes_for(q4e->round_capacity(want));
    }

    int pick_q4e_slot(const Job& job, uint64_t salt) const {
        int best = -1;
        size_t best_match = 0;
        int best_fit = -1;
        const uint32_t need_rows = uint32_t(job.prompt.size() + 16);
        for (uint32_t s = 0; s < q4e_slots.size(); ++s) {
            const auto& st = q4e_slots[s];
            if (st.phase != Q4eSlot::Idle) continue;
            const size_t match = job.images.empty() && st.salt == salt && !st.history.empty() &&
                                 st.history.size() < job.prompt.size() &&
                                 q4e->slot_position(s) == st.history.size() &&
                                 std::equal(st.history.begin(), st.history.end(), job.prompt.begin())
                                     ? st.history.size() : 0;
            const uint32_t cap = q4e->slot_capacity(s);
            const int fit = cap >= need_rows ? 2 : (cap > 0 ? 1 : 0);
            const bool clean = !st.snap_pending;
            const bool best_clean = (best >= 0) ? !q4e_slots[size_t(best)].snap_pending : false;
            const bool better = best < 0 || match > best_match ||
                                (match == best_match &&
                                 ((clean && !best_clean) ||
                                  (clean == best_clean &&
                                   (fit > best_fit ||
                                    (fit == best_fit && st.used < q4e_slots[size_t(best)].used)))));
            if (better) { best = int(s); best_match = match; best_fit = fit; }
        }
        return best;
    }

    bool reserve_q4e_kv(uint32_t slot, uint32_t need_rows) {
        const uint32_t min_cap = q4e->round_capacity(std::min<uint32_t>(need_rows, opt.max_model_len));
        const uint32_t cur_cap = q4e->slot_capacity(slot);
        if (min_cap <= cur_cap) return true;
        const uint32_t grow_rows = std::max<uint32_t>(need_rows, cur_cap ? std::min<uint32_t>(cur_cap * 2u, opt.max_model_len) : 4096u);
        uint32_t want_cap = q4e->round_capacity(std::min<uint32_t>(grow_rows, opt.max_model_len));
        if (want_cap > min_cap && q4e->kv_total() + (q4e->kv_bytes_for(want_cap) - q4e->kv_bytes_for(cur_cap)) > kv_budget)
            want_cap = min_cap;
        const uint64_t delta = q4e->kv_bytes_for(want_cap) - q4e->kv_bytes_for(cur_cap);
        while (q4e->kv_total() + delta > kv_budget) {
            int v = -1;
            for (uint32_t s = 0; s < q4e_slots.size(); ++s) {
                if (s != slot && q4e_slots[s].phase == Q4eSlot::Idle && q4e->slot_capacity(s) > 0 &&
                    (v < 0 || q4e_slots[s].used < q4e_slots[size_t(v)].used))
                    v = int(s);
            }
            if (v < 0) return false;
            q4e_flush_slot_snapshot(uint32_t(v));
            q4e->select_slot(uint32_t(v));
            q4e->set_capacity(0);
            q4e_slots[size_t(v)].history.clear();
            q4e_slots[size_t(v)].snap_pending = false;
            q4e_slots[size_t(v)].snap_end_logits.clear();
            ++kv_evictions;
        }
        q4e->select_slot(slot);
        q4e->set_capacity(want_cap);
        kv_used = q4e->kv_total();
        return true;
    }

    bool q4e_snapshot(uint32_t s, const std::vector<int32_t>& prompt, size_t n, uint64_t salt,
                      const std::vector<float>* end_logits = nullptr,
                      const std::function<bool()>& should_abort = {}) {
        if (!q4e_snap_budget || n < 16) return true;
        int existing = -1;
        for (size_t i = 0; i < q4e_snaps.size(); ++i) {
            auto& sn = q4e_snaps[i];
            if (sn.salt == salt && sn.tokens.size() == n && std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) {
                sn.used = ++q4e_snap_tick;
                if (!(end_logits && !end_logits->empty() && sn.last_logits.empty())) return true;
                existing = int(i);
                break;
            }
        }
        q4e->select_slot(s);
        const uint64_t bytes = (q4e->state_bytes(uint32_t(n)) + 4095) / 4096 * 4096;
        if (bytes > q4e_snap_budget) return true;
        try {
            if (should_abort && should_abort()) return false;
            Q4eSnap sn;
            sn.buf = alloc_snap_host(bytes);
            if (!q4e->save_state_host(sn.buf.get(), sn.ple_ctx, sn.mrope_delta, should_abort)) return false;
            sn.tokens.assign(prompt.begin(), prompt.begin() + long(n));
            sn.salt = salt;
            sn.bytes = bytes;
            sn.used = ++q4e_snap_tick;
            if (end_logits && !end_logits->empty()) sn.last_logits = *end_logits;

            if (existing >= 0) q4e_snaps.erase(q4e_snaps.begin() + existing);
            uint64_t held = 0;
            for (const auto& x : q4e_snaps) held += x.bytes;
            while (held + bytes > q4e_snap_budget && !q4e_snaps.empty()) {
                size_t v = 0;
                for (size_t i = 1; i < q4e_snaps.size(); ++i)
                    if (q4e_snaps[i].used < q4e_snaps[v].used) v = i;
                held -= q4e_snaps[v].bytes;
                q4e_snaps.erase(q4e_snaps.begin() + long(v));
            }
            q4e_snaps.push_back(std::move(sn));
            uint64_t held_now = 0;
            for (const auto& x : q4e_snaps) held_now += x.bytes;
            ink_snap_used_bytes.store(held_now, std::memory_order_relaxed);
            ink_snap_count.store(q4e_snaps.size(), std::memory_order_relaxed);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] qwen4_exp: host snapshot skipped (%s)\n", e.what());
        }
        return true;
    }

    void q4e_flush_slot_snapshot(uint32_t s, bool allow_abort = false) {
        auto& st = q4e_slots[s];
        if (!st.snap_pending) return;
        if (!q4e_snap_budget || st.history.size() < 16 || q4e->slot_position(s) != st.history.size()) {
            st.snap_pending = false;
            st.snap_end_logits.clear();
            return;
        }
        std::function<bool()> abort_cb;
        if (allow_abort) {
            abort_cb = [this]() { return queued() > 0 || has_pending_prefix_budget(); };
        }
        const bool ok = q4e_snapshot(s, st.history, st.history.size(), st.salt,
                                     st.snap_end_logits.empty() ? nullptr : &st.snap_end_logits, abort_cb);
        if (ok) {
            st.snap_pending = false;
            st.snap_end_logits.clear();
        }
    }

    bool q4e_emit(uint32_t s, int32_t t) {
        auto& st = q4e_slots[s];
        auto& job = *st.job;
        const auto& sp = job.sp;
        st.r.tokens.push_back(t);
        live_decode_tokens.fetch_add(1, std::memory_order_relaxed);
        bool cancel = false;
        {
            std::lock_guard lk(job.mu);
            job.tokens.push_back(t);
            job.cv.notify_one();
            cancel = job.cancel;
        }
        if (!sp.ignore_eos && std::find(eos.begin(), eos.end(), t) != eos.end()) { st.r.finish = "stop"; return false; }
        if (std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), t) != sp.stop_token_ids.end()) {
            st.r.finish = "stop";
            st.r.stop_token = t;
            return false;
        }
        if (cancel) { st.r.finish = "abort"; return false; }
        if (st.r.tokens.size() >= sp.max_tokens) { st.r.finish = "length"; return false; }
        return true;
    }

    void q4e_finish_slot(uint32_t s, const std::string& error = "", bool drop_kv = false) {
        using clk = std::chrono::steady_clock;
        auto& st = q4e_slots[s];
        auto job = std::move(st.job);
        st.phase = Q4eSlot::Idle;
        st.img_spans.clear();
        st.has_next_d16 = false;
        st.used = ++sched_tick;
        if (!error.empty()) {
            try {
                q4e->select_slot(s);
                if (drop_kv) q4e->set_capacity(0);
                else q4e->reset();
            } catch (...) {}
            st.history.clear();
            st.snap_pending = false;
            st.snap_end_logits.clear();
        }
        if (!job) return;
        st.r.decode_ms = st.t1.time_since_epoch().count()
                             ? std::chrono::duration<double, std::milli>(clk::now() - st.t1).count()
                             : 0.0;
        const uint32_t dec_toks = st.r.tokens.size() > 1 ? uint32_t(st.r.tokens.size() - 1) : 0u;
        st.r.drafts_accepted = dec_toks > st.r.rounds ? dec_toks - st.r.rounds : 0u;
        const bool want_snap = error.empty() && st.r.finish != "abort" && job->images.empty() &&
                               !st.history.empty() && q4e->slot_position(s) == st.history.size();
        if (!want_snap || st.history.size() != job->prompt.size()) st.snap_end_logits.clear();
        st.snap_pending = want_snap && (q4e_snap_budget > 0);
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(st.r);
            job->error = error;
            job->done = true;
            job->cv.notify_one();
        }
    }

    void q4e_begin_slot(uint32_t s, std::shared_ptr<Job> job) {
        using clk = std::chrono::steady_clock;
        auto& st = q4e_slots[s];
        st.job = std::move(job);
        st.r = GenerationResult{};
        st.r.prompt_tokens = uint32_t(st.job->prompt.size());
        st.r.finish = "length";
        st.t0 = clk::now();
        st.t1 = {};
        st.at = 0;
        st.pi = 0;
        st.points.clear();
        st.img_spans.clear();
        st.has_next_d16 = false;
        st.rng.seed(st.job->sp.seed >= 0 ? uint64_t(st.job->sp.seed) : std::random_device{}());
        st.used = ++sched_tick;
        st.phase = Q4eSlot::Prefill;

        const auto& prompt = st.job->prompt;
        const auto& sp = st.job->sp;
        const uint64_t salt = ink_job_salt(*st.job);
        if (!reserve_q4e_kv(s, uint32_t(prompt.size() + 16))) {
            q4e_finish_slot(s, "not enough device memory for the KV cache of this request", true);
            return;
        }
        q4e->select_slot(s);

        const bool live = st.job->images.empty() && st.salt == salt && !st.history.empty() &&
                          st.history.size() < prompt.size() &&
                          std::equal(st.history.begin(), st.history.end(), prompt.begin()) &&
                          q4e->position() == st.history.size();
        if (live) {
            st.snap_pending = false;
            st.snap_end_logits.clear();
        } else if (st.snap_pending) {
            q4e_flush_slot_snapshot(s);
            q4e->select_slot(s);
        }
        int best = -1;
        if (st.job->images.empty()) {
            for (size_t i = 0; i < q4e_snaps.size(); ++i) {
                const auto& sn = q4e_snaps[i];
                if (sn.salt != salt || sn.tokens.size() > prompt.size()) continue;
                if (sn.tokens.size() == prompt.size() && sn.last_logits.empty()) continue;
                if ((live && sn.tokens.size() <= st.history.size()) ||
                    (best >= 0 && sn.tokens.size() <= q4e_snaps[size_t(best)].tokens.size()))
                    continue;
                if (std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) best = int(i);
            }
        }
        std::vector<float> exact_logits;
        if (best >= 0) {
            auto& sn = q4e_snaps[size_t(best)];
            q4e->load_state_host(sn.buf.get(), uint32_t(sn.tokens.size()), sn.ple_ctx, sn.mrope_delta);
            if (sn.tokens.size() == prompt.size()) exact_logits = sn.last_logits;
            st.history = sn.tokens;
            sn.used = ++q4e_snap_tick;
            st.at = st.history.size();
            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
            ink_snap_restored_tokens.fetch_add(st.at, std::memory_order_relaxed);
        } else if (live) {
            st.at = st.history.size();
            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
            ink_snap_restored_tokens.fetch_add(st.at, std::memory_order_relaxed);
        } else {
            q4e->reset();
            st.history.clear();
            if (q4e_snap_budget && st.job->images.empty()) ink_snap_misses.fetch_add(1, std::memory_order_relaxed);
        }
        st.salt = salt;
        st.r.reused_tokens = uint32_t(st.at);

        if (!st.job->images.empty() && vision) {
            const uint64_t rowb = uint64_t(vision->out_hidden()) * 2;
            uint64_t rows = 0;
            for (const auto& im : st.job->images) rows += im.tokens();
            if (!st.image_feats || st.image_feats->size() < rows * rowb)
                st.image_feats = std::make_unique<DeviceBuffer>(*dev, rows * rowb);
            uint64_t at_row = 0;
            size_t k = 0;
            for (size_t i = 0; i < prompt.size() && k < st.job->images.size();) {
                if (prompt[i] != vision->image_token()) { ++i; continue; }
                const auto& im = st.job->images[k++];
                vision->encode(im, *st.image_feats, at_row * rowb);
                st.img_spans.push_back({uint32_t(i), im.grid_h / 2, im.grid_w / 2, st.image_feats.get(), at_row * rowb});
                at_row += im.tokens();
                i += im.tokens();
            }
        }
        if (q4e_snap_budget > 0 && st.job->images.empty() && im_start >= 0 && prompt.size() > st.at + 1024) {
            // Snapshot only at reusable long turn/system boundaries (>= 512 tokens apart, >= 512 before prompt end)
            // so short system prompts never fragment T=8192 Direct Prefill chunks.
            size_t last_pt = st.at;
            for (size_t i = st.at + 512; i + 512 <= prompt.size(); ++i) {
                if (prompt[i] == im_start && i >= last_pt + 512) {
                    st.points.push_back(i);
                    last_pt = i;
                }
            }
            if (st.points.size() > 4) {
                // Keep first boundary (system prompt) and last 3 turn boundaries
                std::vector<size_t> keep = {st.points.front()};
                keep.insert(keep.end(), st.points.end() - 3, st.points.end());
                st.points = std::move(keep);
            }
        }
        if (st.at < prompt.size()) st.points.push_back(prompt.size());

        if (st.at == prompt.size()) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            const int32_t first = sample_logits(exact_logits, sp, st.rng);
            st.pending_tok = first;
            st.phase = Q4eSlot::Decode;
            if (!q4e_emit(s, first) || q4e->slot_position(s) + 1 >= opt.max_model_len) q4e_finish_slot(s);
        }
    }

    void q4e_step_prefill(uint32_t s, bool solo) {
        using clk = std::chrono::steady_clock;
        auto& st = q4e_slots[s];
        auto& job = *st.job;
        const auto& prompt = job.prompt;
        const auto& sp = job.sp;
        q4e->select_slot(s);

        std::vector<float> logits;
        bool aborted = false;
        if (!st.img_spans.empty()) {
            logits = q4e->prefill_images(prompt, st.img_spans, true);
            st.history = prompt;
            st.at = prompt.size();
            live_prefill_tokens.fetch_add(prompt.size(), std::memory_order_relaxed);
        } else {
            const size_t kSeg = (q4e->direct() && q4e->direct()->prefill_ready())
                                    ? size_t(q4e->direct()->prefill_max_t())
                                    : 256u;
            while (st.at < prompt.size()) {
                while (st.pi < st.points.size() && st.points[st.pi] <= st.at) ++st.pi;
                size_t n = std::min(kSeg, prompt.size() - st.at);
                if (st.pi < st.points.size()) n = std::min(n, st.points[st.pi] - st.at);
                const bool last = st.at + n == prompt.size();
                logits = q4e->forward(std::span<const int32_t>(prompt.data() + st.at, n), last);
                st.history.insert(st.history.end(), prompt.begin() + long(st.at), prompt.begin() + long(st.at + n));
                st.at += n;
                live_prefill_tokens.fetch_add(n, std::memory_order_relaxed);
                if (!last && st.pi < st.points.size() && st.points[st.pi] == st.at)
                    q4e_snapshot(s, prompt, st.at, st.salt, nullptr);
                bool cancel = false;
                {
                    std::lock_guard lk(job.mu);
                    cancel = job.cancel;
                }
                if (cancel) { st.r.finish = "abort"; aborted = true; break; }
                if (!solo || queued() > 0) break;
            }
        }
        if (aborted) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            q4e_finish_slot(s);
            return;
        }
        if (st.at == prompt.size()) {
            const int32_t first = sample_logits(logits, sp, st.rng);
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            if (job.images.empty() && sp.max_tokens <= 1) st.snap_end_logits = std::move(logits);
            else st.snap_end_logits.clear();
            st.pending_tok = first;
            st.phase = Q4eSlot::Decode;
            if (!q4e_emit(s, first) || q4e->slot_position(s) + 1 >= opt.max_model_len) q4e_finish_slot(s);
        }
    }

    // 100% lossless Eq.11 multi-child without-replacement recursive residual rejection sampling for on-device Top-64 (0 < top_k <= 64).
    template <typename DistBuilder>
    static void q4e_eq11_verify_tree_dist(const Qwen4ExpDFlash2::Draft16Output& d16, DistBuilder&& build_dist,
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
                // Exact 100% lossless Multi-Child 1-Hot Tree Verification:
                // Sequential 1-hot tests over distinct children c_1..c_m -> unconditional accept prob = sum p(c_k)!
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
    // Uses lazy per-row logits fetcher so ONLY visited path nodes (~4 rows) are downloaded instead of all 16 rows (16 MiB)!
    template <typename RowFetcher>
    static void q4e_eq11_verify_tree(const Qwen4ExpDFlash2::Draft16Output& d16, RowFetcher&& fetch_row,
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
                // Exact zero-sort O(V) Eq.11 fast path for pure temperature sampling (T>0, top_k=0, top_p=1, min_p=0).
                // Since q is supported only on <=16 tracked tokens u_id[0..M-1], every other vocab token's
                // residual scales by a single scalar `bg_scale`, avoiding 200K sorting & O(200K*16) loops!
                const float* lp = fetch_row(cur);
                const auto [mx, best_id] = fast_max_and_argmax(lp, V);
                const float inv_t = 1.0f / sp.temperature;
                const float cut_lg = mx - 30.0f * sp.temperature;
                const double Z = fast_softmax_sum_collect(lp, V, mx, inv_t, cut_lg, 1e30f, nullptr);
                const double inv_Z = (Z > 0.0) ? (1.0 / Z) : 0.0;
                // Collect unique tracked token IDs (all Eq.11 candidates + children of cur)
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
                    // Exact 100% lossless Multi-Child 1-Hot Tree Verification (pure_temp O(V) path)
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
                // Exact 100% lossless Multi-Child 1-Hot Tree Verification (general top-k/top-p/min-p path)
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

    // Batched multi-sequence prefill for B in {2, 4, 8} concurrent text-only prompts sharing ONE Rolling-SRAM MoE pass.
    bool q4e_step_prefill_batch(const std::vector<uint32_t>& pf_slots, bool solo) {
        using clk = std::chrono::steady_clock;
        static const bool no_pf_batch = std::getenv("G2E_Q4E_NO_PF_BATCH") != nullptr;
        if (no_pf_batch || pf_slots.size() < 2 || !q4e->direct() || !q4e->direct()->prefill_ready()) return false;

        struct Cand { uint32_t slot; size_t avail; };
        std::vector<Cand> cands;
        cands.reserve(pf_slots.size());
        for (uint32_t s : pf_slots) {
            auto& st = q4e_slots[s];
            if (!st.job || !st.img_spans.empty()) continue;
            bool cancel = false;
            {
                std::lock_guard lk(st.job->mu);
                cancel = st.job->cancel;
            }
            if (cancel) continue;
            while (st.pi < st.points.size() && st.points[st.pi] <= st.at) ++st.pi;
            size_t lim = st.job->prompt.size();
            if (st.pi < st.points.size()) lim = std::min(lim, st.points[st.pi]);
            const size_t avail = lim > st.at ? lim - st.at : 0;
            if (avail >= 64u && q4e->slot_position(s) == st.at) cands.push_back({s, avail});
        }
        if (cands.size() < 2) return false;
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.avail > b.avail; });

        const uint32_t max_t = q4e->direct()->prefill_max_t();
        const uint32_t t_cap = solo ? max_t : std::min<uint32_t>(max_t, 4096u);
        static constexpr uint32_t kBuckets[] = {8192u, 4096u, 2048u, 1024u, 512u, 128u};
        static constexpr uint32_t kBs[] = {8u, 4u, 2u};
        uint32_t best_B = 0, best_L = 0, best_T = 0;
        for (uint32_t B : kBs) {
            if (cands.size() < B) continue;
            const size_t min_avail = cands[B - 1].avail;
            for (uint32_t T_tot : kBuckets) {
                if (T_tot > t_cap || (T_tot % B) != 0) continue;
                const uint32_t L = T_tot / B;
                if (L < 64u || (L % 64u) != 0 || L > min_avail) continue;
                if (T_tot > best_T || (T_tot == best_T && B > best_B)) {
                    best_B = B; best_L = L; best_T = T_tot;
                }
                break;
            }
        }
        if (best_B < 2) return false;

        std::vector<uint32_t> chosen(best_B);
        std::vector<std::span<const int32_t>> spans(best_B);
        bool any_last = false;
        for (uint32_t b = 0; b < best_B; ++b) {
            const uint32_t s = cands[b].slot;
            auto& st = q4e_slots[s];
            if (!reserve_q4e_kv(s, uint32_t(st.at + best_L + 16u))) return false;
            chosen[b] = s;
            spans[b] = std::span<const int32_t>(st.job->prompt.data() + st.at, best_L);
            if (st.at + best_L == st.job->prompt.size()) any_last = true;
        }

        std::vector<std::vector<float>> logits_vec;
        q4e->prefill_batch(chosen, spans, any_last, any_last ? &logits_vec : nullptr, nullptr, true);

        for (uint32_t b = 0; b < best_B; ++b) {
            const uint32_t s = chosen[b];
            auto& st = q4e_slots[s];
            const auto& prompt = st.job->prompt;
            st.history.insert(st.history.end(), prompt.begin() + long(st.at), prompt.begin() + long(st.at + best_L));
            st.at += best_L;
            live_prefill_tokens.fetch_add(best_L, std::memory_order_relaxed);
            const bool last = (st.at == prompt.size());
            if (!last && st.pi < st.points.size() && st.points[st.pi] == st.at)
                q4e_snapshot(s, prompt, st.at, st.salt, nullptr);
            if (last) {
                const int32_t first = sample_logits(logits_vec[b], st.job->sp, st.rng);
                st.t1 = clk::now();
                st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
                if (st.job->sp.max_tokens <= 1) st.snap_end_logits = std::move(logits_vec[b]);
                else st.snap_end_logits.clear();
                st.pending_tok = first;
                st.phase = Q4eSlot::Decode;
                if (!q4e_emit(s, first) || q4e->slot_position(s) + 1 >= opt.max_model_len) q4e_finish_slot(s);
            }
        }
        return true;
    }

    // 2-slot batched speculative decode (2 x T=8 = 16 rows sharing ONE FP8 dense + Hybrid MoE + LM Head pass!).
    // Uses 0Tr-FGCB-Tree (N=8 prefix of 1-pass draft16) for BOTH greedy (T=0) AND 100% lossless Eq.11 (T>0)!
    bool q4e_step_decode_pair(uint32_t sA, uint32_t sB) {
        static const bool no_b2x8 = std::getenv("G2E_Q4E_NO_BATCH_DECODE") != nullptr;
        if (no_b2x8 || sA == sB || !q4e->dflash2_ready() || !q4e->direct() || !q4e->direct()->verify_batch_2x8_ready())
            return false;
        auto& stA = q4e_slots[sA];
        auto& stB = q4e_slots[sB];
        if (!stA.job || !stB.job) return false;
        const auto& spA = stA.job->sp;
        const auto& spB = stB.job->sp;
        const uint32_t posA = q4e->slot_position(sA);
        const uint32_t posB = q4e->slot_position(sB);
        const size_t leftA = spA.max_tokens > stA.r.tokens.size() ? spA.max_tokens - stA.r.tokens.size() : 0;
        const size_t leftB = spB.max_tokens > stB.r.tokens.size() ? spB.max_tokens - stB.r.tokens.size() : 0;
        if (posA + 8u > opt.max_model_len || posB + 8u > opt.max_model_len || leftA < 2 || leftB < 2) return false;
        if (!reserve_q4e_kv(sA, posA + 8u) || !reserve_q4e_kv(sB, posB + 8u)) return false;
        stA.has_next_d16 = false;
        stB.has_next_d16 = false;

        std::array<int32_t, 8> blkA{}, blkB{};
        std::array<int32_t, 8> parA{-1, 0, 1, 2, 3, 4, 5, 6}, parB{-1, 0, 1, 2, 3, 4, 5, 6};
        std::array<std::array<int32_t, 3>, 8> pos3dA{}, pos3dB{};
        Qwen4ExpDFlash2::Draft16Output d16A, d16B;
        const bool use_tree8 = q4e->dflash2()->tree16_ready();
        if (use_tree8) {
            q4e->select_slot(sA); const int64_t deltaA = q4e->mrope_delta();
            q4e->select_slot(sB); const int64_t deltaB = q4e->mrope_delta();
            std::array<float, 64> ruA{}, ruB{};
            std::uniform_real_distribution<float> uf(0.0f, 1.0f);
            if (!spA.greedy()) for (float& u : ruA) u = uf(stA.rng);
            if (!spB.greedy()) for (float& u : ruB) u = uf(stB.rng);
            q4e->dflash2()->draft_2x8(
                sA, stA.pending_tok, posA, sB, stB.pending_tok, posB, d16A, d16B,
                spA.greedy() ? 0.0f : float(spA.temperature), spA.greedy() ? nullptr : ruA.data(),
                spB.greedy() ? 0.0f : float(spB.temperature), spB.greedy() ? nullptr : ruB.data());
            for (uint32_t k = 0; k < 8; ++k) {
                blkA[k] = d16A.tokens[k]; parA[k] = d16A.par[k];
                blkB[k] = d16B.tokens[k]; parB[k] = d16B.par[k];
                const int32_t pA = int32_t(int64_t(posA + d16A.depth[k]) + deltaA);
                const int32_t pB = int32_t(int64_t(posB + d16B.depth[k]) + deltaB);
                pos3dA[k] = {pA, pA, pA};
                pos3dB[k] = {pB, pB, pB};
            }
        } else {
            Qwen4ExpDFlash2::DraftOutput doutA, doutB;
            q4e->select_slot(sA);
            const int64_t deltaA = q4e->mrope_delta();
            q4e->dflash2()->draft(stA.pending_tok, posA, doutA);
            q4e->select_slot(sB);
            const int64_t deltaB = q4e->mrope_delta();
            q4e->dflash2()->draft(stB.pending_tok, posB, doutB);
            blkA[0] = stA.pending_tok;
            blkB[0] = stB.pending_tok;
            for (uint32_t k = 0; k < 7; ++k) {
                blkA[size_t(k + 1)] = doutA.draft_tokens[k];
                blkB[size_t(k + 1)] = doutB.draft_tokens[k];
            }
            for (uint32_t k = 0; k < 8; ++k) {
                const int32_t pA = int32_t(int64_t(posA + k) + deltaA);
                const int32_t pB = int32_t(int64_t(posB + k) + deltaB);
                pos3dA[k] = {pA, pA, pA};
                pos3dB[k] = {pB, pB, pB};
                d16A.tokens[k] = blkA[k]; d16A.par[k] = parA[k]; d16A.depth[k] = k;
                d16B.tokens[k] = blkB[k]; d16B.par[k] = parB[k]; d16B.depth[k] = k;
            }
        }

        const bool want_logits = !spA.greedy() || !spB.greedy();
        const bool use_tk64 = want_logits && q4e->direct()->v16_topk64_ready() &&
                              (spA.greedy() || (spA.top_k > 0 && spA.top_k <= 64)) &&
                              (spB.greedy() || (spB.top_k > 0 && spB.top_k <= 64));
        std::array<int32_t, 8> amA{}, amB{};
        q4e->direct()->verify_batch_2x8(
            sA, blkA, pos3dA, sB, blkB, pos3dB, want_logits,
            nullptr, (!want_logits && spA.greedy()) ? &amA : nullptr,
            nullptr, (!want_logits && spB.greedy()) ? &amB : nullptr,
            parA, parB, use_tk64);

        Qwen4ExpDirect::TopK64Part tk16[16];
        if (use_tk64) q4e->direct()->download_v16_topk64_all(tk16);

        thread_local std::vector<float> q4e_lrow;
        const size_t V = q4e->config().vocab;
        if (want_logits && !use_tk64 && q4e_lrow.size() != V) q4e_lrow.resize(V);
        auto eval_half = [&](uint32_t row_base, const SamplingParams& sp, std::mt19937_64& rng,
                             const Qwen4ExpDFlash2::Draft16Output& d16,
                             const std::array<int32_t, 8>& blk, const std::array<int32_t, 8>& par,
                             const std::array<int32_t, 8>& am,
                             std::vector<int32_t>& path, std::vector<int32_t>& acc_toks,
                             std::vector<int32_t>& emitted) {
            path.clear(); acc_toks.clear(); emitted.clear();
            auto fetch_row = [&](int32_t cur) -> const float* {
                q4e->direct()->download_v16_logits_row(row_base + uint32_t(cur), q4e_lrow.data());
                return q4e_lrow.data();
            };
            if (sp.greedy()) {
                int32_t cur = 0;
                path.push_back(0);
                acc_toks.push_back(blk[0]);
                while (true) {
                    int32_t tok = 0;
                    if (!want_logits) {
                        tok = am[size_t(cur)];
                    } else if (use_tk64) {
                        const uint32_t row_id = row_base + uint32_t(cur);
                        tok = build_target_dist_topk64(tk16[row_id], V, sp, [&](float xsc) -> const float* {
                            if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                            q4e->direct()->download_v16_raw_logits_rescaled(row_id, xsc, q4e_lrow.data());
                            return q4e_lrow.data();
                        })[0].first;
                    } else {
                        const float* row = fetch_row(cur);
                        tok = int32_t(std::max_element(row, row + V) - row);
                    }
                    emitted.push_back(tok);
                    int32_t nxt = -1;
                    for (int32_t n = cur + 1; n < 8; ++n) {
                        if (par[size_t(n)] == cur && blk[size_t(n)] == tok) { nxt = n; break; }
                    }
                    if (nxt >= 0) {
                        path.push_back(nxt);
                        acc_toks.push_back(tok);
                        cur = nxt;
                    } else {
                        break;
                    }
                }
            } else if (use_tk64) {
                q4e_eq11_verify_tree_dist(d16, [&](int32_t cur) {
                    const uint32_t row_id = row_base + uint32_t(cur);
                    return build_target_dist_topk64(tk16[row_id], V, sp, [&](float xsc) -> const float* {
                        if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                        q4e->direct()->download_v16_raw_logits_rescaled(row_id, xsc, q4e_lrow.data());
                        return q4e_lrow.data();
                    });
                }, rng, path, acc_toks, emitted, 8);
            } else {
                q4e_eq11_verify_tree(d16, fetch_row, V, sp, rng, path, acc_toks, emitted, 8);
            }
        };

        std::vector<int32_t> pathA, accTokA, emitA, pathB, accTokB, emitB;
        pathA.reserve(8); accTokA.reserve(8); emitA.reserve(8);
        pathB.reserve(8); accTokB.reserve(8); emitB.reserve(8);
        eval_half(0u, spA, stA.rng, d16A, blkA, parA, amA, pathA, accTokA, emitA);
        eval_half(8u, spB, stB.rng, d16B, blkB, parB, amB, pathB, accTokB, emitB);

        auto emit_half = [&](uint32_t s, uint32_t pos, const std::vector<int32_t>& emitted,
                             uint32_t& m_out, int32_t& last_out) -> bool {
            uint32_t m = 0;
            int32_t last_tok = emitted.back();
            bool keep = true;
            for (size_t i = 0; i < emitted.size(); ++i) {
                const int32_t tok_i = emitted[i];
                last_tok = tok_i;
                ++m;
                if (!q4e_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) { keep = false; break; }
            }
            m_out = m;
            last_out = last_tok;
            return keep;
        };

        uint32_t mA = 0, mB = 0;
        int32_t lastA = emitA.back(), lastB = emitB.back();
        const bool keepA = emit_half(sA, posA, emitA, mA, lastA);
        const bool keepB = emit_half(sB, posB, emitB, mB, lastB);

        q4e->direct()->commit_batch_2x8(
            mA, std::span<const int32_t>(accTokA.data(), mA),
            mB, std::span<const int32_t>(accTokB.data(), mB),
            std::span<const int32_t>(pathA.data(), mA),
            std::span<const int32_t>(pathB.data(), mB));

        stA.history.insert(stA.history.end(), accTokA.begin(), accTokA.begin() + long(mA));
        stA.pending_tok = lastA;
        stA.r.rounds++;
        stB.history.insert(stB.history.end(), accTokB.begin(), accTokB.begin() + long(mB));
        stB.pending_tok = lastB;
        stB.r.rounds++;
        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);

        if (!keepA || q4e->slot_position(sA) + 1 >= opt.max_model_len) q4e_finish_slot(sA);
        if (!keepB || q4e->slot_position(sB) + 1 >= opt.max_model_len) q4e_finish_slot(sB);
        return true;
    }

    void q4e_step_decode(uint32_t s) {
        auto& st = q4e_slots[s];
        const auto& sp = st.job->sp;
        q4e->select_slot(s);
        const uint32_t pos = q4e->position();
        if (pos + 1 >= opt.max_model_len) { q4e_finish_slot(s); return; }

        const size_t tok_left = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;

        // Fast path 1: Verify16 + 0Tr-FGCB-Tree (greedy AND lossless Eq.11 T>0, both dense & sparse long-context!)
        static const bool no_v16 = std::getenv("G2E_Q4E_NO_VERIFY16") != nullptr;
        const bool can_v16 = !no_v16 && q4e->dflash2_ready() && q4e->dflash2()->draft16_ready() &&
                             q4e->direct() && q4e->direct()->verify16_ready() &&
                             pos + 16u <= opt.max_model_len && tok_left >= 2;
        if (can_v16 && reserve_q4e_kv(s, pos + 16u)) {
            q4e->select_slot(s);
            Qwen4ExpDFlash2::Draft16Output d16;
            if (st.has_next_d16 && st.next_d16_pos == pos && st.next_d16_anchor == st.pending_tok) {
                d16 = st.next_d16;
                st.has_next_d16 = false;
            } else {
                st.has_next_d16 = false;
                const bool allow_tree = sp.greedy() || q4e->dflash2()->tree16_ready();
                if (sp.greedy()) {
                    q4e->dflash2()->draft16(st.pending_tok, pos, allow_tree, d16);
                } else {
                    std::array<float, 64> rand_u{};
                    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                    for (float& u : rand_u) u = uf(st.rng);
                    q4e->dflash2()->draft16(st.pending_tok, pos, allow_tree, d16, float(sp.temperature), rand_u.data());
                }
            }
            if (d16.count == 16) {
                std::array<std::array<int32_t, 3>, 16> pos3d{};
                const int64_t delta = q4e->mrope_delta();
                for (uint32_t k = 0; k < 16; ++k) {
                    const int32_t p = int32_t(int64_t(pos + d16.depth[k]) + delta);
                    pos3d[k] = {p, p, p};
                }
                std::vector<int32_t> acc_path, acc_toks, emitted;
                acc_path.reserve(16); acc_toks.reserve(16); emitted.reserve(16);
                if (sp.greedy()) {
                    std::array<int32_t, 16> v_am{};
                    q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, false, nullptr, &v_am);
                    int32_t cur = 0;
                    acc_path.push_back(0);
                    acc_toks.push_back(d16.tokens[0]);
                    while (true) {
                        const int32_t tok = v_am[size_t(cur)];
                        emitted.push_back(tok);
                        int32_t nxt = -1;
                        for (int32_t n = cur + 1; n < 16; ++n) {
                            if (d16.par[size_t(n)] == cur && d16.tokens[size_t(n)] == tok) { nxt = n; break; }
                        }
                        if (nxt >= 0) {
                            acc_path.push_back(nxt);
                            acc_toks.push_back(tok);
                            cur = nxt;
                        } else {
                            break;
                        }
                    }
                } else if (sp.top_k > 0 && sp.top_k <= 64 && q4e->direct()->v16_topk64_ready()) {
                    q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, true, nullptr, nullptr, true);
                    Qwen4ExpDirect::TopK64Part tk16[16];
                    q4e->direct()->download_v16_topk64_all(tk16);
                    thread_local std::vector<float> q4e_lrow;
                    const size_t V = q4e->config().vocab;
                    q4e_eq11_verify_tree_dist(d16, [&](int32_t cur) {
                        return build_target_dist_topk64(tk16[size_t(cur)], V, sp, [&](float xsc) -> const float* {
                            if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                            q4e->direct()->download_v16_raw_logits_rescaled(uint32_t(cur), xsc, q4e_lrow.data());
                            return q4e_lrow.data();
                        });
                    }, st.rng, acc_path, acc_toks, emitted);
                } else {
                    thread_local std::vector<float> q4e_lrow;
                    const size_t V = q4e->config().vocab;
                    if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                    q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, true, nullptr, nullptr);
                    auto fetch_row = [&](int32_t cur) -> const float* {
                        q4e->direct()->download_v16_logits_row(uint32_t(cur), q4e_lrow.data());
                        return q4e_lrow.data();
                    };
                    q4e_eq11_verify_tree(d16, fetch_row, V, sp, st.rng, acc_path, acc_toks, emitted);
                }

                uint32_t m = 0;
                int32_t last_tok = emitted.back();
                bool keep = true;
                for (size_t i = 0; i < emitted.size(); ++i) {
                    const int32_t tok_i = emitted[i];
                    last_tok = tok_i;
                    ++m;
                    if (!q4e_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) {
                        keep = false;
                        break;
                    }
                }
                const size_t tok_left_after = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;
                const bool want_nd = keep && (pos + m + 16u <= opt.max_model_len) && (tok_left_after >= 2);
                Qwen4ExpDirect::CommitNextDraft nd;
                std::array<float, 64> next_ru{};
                if (want_nd) {
                    nd.next_anchor = last_tok;
                    nd.out = &st.next_d16;
                    if (!sp.greedy()) {
                        nd.temp = float(sp.temperature);
                        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                        for (float& u : next_ru) u = uf(st.rng);
                        nd.rand_u_64 = next_ru.data();
                    }
                }
                q4e->direct()->commit_verify16(m, std::span<const int32_t>(acc_path.data(), m),
                                               std::span<const int32_t>(acc_toks.data(), m),
                                               want_nd ? &nd : nullptr);
                if (want_nd && nd.done) {
                    st.has_next_d16 = true;
                    st.next_d16_pos = pos + m;
                    st.next_d16_anchor = last_tok;
                } else {
                    st.has_next_d16 = false;
                }
                st.history.insert(st.history.end(), acc_toks.begin(), acc_toks.begin() + long(m));
                st.pending_tok = last_tok;
                st.r.rounds++;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                if (!keep || q4e->position() + 1 >= opt.max_model_len) q4e_finish_slot(s);
                return;
            }
            if (d16.count == 8 && q4e->direct()->verify_ready()) {
                std::array<int32_t, 8> blk8{};
                std::array<int32_t, 8> par8{};
                std::array<std::array<int32_t, 3>, 8> pos3d8{};
                const int64_t delta = q4e->mrope_delta();
                for (uint32_t k = 0; k < 8; ++k) {
                    blk8[k] = d16.tokens[k];
                    par8[k] = d16.par[k];
                    const int32_t p = int32_t(int64_t(pos + d16.depth[k]) + delta);
                    pos3d8[k] = {p, p, p};
                }
                std::vector<int32_t> acc_path, acc_toks, emitted;
                acc_path.reserve(8); acc_toks.reserve(8); emitted.reserve(8);
                if (sp.greedy()) {
                    std::array<int32_t, 8> v_am{};
                    q4e->direct()->verify_block(blk8, pos3d8, false, nullptr, &v_am, par8);
                    int32_t cur = 0;
                    acc_path.push_back(0);
                    acc_toks.push_back(blk8[0]);
                    while (true) {
                        const int32_t tok = v_am[size_t(cur)];
                        emitted.push_back(tok);
                        int32_t nxt = -1;
                        for (int32_t n = cur + 1; n < 8; ++n) {
                            if (par8[size_t(n)] == cur && blk8[size_t(n)] == tok) { nxt = n; break; }
                        }
                        if (nxt >= 0) {
                            acc_path.push_back(nxt);
                            acc_toks.push_back(tok);
                            cur = nxt;
                        } else {
                            break;
                        }
                    }
                } else if (sp.top_k > 0 && sp.top_k <= 64 && q4e->direct()->v8_topk64_ready()) {
                    q4e->direct()->verify_block(blk8, pos3d8, true, nullptr, nullptr, par8, true);
                    Qwen4ExpDirect::TopK64Part tk8[8];
                    q4e->direct()->download_v8_topk64_all(tk8);
                    thread_local std::vector<float> q4e_lrow;
                    const size_t V = q4e->config().vocab;
                    q4e_eq11_verify_tree_dist(d16, [&](int32_t cur) {
                        return build_target_dist_topk64(tk8[size_t(cur)], V, sp, [&](float xsc) -> const float* {
                            if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                            q4e->direct()->download_v8_raw_logits_rescaled(uint32_t(cur), xsc, q4e_lrow.data());
                            return q4e_lrow.data();
                        });
                    }, st.rng, acc_path, acc_toks, emitted, 8);
                } else {
                    thread_local std::vector<float> q4e_lrow;
                    const size_t V = q4e->config().vocab;
                    if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                    q4e->direct()->verify_block(blk8, pos3d8, true, nullptr, nullptr, par8);
                    auto fetch_row = [&](int32_t cur) -> const float* {
                        q4e->direct()->download_v8_logits_row(uint32_t(cur), q4e_lrow.data());
                        return q4e_lrow.data();
                    };
                    q4e_eq11_verify_tree(d16, fetch_row, V, sp, st.rng, acc_path, acc_toks, emitted, 8);
                }

                uint32_t m = 0;
                int32_t last_tok = emitted.back();
                bool keep = true;
                for (size_t i = 0; i < emitted.size(); ++i) {
                    const int32_t tok_i = emitted[i];
                    last_tok = tok_i;
                    ++m;
                    if (!q4e_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) {
                        keep = false;
                        break;
                    }
                }
                const size_t tok_left_after = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;
                const bool want_nd = keep && (pos + m + 16u <= opt.max_model_len) && (tok_left_after >= 2);
                Qwen4ExpDirect::CommitNextDraft nd;
                std::array<float, 64> next_ru{};
                if (want_nd) {
                    nd.next_anchor = last_tok;
                    nd.out = &st.next_d16;
                    if (!sp.greedy()) {
                        nd.temp = float(sp.temperature);
                        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                        for (float& u : next_ru) u = uf(st.rng);
                        nd.rand_u_64 = next_ru.data();
                    }
                }
                q4e->direct()->commit_verify(m, std::span<const int32_t>(acc_toks.data(), m),
                                             std::span<const int32_t>(acc_path.data(), m),
                                             want_nd ? &nd : nullptr);
                if (want_nd && nd.done) {
                    st.has_next_d16 = true;
                    st.next_d16_pos = pos + m;
                    st.next_d16_anchor = last_tok;
                } else {
                    st.has_next_d16 = false;
                }
                st.history.insert(st.history.end(), acc_toks.begin(), acc_toks.begin() + long(m));
                st.pending_tok = last_tok;
                st.r.rounds++;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                if (!keep || q4e->position() + 1 >= opt.max_model_len) q4e_finish_slot(s);
                return;
            }
        }
        st.has_next_d16 = false;

        // Fast path 2: Verify8 fallback (when pos + 8 <= max_model_len < pos + 16, or adaptive B=8 / Verify16 disabled)
        const bool can_spec = q4e->dflash2_ready() && q4e->direct() && q4e->direct()->verify_ready() &&
                              pos + 8u <= opt.max_model_len && tok_left >= 2;
        if (can_spec && reserve_q4e_kv(s, pos + 8u)) {
            q4e->select_slot(s);
            Qwen4ExpDFlash2::DraftOutput dout;
            q4e->dflash2()->draft(st.pending_tok, pos, dout);

            std::array<int32_t, 8> blk{};
            blk[0] = st.pending_tok;
            for (uint32_t k = 0; k < 7; ++k) blk[size_t(k + 1)] = dout.draft_tokens[k];

            std::array<std::array<int32_t, 3>, 8> pos3d{};
            const int64_t delta = q4e->mrope_delta();
            for (uint32_t k = 0; k < 8; ++k) {
                const int32_t p = int32_t(int64_t(pos + k) + delta);
                pos3d[k] = {p, p, p};
            }

            uint32_t j = 0;
            int32_t bonus = 0;
            if (sp.greedy()) {
                std::array<int32_t, 8> v_am{};
                q4e->direct()->verify_block(blk, pos3d, false, nullptr, &v_am);
                while (j < 7 && v_am[j] == blk[size_t(j + 1)]) ++j;
                bonus = v_am[j];
            } else {
                const bool use_tk64 = (sp.top_k > 0 && sp.top_k <= 64 && q4e->direct()->v8_topk64_ready());
                Qwen4ExpDirect::TopK64Part tk8[8];
                thread_local std::vector<float> q4e_lrow;
                const size_t V = q4e->config().vocab;
                if (!use_tk64 && q4e_lrow.size() != V) q4e_lrow.resize(V);
                q4e->direct()->verify_block(blk, pos3d, true, nullptr, nullptr, {}, use_tk64);
                if (use_tk64) q4e->direct()->download_v8_topk64_all(tk8);
                auto row_dist = [&](uint32_t r) {
                    if (use_tk64) {
                        return build_target_dist_topk64(tk8[r], V, sp, [&](float xsc) -> const float* {
                            if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                            q4e->direct()->download_v8_raw_logits_rescaled(r, xsc, q4e_lrow.data());
                            return q4e_lrow.data();
                        });
                    }
                    q4e->direct()->download_v8_logits_row(r, q4e_lrow.data());
                    return build_target_dist(q4e_lrow.data(), V, sp);
                };
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                std::vector<std::pair<int32_t, double>> rej_p;
                while (j < 7) {
                    auto pa = row_dist(j);
                    const int32_t dtok = blk[size_t(j + 1)];
                    double pd = 0.0;
                    for (const auto& [id, pr] : pa)
                        if (id == dtok) { pd = pr; break; }
                    if (u01(st.rng) < pd) {
                        ++j;
                    } else {
                        rej_p = std::move(pa);
                        break;
                    }
                }
                if (j == 7) {
                    bonus = draw_dist(row_dist(7u), st.rng);
                } else {
                    const int32_t dtok = blk[size_t(j + 1)];
                    double total = 0.0;
                    for (const auto& [id, pr] : rej_p)
                        if (id != dtok) total += pr;
                    if (total <= 0.0) {
                        bonus = draw_dist(rej_p, st.rng);
                    } else {
                        double u = std::uniform_real_distribution<double>(0.0, total)(st.rng);
                        bonus = rej_p.back().first;
                        for (const auto& [id, pr] : rej_p) {
                            if (id == dtok) continue;
                            u -= pr;
                            if (u <= 0.0) { bonus = id; break; }
                        }
                    }
                }
            }

            uint32_t m = 0;
            int32_t last_tok = bonus;
            bool keep = true;
            for (uint32_t i = 0; i <= j; ++i) {
                const int32_t tok_i = (i < j) ? blk[size_t(i + 1)] : bonus;
                last_tok = tok_i;
                ++m;
                if (!q4e_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) {
                    keep = false;
                    break;
                }
            }
            q4e->direct()->commit_verify(m, std::span<const int32_t>(blk.data(), m));
            st.history.insert(st.history.end(), blk.begin(), blk.begin() + long(m));
            st.pending_tok = last_tok;
            st.r.rounds++;
            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
            if (!keep || q4e->position() + 1 >= opt.max_model_len) q4e_finish_slot(s);
            return;
        }

        if (!reserve_q4e_kv(s, pos + 1)) {
            q4e_finish_slot(s, "KV cache budget exceeded during decode", true);
            return;
        }
        q4e->select_slot(s);
        int32_t nt = 0;
        if (sp.greedy()) {
            nt = q4e->forward_argmax(std::span<const int32_t>(&st.pending_tok, 1));
        } else {
            const auto lg = q4e->forward(std::span<const int32_t>(&st.pending_tok, 1), true);
            nt = sample_logits(lg, sp, st.rng);
        }
        st.history.push_back(st.pending_tok);
        st.pending_tok = nt;
        st.r.rounds++;
        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
        if (!q4e_emit(s, nt) || q4e->position() + 1 >= opt.max_model_len) q4e_finish_slot(s);
    }

    void q4e_scheduler() {
        while (true) {
            std::vector<std::pair<uint32_t, std::shared_ptr<Job>>> starting;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&] {
                    if (has_pending_prefix_budget()) return true;
                    if (!queue.empty()) return true;
                    for (const auto& st : q4e_slots)
                        if (st.phase != Q4eSlot::Idle || st.snap_pending) return true;
                    return false;
                });
                uint64_t held = 0;
                for (uint32_t s = 0; s < q4e_slots.size(); ++s)
                    if (q4e_slots[s].phase != Q4eSlot::Idle) held += q4e->slot_kv(s);
                while (!queue.empty()) {
                    auto& job = queue.front();
                    const uint64_t need = q4e_kv_estimate(*job);
                    if (need > kv_budget) {
                        std::lock_guard jl(job->mu);
                        job->error = "not enough device memory for the KV cache of this request";
                        job->done = true;
                        job->cv.notify_one();
                        queue.pop_front();
                        continue;
                    }
                    if (held + need > kv_budget) break;
                    const uint64_t salt = ink_job_salt(*job);
                    const int s = pick_q4e_slot(*job, salt);
                    if (s < 0) break;
                    held += need;
                    q4e_slots[size_t(s)].phase = Q4eSlot::Prefill;
                    starting.push_back({uint32_t(s), job});
                    queue.pop_front();
                }
            }
            apply_pending_prefix_budget();
            for (auto& [s, job] : starting) {
                try {
                    q4e_begin_slot(s, std::move(job));
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] qwen4_exp slot %u begin: %s\n", s, e.what());
                    q4e_finish_slot(s, e.what(), true);
                }
            }
            std::vector<uint32_t> decoding, prefilling;
            for (uint32_t s = 0; s < q4e_slots.size(); ++s) {
                if (q4e_slots[s].phase == Q4eSlot::Decode) decoding.push_back(s);
                else if (q4e_slots[s].phase == Q4eSlot::Prefill) prefilling.push_back(s);
            }
            std::sort(prefilling.begin(), prefilling.end(), [&](uint32_t a, uint32_t b) {
                return q4e_slots[a].used < q4e_slots[b].used;
            });

            size_t di = 0;
            while (di < decoding.size()) {
                if (di + 1 < decoding.size()) {
                    const uint32_t sA = decoding[di], sB = decoding[di + 1];
                    bool batched = false;
                    try {
                        batched = q4e_step_decode_pair(sA, sB);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] qwen4_exp slots (%u,%u) batch decode: %s\n", sA, sB, e.what());
                        q4e_finish_slot(sA, e.what(), true);
                        q4e_finish_slot(sB, e.what(), true);
                        batched = true;
                    }
                    if (batched) { di += 2; continue; }
                }
                const uint32_t s = decoding[di++];
                try {
                    q4e_step_decode(s);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] qwen4_exp slot %u decode: %s\n", s, e.what());
                    q4e_finish_slot(s, e.what(), true);
                }
            }
            if (!prefilling.empty()) {
                bool batched_pf = false;
                if (prefilling.size() >= 2) {
                    try {
                        batched_pf = q4e_step_prefill_batch(prefilling, decoding.empty());
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] qwen4_exp batch prefill failed (%s); falling back\n", e.what());
                    }
                }
                if (!batched_pf) {
                    const uint32_t s = prefilling.front();
                    try {
                        q4e_step_prefill(s, decoding.empty());
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] qwen4_exp slot %u prefill: %s\n", s, e.what());
                        q4e_finish_slot(s, e.what(), true);
                    }
                }
            } else if (decoding.empty() && queued() == 0) {
                for (uint32_t s = 0; s < q4e_slots.size(); ++s) {
                    if (q4e_slots[s].phase == Q4eSlot::Idle && q4e_slots[s].snap_pending) {
                        q4e_flush_slot_snapshot(s, true);
                        break;
                    }
                }
            }
            uint32_t active = 0, ndec = 0, npf = 0;
            for (const auto& st : q4e_slots) {
                active += (st.phase != Q4eSlot::Idle);
                ndec += (st.phase == Q4eSlot::Decode);
                npf += (st.phase == Q4eSlot::Prefill);
            }
            slots_active = active;
            slots_decoding = ndec;
            slots_prefilling = npf;
            const uint64_t kvu = q4e->kv_total();
            if (kvu != kv_used.load(std::memory_order_relaxed) || !starting.empty() || active == 0) {
                kv_used = kvu;
                device_free_bytes = dev->info().free_bytes;
            }
        }
    }

    // ---- Qwen4-35B-A3B-FP8 (Qwen4Moe) engine: Native 1L MTP + RadixArk DFlash2 (Tree-16/B=8) + Vision + Prefix Cache ----
    void load_q4m() {
        opt.max_model_len = (opt.max_model_len + 255u) / 256u * 256u;
        opt.slots = std::clamp(opt.slots, 1u, 8u);
        q4m_mtp_k = std::clamp(opt.mtp_k, 1u, 5u);
        auto pick_model_file = [&](const std::string& rel) -> std::string {
            const std::string p1 = opt.model_dir + "/" + rel;
            if (std::ifstream(p1).good()) return p1;
            const std::string p2 = opt.model_dir + "/tokenizer-compat/" + rel;
            if (std::ifstream(p2).good()) return p2;
            return p1;
        };
        tok = std::make_unique<Tokenizer>(pick_model_file("tokenizer.json"));
        tpl = std::make_unique<ChatTemplate>(read_file(pick_model_file("chat_template.jinja")));
        const auto gc = ojson::parse(read_file(opt.model_dir + "/generation_config.json"));
        for (const char* k : {"temperature", "top_p", "top_k", "min_p"})
            if (gc.contains(k)) gen_defaults[k] = gc[k];
        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const auto up = target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] qwen4_moe weights %.2f GiB in %.1f s\n", up.gib, up.seconds);
        const uint32_t init_cap = std::min<uint32_t>(opt.max_model_len, 4096u);
        q4m = std::make_unique<Qwen4Moe>(*dev, *stream, *target, opt.model_dir, opt.max_model_len, opt.slots, init_cap);

        const bool want_df2_load = !opt.draft_pack.empty() && opt.spec_mode != "mtp" && opt.spec_mode != "off" &&
                                   !std::getenv("G2E_Q4M_NO_SPEC");
        if (want_df2_load) {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto du = draft->upload(*dev, *stream);
            if (q4m->attach_dflash2(*draft)) {
                std::fprintf(stderr, "[g2e] qwen4_moe DFlash2 drafter %.2f GiB in %.1f s\n", du.gib, du.seconds);
            } else {
                std::fprintf(stderr, "[g2e] qwen4_moe: DFlash2 attach failed\n");
                draft.reset();
            }
        }
        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            vision = std::make_unique<Vision>(*dev, *stream, *vpack);
            if (!opt.max_image_pixels) opt.max_image_pixels = std::min<uint64_t>(vision->max_pixels(), 4194304ull);
            std::fprintf(stderr, "[g2e] qwen4_moe vision weights %.2f GiB in %.1f s (images up to %llu pixels)\n",
                         vu.gib, vu.seconds, (unsigned long long)opt.max_image_pixels);
        }
        if (opt.spec_mode == "off" || std::getenv("G2E_Q4M_NO_SPEC")) {
            q4m_use_dflash2 = false; q4m_use_mtp = false; q4m_active_spec = "none";
        } else if (opt.spec_mode == "mtp") {
            q4m_use_mtp = q4m->mtp_ready() && q4m->direct() && q4m->direct()->verify_ready();
            q4m_active_spec = q4m_use_mtp
                                  ? (q4m->direct()->mtp_tree_ready() ? "Official-MTP-Tree4" : ("Official-MTP-K" + std::to_string(q4m_mtp_k)))
                                  : "none";
        } else if (opt.spec_mode == "dflash2") {
            q4m_use_dflash2 = q4m->dflash2_ready() && q4m->direct() && q4m->direct()->verify_ready();
            q4m_active_spec = q4m_use_dflash2
                                  ? (q4m->dflash2()->tree16_ready() ? "DFlash2-0TrTree16" : "DFlash2-B8")
                                  : "none";
        } else {
            const bool has_v   = q4m->direct() && q4m->direct()->verify_ready();
            const bool can_df2 = has_v && q4m->dflash2_ready();
            const bool can_mtp = has_v && q4m->mtp_ready();
            if (can_df2 && can_mtp && q4m->direct()->mtp_tree_ready()) {
                q4m_use_dflash2 = true;
                q4m_use_mtp     = true;
                q4m_active_spec = "Hybrid48-Adaptive-NG8";
            } else if (can_df2) {
                q4m_use_dflash2 = true;
                q4m_active_spec = q4m->dflash2()->tree16_ready() ? "DFlash2-0TrTree16" : "DFlash2-B8";
            } else if (can_mtp) {
                q4m_use_mtp = true;
                q4m_active_spec = q4m->direct()->mtp_tree_ready() ? "Official-MTP-Tree4" : ("Official-MTP-K" + std::to_string(q4m_mtp_k));
            } else {
                q4m_active_spec = "none";
            }
        }
        q4m->set_dflash2_active(q4m_use_dflash2);
        q4m->set_mtp_active(q4m_use_mtp);

        eos = {q4m->config().eos_token_id};
        if (gc.contains("eos_token_id")) {
            eos.clear();
            if (gc["eos_token_id"].is_array()) for (auto& e : gc["eos_token_id"]) eos.push_back(e.get<int32_t>());
            else eos.push_back(gc["eos_token_id"].get<int32_t>());
        }
        const auto ims = tok->encode("<|im_start|>");
        if (ims.size() == 1) im_start = ims[0];
        std::fprintf(stderr, "[g2e] qwen4_moe engine: %s | active_spec=%s\n",
                     q4m->engine_summary().c_str(), q4m_active_spec.c_str());

        // Warm-up: short prefill, T=1 decode, active speculative verifier(s) (DFlash2 + MTP Tree + waves), T=128 prefill
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> ids = tok->encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
        q4m->forward(ids, true);
        for (int i = 0; i < 2; ++i) q4m->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
        if (q4m_use_mtp && q4m->direct() && q4m->direct()->verify_ready()) {
            const int32_t pth[1] = {0};
            if (q4m->direct()->mtp_tree_ready()) {
                Qwen4ExpDFlash2::Draft16Output md{};
                q4m->direct()->mtp_draft_tree_from_last(ids.back(), q4m->position() - 1u, 0.0f, md, -1);
                const uint32_t p4 = q4m->position();
                std::array<std::array<int32_t, 3>, 4> pos4{};
                for (int k = 0; k < 4; ++k) pos4[size_t(k)] = {int32_t(p4 + md.depth[size_t(k)]), int32_t(p4 + md.depth[size_t(k)]), int32_t(p4 + md.depth[size_t(k)])};
                std::vector<int32_t> am4;
                q4m->direct()->verify_block(4u, std::span<const int32_t>(md.tokens.data(), 4u), pos4,
                                            std::span<const int32_t>(md.par.data(), 4u), false, nullptr, &am4);
                Qwen4MoeDirect::CommitNextDraft nd;
                Qwen4MoeDirect::TopK64Part tk0;
                nd.next_anchor = ids.back();
                nd.want_mtp_step0 = true;
                nd.mtp_topk64 = true;
                nd.mtp_tk_out = &tk0;
                q4m->direct()->commit_verify(1, pth, std::span<const int32_t>(md.tokens.data(), 1), &nd);
                if (nd.mtp_done) q4m->direct()->mtp_build_tree_after_step0(ids.back(), q4m->position(), tk0, 0.0f, md, -1);
            } else {
                Qwen4MoeDirect::MtpDraftOutput mout;
                q4m->direct()->mtp_draft_from_last(ids.back(), q4m->position() - 1u, q4m_mtp_k, false, mout);
                const uint32_t V = (q4m_mtp_k + 1u <= 4u) ? 4u : 8u;
                const uint32_t p0 = q4m->position();
                std::vector<int32_t> blk(V, ids.back());
                std::vector<std::array<int32_t, 3>> pos3d(V);
                for (uint32_t k = 0; k < q4m_mtp_k; ++k) blk[k + 1] = mout.draft_tokens[k];
                for (uint32_t k = 0; k < V; ++k) pos3d[k] = {int32_t(p0 + k), int32_t(p0 + k), int32_t(p0 + k)};
                std::vector<int32_t> am;
                q4m->direct()->verify_block(V, blk, pos3d, {}, false, nullptr, &am, false, q4m_mtp_k + 1u);
                q4m->direct()->commit_verify(1, pth, std::span<const int32_t>(blk.data(), 1));
            }
        }
        if (q4m_use_dflash2 && q4m->direct() && q4m->direct()->verify_ready()) {
            const uint32_t p0 = q4m->position();
            std::array<int32_t, 8> blk{};
            std::array<std::array<int32_t, 3>, 8> pos3d{};
            std::array<int32_t, 8> am{};
            for (int k = 0; k < 8; ++k) { blk[size_t(k)] = ids.back(); pos3d[size_t(k)] = {int32_t(p0 + k), int32_t(p0 + k), int32_t(p0 + k)}; }
            q4m->direct()->verify_block8(blk, pos3d, false, nullptr, &am);
            const int32_t pth[1] = {0};
            Qwen4ExpDFlash2::Draft16Output d16;
            Qwen4MoeDirect::CommitNextDraft nd;
            if (q4m->dflash2()->draft16_ready()) {
                nd.next_anchor = ids.back();
                nd.out = &d16;
                nd.also_mtp_kv = q4m_use_mtp;
            }
            q4m->direct()->commit_verify(1, pth, std::span<const int32_t>(blk.data(), 1), nd.out ? &nd : nullptr);
            if (!q4m_use_mtp && q4m->direct()->verify_ready(4u)) {
                const uint32_t p4 = q4m->position();
                std::array<std::array<int32_t, 3>, 4> pos4{};
                for (int k = 0; k < 4; ++k) pos4[size_t(k)] = {int32_t(p4 + k), int32_t(p4 + k), int32_t(p4 + k)};
                std::vector<int32_t> am4;
                q4m->direct()->verify_block(4u, std::span<const int32_t>(blk.data(), 4u), pos4, {}, false, nullptr, &am4);
                q4m->direct()->commit_verify(1, pth, std::span<const int32_t>(blk.data(), 1));
            }
            if (q4m->dflash2()->draft16_ready()) {
                if (!nd.done) q4m->dflash2()->draft16(ids.back(), q4m->position(), true, d16);
                if (d16.count == 16u) {
                    std::array<std::array<int32_t, 3>, 16> pos16{};
                    const uint32_t p1 = q4m->position();
                    for (int k = 0; k < 16; ++k) {
                        const int32_t p = int32_t(p1 + d16.depth[size_t(k)]);
                        pos16[size_t(k)] = {p, p, p};
                    }
                    std::array<int32_t, 16> am16{};
                    q4m->direct()->verify_block16(d16.tokens, pos16, d16.par, false, nullptr, &am16);
                    q4m->direct()->commit_verify(1, pth, std::span<const int32_t>(d16.tokens.data(), 1));
                }
            }
        }
        {
            std::vector<int32_t> blk = ids;
            while (blk.size() < 128u) blk.push_back(ids.back());
            q4m->reset();
            q4m->forward(std::span<const int32_t>(blk.data(), 128u), true);
        }
        q4m->reset();
        q4m->set_capacity(0);
        for (uint32_t k = 1; k < opt.slots; ++k) q4m->add_slot(0);
        q4m->select_slot(0);

        const auto dinfo = dev->info();
        const uint64_t free_now = dinfo.free_bytes;
        device_free_bytes = free_now;
        device_total_bytes = dinfo.total_bytes;
        const double margin_gb = [&]() {
            if (const char* e = std::getenv("G2E_Q4M_HBM_MARGIN_GB"); e && *e)
                return std::clamp(std::atof(e), 0.5, 16.0);
            if (opt.max_model_len >= 524288u) return 4.0;
            return (opt.slots <= 1) ? 1.5 : 2.0;
        }();
        const uint64_t kQ4mMargin = uint64_t(margin_gb * double(1ull << 30));
        const uint64_t max_kv = free_now > kQ4mMargin ? free_now - kQ4mMargin : 0;
        kv_budget = (opt.kv_gib > 0) ? std::min(uint64_t(opt.kv_gib * double(1ull << 30)), max_kv) : max_kv;
        q4m_slots.resize(opt.slots);
        kv_used = q4m->kv_total();
        q4m_kv_budget_tokens = kv_budget / std::max<uint64_t>(1, q4m->kv_bytes_for(1));
        std::fprintf(stderr, "[g2e] qwen4_moe warm-up %.1f s | %u slots, KV budget %.2f GiB (%.0fK tokens, device free %.2f GiB)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                     opt.slots, double(kv_budget) / double(1ull << 30),
                     double(q4m_kv_budget_tokens) / 1024.0, double(free_now) / double(1ull << 30));
        {
            const char* e = std::getenv("G2E_PREFIX_CACHE_GB");
            q4m_snap_budget = uint64_t(std::max(0.0, e ? std::atof(e) : 64.0) * double(1ull << 30));
            ink_snap_budget_live.store(q4m_snap_budget, std::memory_order_relaxed);
            std::fprintf(stderr, "[g2e] qwen4_moe host-RAM prefix cache budget %.1f GiB\n",
                         double(q4m_snap_budget) / double(1ull << 30));
        }
        sched_thread = std::thread([this] { q4m_scheduler(); });
        sched_thread.detach();
    }

    uint64_t q4m_kv_estimate(const Job& job) const {
        const uint32_t P = uint32_t(job.prompt.size());
        const uint32_t want = std::min<uint32_t>(opt.max_model_len, P + std::min<uint32_t>(job.sp.max_tokens, 2048u) + 17u);
        return q4m->kv_bytes_for(q4m->round_capacity(want));
    }

    int pick_q4m_slot(const Job& job, uint64_t salt) const {
        int best = -1;
        size_t best_match = 0;
        int best_fit = -1;
        const uint32_t need_rows = uint32_t(job.prompt.size() + 16);
        for (uint32_t s = 0; s < q4m_slots.size(); ++s) {
            const auto& st = q4m_slots[s];
            if (st.phase != Q4mSlot::Idle) continue;
            const size_t match = job.images.empty() && st.salt == salt && !st.history.empty() &&
                                 st.history.size() < job.prompt.size() &&
                                 q4m->slot_position(s) == st.history.size() &&
                                 std::equal(st.history.begin(), st.history.end(), job.prompt.begin())
                                     ? st.history.size() : 0;
            const uint32_t cap = q4m->slot_capacity(s);
            const int fit = cap >= need_rows ? 2 : (cap > 0 ? 1 : 0);
            const bool clean = !st.snap_pending;
            const bool best_clean = (best >= 0) ? !q4m_slots[size_t(best)].snap_pending : false;
            const bool better = best < 0 || match > best_match ||
                                (match == best_match &&
                                 ((clean && !best_clean) ||
                                  (clean == best_clean &&
                                   (fit > best_fit ||
                                    (fit == best_fit && st.used < q4m_slots[size_t(best)].used)))));
            if (better) { best = int(s); best_match = match; best_fit = fit; }
        }
        return best;
    }

    bool evict_one_idle_q4m_slot(uint32_t exclude_slot) {
        int v = -1;
        for (uint32_t s = 0; s < q4m_slots.size(); ++s) {
            if (s != exclude_slot && q4m_slots[s].phase == Q4mSlot::Idle && q4m->slot_capacity(s) > 0 &&
                (v < 0 || q4m_slots[s].used < q4m_slots[size_t(v)].used))
                v = int(s);
        }
        if (v < 0) return false;
        // Never stall an incoming request with a multi-GiB synchronous eviction snapshot!
        if (q4m_slots[size_t(v)].snap_pending &&
            q4m->state_bytes(uint32_t(q4m_slots[size_t(v)].history.size())) <= (512ull << 20))
            q4m_flush_slot_snapshot(uint32_t(v));
        q4m->select_slot(uint32_t(v));
        q4m->set_capacity(0);
        q4m_slots[size_t(v)].history.clear();
        q4m_slots[size_t(v)].snap_pending = false;
        q4m_slots[size_t(v)].snap_end_logits.clear();
        ++kv_evictions;
        return true;
    }

    bool reserve_q4m_kv(uint32_t slot, uint32_t need_rows) {
        const uint32_t min_cap = q4m->round_capacity(std::min<uint32_t>(need_rows, opt.max_model_len));
        const uint32_t cur_cap = q4m->slot_capacity(slot);
        // Rolling-SRAM DirectPlan QSA prefill keeps Synapse workspace <= 0.5 GiB up to 1M (down from ~15-16 GiB);
        // reserve conservative 4 GiB (>512K) / 2 GiB (>256K) headroom so 1M + 512K slots coexist safely in HBM.
        const uint64_t ws_margin = (min_cap > 524288u) ? (4ull << 30)
                                 : ((min_cap > 262144u) ? (2ull << 30) : 0ull);
        if (min_cap <= cur_cap) {
            if (ws_margin > 0) {
                while (dev->info().free_bytes < ws_margin) {
                    if (!evict_one_idle_q4m_slot(slot)) break;
                }
                q4m->select_slot(slot);
                kv_used = q4m->kv_total();
            }
            return true;
        }
        const uint32_t grow_rows = std::max<uint32_t>(need_rows, cur_cap ? std::min<uint32_t>(cur_cap * 2u, opt.max_model_len) : 4096u);
        uint32_t want_cap = q4m->round_capacity(std::min<uint32_t>(grow_rows, opt.max_model_len));
        if (want_cap > min_cap && q4m->kv_total() + (q4m->kv_bytes_for(want_cap) - q4m->kv_bytes_for(cur_cap)) > kv_budget)
            want_cap = min_cap;
        const uint64_t delta = q4m->kv_bytes_for(want_cap) - q4m->kv_bytes_for(cur_cap);
        while (q4m->kv_total() + delta > kv_budget ||
               (ws_margin > 0 && dev->info().free_bytes < delta + ws_margin)) {
            if (!evict_one_idle_q4m_slot(slot)) {
                if (q4m->kv_total() + delta > kv_budget) return false;
                break;
            }
        }
        q4m->select_slot(slot);
        q4m->set_capacity(want_cap);
        kv_used = q4m->kv_total();
        return true;
    }

    bool q4m_snapshot(uint32_t s, const std::vector<int32_t>& prompt, size_t n, uint64_t salt,
                      const std::vector<float>* end_logits = nullptr,
                      const std::function<bool()>& should_abort = {}) {
        if (!q4m_snap_budget || n < 16) return true;
        int existing = -1;
        for (size_t i = 0; i < q4m_snaps.size(); ++i) {
            auto& sn = q4m_snaps[i];
            if (sn.salt == salt && sn.tokens.size() == n && std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) {
                sn.used = ++q4m_snap_tick;
                if (!(end_logits && !end_logits->empty() && sn.last_logits.empty())) return true;
                existing = int(i);
                break;
            }
        }
        q4m->select_slot(s);
        const uint64_t bytes = (q4m->state_bytes(uint32_t(n)) + 4095) / 4096 * 4096;
        if (bytes > q4m_snap_budget) return true;
        try {
            if (should_abort && should_abort()) return false;
            // Evict old host snapshots BEFORE allocating a new multi-GiB buffer so we never overshoot RAM / thrash swap!
            if (existing >= 0) q4m_snaps.erase(q4m_snaps.begin() + existing);
            uint64_t held = 0;
            for (const auto& x : q4m_snaps) held += x.bytes;
            while (held + bytes > q4m_snap_budget && !q4m_snaps.empty()) {
                size_t v = 0;
                for (size_t i = 1; i < q4m_snaps.size(); ++i)
                    if (q4m_snaps[i].used < q4m_snaps[v].used) v = i;
                held -= q4m_snaps[v].bytes;
                q4m_snaps.erase(q4m_snaps.begin() + long(v));
            }
            ink_snap_used_bytes.store(held, std::memory_order_relaxed);
            ink_snap_count.store(q4m_snaps.size(), std::memory_order_relaxed);

            Q4mSnap sn;
            sn.buf = alloc_snap_host(bytes);
            if (!q4m->save_state_host(sn.buf.get(), sn.ple_ctx, sn.mrope_delta, should_abort)) return false;
            sn.tokens.assign(prompt.begin(), prompt.begin() + long(n));
            sn.salt = salt;
            sn.bytes = bytes;
            sn.used = ++q4m_snap_tick;
            if (end_logits && !end_logits->empty()) sn.last_logits = *end_logits;
            q4m_snaps.push_back(std::move(sn));
            uint64_t held_now = 0;
            for (const auto& x : q4m_snaps) held_now += x.bytes;
            ink_snap_used_bytes.store(held_now, std::memory_order_relaxed);
            ink_snap_count.store(q4m_snaps.size(), std::memory_order_relaxed);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] qwen4_moe: host snapshot skipped (%s)\n", e.what());
        }
        return true;
    }

    void q4m_flush_slot_snapshot(uint32_t s, bool allow_abort = false) {
        auto& st = q4m_slots[s];
        if (!st.snap_pending) return;
        if (!q4m_snap_budget || st.history.size() < 16 || q4m->slot_position(s) != st.history.size()) {
            st.snap_pending = false;
            st.snap_end_logits.clear();
            return;
        }
        std::function<bool()> abort_cb;
        if (allow_abort) abort_cb = [this]() { return queued() > 0 || has_pending_prefix_budget(); };
        const bool ok = q4m_snapshot(s, st.history, st.history.size(), st.salt,
                                     st.snap_end_logits.empty() ? nullptr : &st.snap_end_logits, abort_cb);
        if (ok) { st.snap_pending = false; st.snap_end_logits.clear(); }
    }

    bool q4m_emit(uint32_t s, int32_t t) {
        auto& st = q4m_slots[s];
        auto& job = *st.job;
        const auto& sp = job.sp;
        st.r.tokens.push_back(t);
        live_decode_tokens.fetch_add(1, std::memory_order_relaxed);
        bool cancel = false;
        {
            std::lock_guard lk(job.mu);
            job.tokens.push_back(t);
            job.cv.notify_one();
            cancel = job.cancel;
        }
        if (!sp.ignore_eos && std::find(eos.begin(), eos.end(), t) != eos.end()) { st.r.finish = "stop"; return false; }
        if (std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), t) != sp.stop_token_ids.end()) {
            st.r.finish = "stop"; st.r.stop_token = t; return false;
        }
        if (cancel) { st.r.finish = "abort"; return false; }
        if (st.r.tokens.size() >= sp.max_tokens) { st.r.finish = "length"; return false; }
        return true;
    }

    void q4m_finish_slot(uint32_t s, const std::string& error = "", bool drop_kv = false) {
        using clk = std::chrono::steady_clock;
        auto& st = q4m_slots[s];
        auto job = std::move(st.job);
        st.phase = Q4mSlot::Idle;
        st.img_spans.clear();
        st.has_next_d16 = false;
        st.has_next_mtp = false;
        st.reset_adapt(q4m_use_dflash2);
        st.used = ++sched_tick;
        if (!error.empty()) {
            try {
                q4m->select_slot(s);
                if (drop_kv) q4m->set_capacity(0);
                else q4m->reset();
            } catch (...) {}
            st.history.clear();
            st.snap_pending = false;
            st.snap_end_logits.clear();
        }
        if (!job) return;
        st.r.decode_ms = st.t1.time_since_epoch().count()
                             ? std::chrono::duration<double, std::milli>(clk::now() - st.t1).count()
                             : 0.0;
        const uint32_t dec_toks = st.r.tokens.size() > 1 ? uint32_t(st.r.tokens.size() - 1) : 0u;
        st.r.drafts_accepted = dec_toks > st.r.rounds ? dec_toks - st.r.rounds : 0u;
        const bool want_snap = error.empty() && st.r.finish != "abort" && job->images.empty() &&
                               !st.history.empty() && q4m->slot_position(s) == st.history.size();
        if (!want_snap || st.history.size() != job->prompt.size()) st.snap_end_logits.clear();
        st.snap_pending = want_snap && (q4m_snap_budget > 0);
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(st.r);
            job->error = error;
            job->done = true;
            job->cv.notify_one();
        }
    }

    void q4m_begin_slot(uint32_t s, std::shared_ptr<Job> job) {
        using clk = std::chrono::steady_clock;
        auto& st = q4m_slots[s];
        st.job = std::move(job);
        st.r = GenerationResult{};
        st.r.prompt_tokens = uint32_t(st.job->prompt.size());
        st.r.finish = "length";
        st.t0 = clk::now();
        st.t1 = {};
        st.at = 0; st.pi = 0;
        st.points.clear();
        st.img_spans.clear();
        st.has_next_d16 = false;
        st.has_next_mtp = false;
        st.reset_adapt(q4m_use_dflash2);
        st.rng.seed(st.job->sp.seed >= 0 ? uint64_t(st.job->sp.seed) : std::random_device{}());
        st.used = ++sched_tick;
        st.phase = Q4mSlot::Prefill;

        const auto& prompt = st.job->prompt;
        const auto& sp = st.job->sp;
        const uint64_t salt = ink_job_salt(*st.job);
        if (!reserve_q4m_kv(s, uint32_t(prompt.size() + 16))) {
            q4m_finish_slot(s, "not enough device memory for the KV cache of this request", true);
            return;
        }
        q4m->select_slot(s);

        const bool live = st.job->images.empty() && st.salt == salt && !st.history.empty() &&
                          st.history.size() < prompt.size() &&
                          std::equal(st.history.begin(), st.history.end(), prompt.begin()) &&
                          q4m->position() == st.history.size();
        if (live) {
            st.snap_pending = false;
            st.snap_end_logits.clear();
        } else if (st.snap_pending) {
            // Never stall a newly arrived request on a multi-GiB synchronous snapshot!
            if (q4m->state_bytes(uint32_t(st.history.size())) <= (512ull << 20)) {
                q4m_flush_slot_snapshot(s);
                q4m->select_slot(s);
            } else {
                st.snap_pending = false;
                st.snap_end_logits.clear();
            }
        }
        int best = -1;
        if (st.job->images.empty()) {
            for (size_t i = 0; i < q4m_snaps.size(); ++i) {
                const auto& sn = q4m_snaps[i];
                if (sn.salt != salt || sn.tokens.size() > prompt.size()) continue;
                if (sn.tokens.size() == prompt.size() && sn.last_logits.empty()) continue;
                if ((live && sn.tokens.size() <= st.history.size()) ||
                    (best >= 0 && sn.tokens.size() <= q4m_snaps[size_t(best)].tokens.size()))
                    continue;
                if (std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) best = int(i);
            }
        }
        std::vector<float> exact_logits;
        if (best >= 0) {
            auto& sn = q4m_snaps[size_t(best)];
            q4m->load_state_host(sn.buf.get(), uint32_t(sn.tokens.size()), sn.ple_ctx, sn.mrope_delta);
            if (sn.tokens.size() == prompt.size()) exact_logits = sn.last_logits;
            st.history = sn.tokens;
            sn.used = ++q4m_snap_tick;
            st.at = st.history.size();
            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
            ink_snap_restored_tokens.fetch_add(st.at, std::memory_order_relaxed);
        } else if (live) {
            st.at = st.history.size();
            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
            ink_snap_restored_tokens.fetch_add(st.at, std::memory_order_relaxed);
        } else {
            q4m->reset();
            st.history.clear();
            if (q4m_snap_budget && st.job->images.empty()) ink_snap_misses.fetch_add(1, std::memory_order_relaxed);
        }
        st.salt = salt;
        st.r.reused_tokens = uint32_t(st.at);

        if (!st.job->images.empty() && vision) {
            const uint64_t rowb = uint64_t(vision->out_hidden()) * 2;
            uint64_t rows = 0;
            for (const auto& im : st.job->images) rows += im.tokens();
            if (!st.image_feats || st.image_feats->size() < rows * rowb)
                st.image_feats = std::make_unique<DeviceBuffer>(*dev, rows * rowb);
            uint64_t at_row = 0;
            size_t k = 0;
            for (size_t i = 0; i < prompt.size() && k < st.job->images.size();) {
                if (prompt[i] != vision->image_token()) { ++i; continue; }
                const auto& im = st.job->images[k++];
                vision->encode(im, *st.image_feats, at_row * rowb);
                st.img_spans.push_back({uint32_t(i), im.grid_h / 2, im.grid_w / 2, st.image_feats.get(), at_row * rowb});
                at_row += im.tokens();
                i += im.tokens();
            }
        }
        // Mid-prefill turn-boundary snapshots: only for short/medium prompts (<=16K tokens, <=360 MiB) so
        // long prompts (32K..1M) never stall TTFT on multi-GiB synchronous HBM->Host dumps and stay 4-token aligned
        // on the 24-TPC parallel QSA indexer fast path! Full post-turn state is still saved async when idle.
        if (q4m_snap_budget > 0 && st.job->images.empty() && im_start >= 0 &&
            prompt.size() <= 16384 && prompt.size() > st.at + 1024) {
            size_t last_pt = st.at;
            for (size_t i = st.at + 512; i + 512 <= prompt.size(); ++i) {
                if (prompt[i] == im_start && i >= last_pt + 512) {
                    st.points.push_back(i);
                    last_pt = i;
                }
            }
            if (st.points.size() > 2) {
                st.points = {st.points.front(), st.points.back()};
            }
        }
        if (st.at < prompt.size()) st.points.push_back(prompt.size());
        if (st.at == prompt.size()) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            const int32_t first = sample_logits(exact_logits, sp, st.rng);
            st.pending_tok = first;
            st.phase = Q4mSlot::Decode;
            if (!q4m_emit(s, first) || q4m->slot_position(s) + 1 >= opt.max_model_len) q4m_finish_slot(s);
        }
    }

    void q4m_step_prefill(uint32_t s, bool solo) {
        using clk = std::chrono::steady_clock;
        auto& st = q4m_slots[s];
        auto& job = *st.job;
        const auto& prompt = job.prompt;
        const auto& sp = job.sp;
        q4m->select_slot(s);

        std::vector<float> logits;
        bool aborted = false;
        if (!st.img_spans.empty()) {
            logits = q4m->prefill_images(prompt, st.img_spans, true);
            st.history = prompt;
            st.at = prompt.size();
            live_prefill_tokens.fetch_add(prompt.size(), std::memory_order_relaxed);
        } else {
            const size_t kSeg = (q4m->direct() && q4m->direct()->prefill_ready())
                                    ? size_t(q4m->direct()->prefill_max_t())
                                    : 256u;
            while (st.at < prompt.size()) {
                while (st.pi < st.points.size() && st.points[st.pi] <= st.at) ++st.pi;
                size_t n = std::min(kSeg, prompt.size() - st.at);
                if (st.pi < st.points.size()) n = std::min(n, st.points[st.pi] - st.at);
                const bool last = st.at + n == prompt.size();
                const bool will_snap = !last && st.pi < st.points.size() && st.points[st.pi] == st.at + n;
                const uint32_t df2_win = q4m->dflash2() ? q4m->dflash2()->config().sliding_window : 0u;
                const bool cap_df2 = will_snap || (prompt.size() - (st.at + n) < df2_win);
                logits = q4m->forward(std::span<const int32_t>(prompt.data() + st.at, n), last, cap_df2);
                st.history.insert(st.history.end(), prompt.begin() + long(st.at), prompt.begin() + long(st.at + n));
                st.at += n;
                live_prefill_tokens.fetch_add(n, std::memory_order_relaxed);
                if (!last && st.pi < st.points.size() && st.points[st.pi] == st.at)
                    q4m_snapshot(s, prompt, st.at, st.salt, nullptr);
                bool cancel = false;
                { std::lock_guard lk(job.mu); cancel = job.cancel; }
                if (cancel) { st.r.finish = "abort"; aborted = true; break; }
                if (!solo || queued() > 0) break;
            }
        }
        if (aborted) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            q4m_finish_slot(s);
            return;
        }
        if (st.at == prompt.size()) {
            const int32_t first = sample_logits(logits, sp, st.rng);
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            if (job.images.empty() && sp.max_tokens <= 1) st.snap_end_logits = std::move(logits);
            else st.snap_end_logits.clear();
            st.pending_tok = first;
            st.phase = Q4mSlot::Decode;
            if (!q4m_emit(s, first) || q4m->slot_position(s) + 1 >= opt.max_model_len) q4m_finish_slot(s);
        }
    }

    void q4m_step_decode(uint32_t s) {
        auto& st = q4m_slots[s];
        auto& job = *st.job;
        const auto& sp = job.sp;
        const uint32_t pos = q4m->slot_position(s);
        const size_t tok_left = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;

        // Path A: Adaptive DFlash2 (M7) + Official 1L MTP Tree (Smart-4/Tree-4) + 16-gram Exact Suffix
        // Works seamlessly across 0..1M context with 0.00 ms mutual background KV sync & 100% lossless T=0 / T>0!
        const bool can_df2_a = q4m_use_dflash2 && q4m->dflash2_ready();
        const bool can_mtp_a = q4m_use_mtp && q4m->mtp_ready() && q4m->direct() && q4m->direct()->mtp_tree_ready();
        if ((can_df2_a || can_mtp_a) && q4m->direct() && q4m->direct()->verify_ready() &&
            pos > 0 && pos + 16u <= opt.max_model_len && tok_left >= 2 &&
            reserve_q4m_kv(s, std::min<uint32_t>(pos + 32u, opt.max_model_len))) {
            q4m->select_slot(s);
            const auto t_rd0 = std::chrono::steady_clock::now();
            const bool greedy = sp.greedy();
            const int mtp_tree_mode = (can_df2_a && can_mtp_a) ? -1 : (greedy ? -2 : -1);  // 10.7ms Tree-4 fallback in Hybrid, Smart-4 when MTP-only!
            std::array<float, 64> ru_buf{};
            auto fill_ru = [&]() -> const float* {
                if (greedy) return nullptr;
                std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                for (float& u : ru_buf) u = uf(st.rng);
                return ru_buf.data();
            };
            auto h16 = [](const int32_t* p, size_t n_prefix, int32_t last_t) -> uint64_t {
                uint64_t x = 0xcbf29ce484222325ull;
                for (size_t j = 0; j < n_prefix; ++j) {
                    x ^= uint64_t(uint32_t(p[j])) + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2);
                    x *= 0x100000001b3ull;
                }
                if (n_prefix == 15) {
                    x ^= uint64_t(uint32_t(last_t)) + 0x9e3779b97f4a7c15ull + (x << 6) + (x >> 2);
                    x *= 0x100000001b3ull;
                }
                return x ^ (x >> 31);
            };
            auto update_ng16 = [&]() {
                const size_t n = st.history.size();
                if (n < 512) return;
                const size_t win_start = (n > 8192) ? (n - 8192) : 16;
                const size_t start_i = std::max(win_start, st.adapt_ng_indexed);
                if (st.adapt_ng16.empty() && start_i < n) st.adapt_ng16.reserve(std::min<size_t>(n - start_i + 256, 16384));
                for (size_t i = start_i; i <= n; ++i) {
                    if (i >= 16) st.adapt_ng16[h16(&st.history[i - 16], 16, 0)] = uint32_t(i);
                }
                st.adapt_ng_indexed = n + 1;
            };
            auto try_suffix_draft = [&](int32_t anc, Qwen4ExpDFlash2::Draft16Output& out_d) -> bool {
                if (st.adapt_ng_cd > 0) return false;
                const size_t n = st.history.size();
                if (n < 512) return false;
                update_ng16();
                auto it = st.adapt_ng16.find(h16(&st.history[n - 15], 15, anc));
                if (it == st.adapt_ng16.end()) return false;
                const size_t m = it->second;
                if (m < 16 || m + 8 > n) return false;
                for (size_t j = 0; j < 15; ++j)
                    if (st.history[m - 16 + j] != st.history[n - 15 + j]) return false;
                if (st.history[m - 1] != anc) return false;
                out_d = Qwen4ExpDFlash2::Draft16Output{};
                out_d.tokens[0] = anc; out_d.par[0] = -1; out_d.depth[0] = 0; out_d.rank[0] = 0; out_d.root_alt_child = -1;
                for (uint32_t k = 1; k < 8u; ++k) {
                    out_d.tokens[k] = st.history[m + k - 1];
                    out_d.par[k] = int32_t(k) - 1;
                    out_d.depth[k] = k;
                    out_d.rank[k] = 0;
                }
                out_d.count = 8u;
                out_d.is_tree = false;
                out_d.per_node_cands = false;
                out_d.has_eq11_q = false;
                return true;
            };
            auto run_df2_fallback = [&](int32_t anc, uint32_t dpos, Qwen4ExpDFlash2::Draft16Output& out_d, const float* ru_ptr) {
                if (q4m->dflash2()->draft16_ready()) {
                    const bool allow_tree = greedy || q4m->dflash2()->tree16_ready();
                    if (greedy) q4m->dflash2()->draft16(anc, dpos, allow_tree, out_d);
                    else q4m->dflash2()->draft16(anc, dpos, allow_tree, out_d, float(sp.temperature), ru_ptr ? ru_ptr : fill_ru());
                } else {
                    Qwen4ExpDFlash2::DraftOutput dout;
                    q4m->dflash2()->draft(anc, dpos, dout);
                    out_d = Qwen4ExpDFlash2::Draft16Output{};
                    out_d.count = 8; out_d.has_eq11_q = false; out_d.root_alt_child = -1;
                    out_d.tokens[0] = anc; out_d.par[0] = -1; out_d.depth[0] = 0; out_d.rank[0] = 0;
                    for (uint32_t k = 0; k < 7; ++k) {
                        out_d.tokens[k + 1] = dout.draft_tokens[k];
                        out_d.par[k + 1] = int32_t(k);
                        out_d.depth[k + 1] = k + 1u;
                        out_d.rank[k + 1] = 0;
                    }
                }
            };

            if (!can_df2_a) st.adapt_use_df2 = false;
            else if (!can_mtp_a) st.adapt_use_df2 = true;

            Qwen4ExpDFlash2::Draft16Output d16;
            if (st.has_next_d16 && st.next_d16_pos == pos && st.next_d16_anchor == st.pending_tok) {
                d16 = st.next_d16;
                st.has_next_d16 = false;
            } else {
                st.has_next_d16 = false;
                if (try_suffix_draft(st.pending_tok, d16)) {
                    st.adapt_cur_was_suffix = true;
                    st.adapt_cur_was_df2 = st.adapt_use_df2;
                    if (can_mtp_a && !st.adapt_mtp_synced) {
                        q4m->direct()->mtp_ingest_kv_only(std::span<const int32_t>(&st.pending_tok, 1),
                                                          q4m->mtp_last_hc_addr(), pos - 1u);
                        st.adapt_mtp_synced = true;
                    }
                } else if (st.adapt_use_df2) {
                    st.adapt_cur_was_suffix = false;
                    st.adapt_cur_was_df2 = true;
                    run_df2_fallback(st.pending_tok, pos, d16, nullptr);
                    if (can_mtp_a && !st.adapt_mtp_synced) {
                        Qwen4MoeDirect::TopK64Part init_tk;
                        q4m->direct()->mtp_step(st.pending_tok, q4m->mtp_last_hc_addr(), pos - 1u,
                                                true, false, nullptr, &init_tk);
                        q4m->direct()->mtp_refine_df2_after_step0(st.pending_tok, pos, init_tk,
                                                                  greedy ? 0.0f : float(sp.temperature), d16, 3,
                                                                  fill_ru(), sp.top_k, float(sp.top_p));
                        st.adapt_mtp_synced = true;
                    }
                } else {
                    st.adapt_cur_was_suffix = false;
                    st.adapt_cur_was_df2 = false;
                    q4m->direct()->mtp_draft_tree_from_last(st.pending_tok, pos - 1u, greedy ? 0.0f : float(sp.temperature),
                                                            d16, mtp_tree_mode, fill_ru(), sp.top_k, sp.top_p);
                    st.adapt_mtp_synced = true;
                }
            }
            const bool rd_was_suffix = st.adapt_cur_was_suffix;
            const bool rd_was_df2    = st.adapt_cur_was_df2;

            const uint32_t V = (d16.count == 4u) ? 4u : ((d16.count == 8u) ? 8u : 16u);
            std::vector<std::array<int32_t, 3>> pos3d(V);
            const int64_t delta = q4m->mrope_delta();
            for (uint32_t k = 0; k < V; ++k) {
                const int32_t p = int32_t(int64_t(pos + d16.depth[k]) + delta);
                pos3d[k] = {p, p, p};
            }
            std::vector<int32_t> acc_path, acc_toks, emitted;
            acc_path.reserve(V); acc_toks.reserve(V); emitted.reserve(V);
            const size_t Voc = q4m->config().vocab;
            thread_local std::vector<float> q4m_lrow;
            if (greedy) {
                std::vector<int32_t> v_am;
                q4m->direct()->verify_block(V, std::span<const int32_t>(d16.tokens.data(), V), pos3d,
                                            std::span<const int32_t>(d16.par.data(), V), false, nullptr, &v_am);
                int32_t cur = 0;
                acc_path.push_back(0); acc_toks.push_back(d16.tokens[0]);
                while (true) {
                    const int32_t tok = v_am[size_t(cur)];
                    emitted.push_back(tok);
                    int32_t nxt = -1;
                    for (int32_t n = cur + 1; n < int32_t(V); ++n)
                        if (d16.par[size_t(n)] == cur && d16.rank[size_t(n)] < 100 && d16.tokens[size_t(n)] == tok) { nxt = n; break; }
                    if (nxt >= 0) { acc_path.push_back(nxt); acc_toks.push_back(tok); cur = nxt; }
                    else break;
                }
            } else if (sp.top_k > 0 && sp.top_k <= 64) {
                q4m->direct()->verify_block(V, std::span<const int32_t>(d16.tokens.data(), V), pos3d,
                                            std::span<const int32_t>(d16.par.data(), V), true, nullptr, nullptr, true);
                Qwen4MoeDirect::TopK64Part tk[16];
                q4m->direct()->download_v_topk64_all(V, tk);
                q4e_eq11_verify_tree_dist(d16, [&](int32_t cur) {
                    return build_target_dist_topk64(tk[size_t(cur)], Voc, sp, [&](float xsc) -> const float* {
                        if (q4m_lrow.size() != Voc) q4m_lrow.resize(Voc);
                        q4m->direct()->download_v_raw_logits_rescaled(uint32_t(cur), xsc, q4m_lrow.data());
                        return q4m_lrow.data();
                    });
                }, st.rng, acc_path, acc_toks, emitted, int32_t(V));
            } else {
                if (q4m_lrow.size() != Voc) q4m_lrow.resize(Voc);
                q4m->direct()->verify_block(V, std::span<const int32_t>(d16.tokens.data(), V), pos3d,
                                            std::span<const int32_t>(d16.par.data(), V), true, nullptr, nullptr, false);
                auto fetch_row = [&](int32_t cur) -> const float* {
                    q4m->direct()->download_v_logits_row(uint32_t(cur), q4m_lrow.data());
                    return q4m_lrow.data();
                };
                q4e_eq11_verify_tree(d16, fetch_row, Voc, sp, st.rng, acc_path, acc_toks, emitted, int32_t(V));
            }
            uint32_t m = 0;
            int32_t last_tok = emitted.back();
            bool keep = true;
            for (size_t i = 0; i < emitted.size(); ++i) {
                const int32_t tok_i = emitted[i];
                last_tok = tok_i;
                ++m;
                if (!q4m_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) { keep = false; break; }
            }
            st.history.insert(st.history.end(), acc_toks.begin(), acc_toks.begin() + long(m));

            // Update Smooth Hysteresis tok/s EMA router when BOTH DFlash2 & MTP Tree are active
            const double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rd0).count();
            if (rd_was_suffix) {
                if (m <= 2u) st.adapt_ng_cd = 4;
            } else {
                if (st.adapt_ng_cd > 0) --st.adapt_ng_cd;
                if (can_df2_a && can_mtp_a) {
                    const float rd_tps = 1000.0f * float(m) / float(std::max(v_ms + (rd_was_df2 ? 2.20 : 2.30), 2.0));
                    if (rd_was_df2) {
                        ++st.adapt_df2_rds;
                        const float a = (st.adapt_df2_rds <= 4) ? (1.0f / float(st.adapt_df2_rds)) : 0.14f;
                        st.adapt_ema_df2 = (st.adapt_df2_rds == 1) ? rd_tps : ((1.0f - a) * st.adapt_ema_df2 + a * rd_tps);
                        if (st.adapt_df2_rds >= 20) { st.adapt_in_probe = false; st.adapt_probe_iv = 32; }
                        const bool norm_exit = (st.adapt_df2_rds >= 16 && st.adapt_ema_df2 < st.adapt_ema_mtp * 0.90f);
                        if (norm_exit) {
                            st.adapt_use_df2 = false;
                            st.adapt_mtp_rds = 0;
                            st.adapt_mtp_hi = 0;
                            st.adapt_probe_iv = (st.adapt_in_probe && st.adapt_df2_rds <= 16)
                                                    ? std::min(st.adapt_probe_iv * 2, 96)
                                                    : 32;
                            st.adapt_probe_cd = st.adapt_probe_iv;
                            st.adapt_in_probe = false;
                        }
                    } else {
                        ++st.adapt_mtp_rds;
                        const float a = (st.adapt_mtp_rds <= 4) ? (1.0f / float(st.adapt_mtp_rds)) : 0.18f;
                        st.adapt_ema_mtp = (st.adapt_mtp_rds == 1) ? rd_tps : ((1.0f - a) * st.adapt_ema_mtp + a * rd_tps);
                        st.adapt_mtp_hi = (m >= 4u) ? (st.adapt_mtp_hi + 1) : 0;
                        if (--st.adapt_probe_cd <= 0 || st.adapt_mtp_hi >= 3) {
                            st.adapt_use_df2 = true;
                            st.adapt_df2_rds = 0;
                            st.adapt_mtp_hi = 0;
                            st.adapt_in_probe = true;
                            st.adapt_ema_df2 = st.adapt_ema_mtp;
                        }
                    }
                }
            }

            const size_t tok_left_after = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;
            const bool want_nd = keep &&
                                 (pos + m + 16u <= opt.max_model_len) &&
                                 (pos + m + 16u <= q4m->slot_capacity(s)) &&
                                 (tok_left_after >= 2);
            const bool suffix_hit = want_nd && try_suffix_draft(last_tok, st.next_d16);

            std::vector<int32_t> next_toks(m);
            for (uint32_t i = 0; i + 1u < m; ++i) next_toks[i] = acc_toks[i + 1u];
            next_toks[m - 1u] = last_tok;

            const uint64_t hc_stride = uint64_t(q4m->config().hc_hidden()) * 2ull;

            Qwen4MoeDirect::CommitNextDraft nd;
            Qwen4MoeDirect::TopK64Part step0_tk;
            std::array<float, 64> next_ru{};
            if (want_nd && !suffix_hit) {
                nd.next_anchor = last_tok;
                if (st.adapt_use_df2) {
                    if (q4m->dflash2()->draft16_ready()) {
                        nd.out = &st.next_d16;
                        if (can_mtp_a) {
                            nd.also_mtp_step0 = true;
                            nd.mtp_topk64 = true;
                            nd.mtp_tk_out = &step0_tk;
                        }
                        if (!greedy) {
                            nd.temp = float(sp.temperature);
                            std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                            for (float& u : next_ru) u = uf(st.rng);
                            nd.rand_u_64 = next_ru.data();
                        }
                    }
                } else {
                    nd.want_mtp_step0 = true;
                    nd.mtp_topk64 = true;
                    nd.mtp_tk_out = &step0_tk;
                }
            }
            const bool pass_nd = want_nd && !suffix_hit && (nd.out != nullptr || nd.want_mtp_step0);
            q4m->direct()->commit_verify(m, std::span<const int32_t>(acc_path.data(), m),
                                         std::span<const int32_t>(acc_toks.data(), m),
                                         pass_nd ? &nd : nullptr);

            if (want_nd) {
                if (suffix_hit) {
                    if (can_mtp_a) q4m->direct()->mtp_ingest_kv_only(next_toks, q4m->direct()->verify_hc_last_addr(), pos);
                    st.adapt_cur_was_suffix = true;
                    st.adapt_cur_was_df2 = st.adapt_use_df2;
                } else if (st.adapt_use_df2) {
                    if (!nd.done) run_df2_fallback(last_tok, pos + m, st.next_d16, greedy ? nullptr : next_ru.data());
                    if (can_mtp_a) {
                        if (!nd.mtp_done) {
                            const uint64_t last_hc = q4m->direct()->verify_hc_last_addr() + uint64_t(m - 1u) * hc_stride;
                            if (m > 1u) {
                                q4m->direct()->mtp_ingest_kv_only(std::span<const int32_t>(next_toks.data(), m - 1u),
                                                                  q4m->direct()->verify_hc_last_addr(), pos);
                            }
                            q4m->direct()->mtp_step(last_tok, last_hc, pos + m - 1u, true, false, nullptr, &step0_tk);
                        }
                        q4m->direct()->mtp_refine_df2_after_step0(last_tok, pos + m, step0_tk,
                                                                  greedy ? 0.0f : float(sp.temperature), st.next_d16, 3,
                                                                  fill_ru(), sp.top_k, float(sp.top_p));
                    }
                    st.adapt_cur_was_suffix = false;
                    st.adapt_cur_was_df2 = true;
                } else {
                    if (nd.mtp_done) {
                        q4m->direct()->mtp_build_tree_after_step0(last_tok, pos + m, step0_tk,
                                                                  greedy ? 0.0f : float(sp.temperature),
                                                                  st.next_d16, mtp_tree_mode, fill_ru(), sp.top_k, sp.top_p);
                    } else {
                        q4m->direct()->mtp_commit_and_draft_tree(m, std::span<const int32_t>(acc_path.data(), m),
                                                                 next_toks, pos, greedy ? 0.0f : float(sp.temperature),
                                                                 st.next_d16, mtp_tree_mode, fill_ru(), sp.top_k, sp.top_p);
                    }
                    st.adapt_cur_was_suffix = false;
                    st.adapt_cur_was_df2 = false;
                }
                st.has_next_d16 = true;
                st.next_d16_pos = pos + m;
                st.next_d16_anchor = last_tok;
                st.adapt_mtp_synced = can_mtp_a;
            } else {
                // Keep exact mtp_pos_ == pos_ - 1 & mtp_last_hc_ invariant for T=1 fallback / live prefix reuse / snapshot!
                if (can_mtp_a) q4m->direct()->mtp_sync_after_commit(m, next_toks, pos);
                st.has_next_d16 = false;
                st.adapt_mtp_synced = false;
            }
            st.pending_tok = last_tok;
            st.r.rounds++;
            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
            if (!keep || q4m->position() + 1 >= opt.max_model_len) q4m_finish_slot(s);
            return;
        }
        st.has_next_d16 = false;

        // Path B: Official Native 1-Layer QSA+MoE MTP (K in 1..5, V4/V8, 100% lossless T=0 & T>0)
        const uint32_t K = q4m_mtp_k;
        const uint32_t V_mtp = (K + 1u <= 4u) ? 4u : 8u;
        if (q4m_use_mtp && q4m->mtp_ready() && q4m->direct() && q4m->direct()->verify_ready() &&
            pos > 0 && pos + V_mtp <= opt.max_model_len && tok_left >= 2 && reserve_q4m_kv(s, pos + V_mtp)) {
            q4m->select_slot(s);
            const size_t Voc = q4m->config().vocab;
            thread_local std::vector<float> q4m_lrow;
            const bool greedy = sp.greedy();
            const bool use_tk64 = !greedy && (sp.top_k > 0 && sp.top_k <= 64);

            std::vector<std::vector<std::pair<int32_t, double>>> q_dists(K);
            auto make_mtp_sampler = [&](std::vector<std::vector<std::pair<int32_t, double>>>& qdst) {
                qdst.assign(K, {});
                return [&](uint32_t k, const Qwen4MoeDirect::TopK64Part& part) -> int32_t {
                    if (use_tk64) {
                        qdst[k] = build_target_dist_topk64(part, Voc, sp, [&](float xsc) -> const float* {
                            if (q4m_lrow.size() != Voc) q4m_lrow.resize(Voc);
                            q4m->direct()->download_mtp_raw_logits_rescaled(xsc, q4m_lrow.data());
                            return q4m_lrow.data();
                        });
                    } else {
                        if (q4m_lrow.size() != Voc) q4m_lrow.resize(Voc);
                        q4m->direct()->download_mtp_raw_logits_rescaled(part.row_xsc, q4m_lrow.data());
                        qdst[k] = build_target_dist(q4m_lrow.data(), Voc, sp);
                    }
                    return draw_dist(qdst[k], st.rng);
                };
            };

            Qwen4MoeDirect::MtpDraftOutput mout;
            if (st.has_next_mtp && st.next_mtp_pos == pos && st.next_mtp_anchor == st.pending_tok) {
                mout = std::move(st.next_mtp);
                q_dists = std::move(st.next_mtp_q);
                st.has_next_mtp = false;
            } else {
                st.has_next_mtp = false;
                auto smp = make_mtp_sampler(q_dists);
                q4m->direct()->mtp_draft_from_last(st.pending_tok, pos - 1u, K, !greedy, mout,
                                                   greedy ? std::function<int32_t(uint32_t, const Qwen4MoeDirect::TopK64Part&)>{} : smp);
            }

            std::vector<int32_t> blk(V_mtp, st.pending_tok);
            std::vector<std::array<int32_t, 3>> pos3d(V_mtp);
            const int64_t delta = q4m->mrope_delta();
            blk[0] = st.pending_tok;
            for (uint32_t k = 0; k < K; ++k) blk[k + 1] = mout.draft_tokens[k];
            for (uint32_t k = 0; k < V_mtp; ++k) {
                const int32_t p = int32_t(int64_t(pos + k) + delta);
                pos3d[k] = {p, p, p};
            }

            uint32_t j = 0;
            int32_t bonus = 0;
            if (greedy) {
                std::vector<int32_t> v_am;
                q4m->direct()->verify_block(V_mtp, blk, pos3d, {}, false, nullptr, &v_am, false, K + 1u);
                while (j < K && v_am[j] == blk[j + 1]) ++j;
                bonus = v_am[j];
            } else {
                q4m->direct()->verify_block(V_mtp, blk, pos3d, {}, true, nullptr, nullptr, use_tk64, K + 1u);
                Qwen4MoeDirect::TopK64Part tk[8];
                if (use_tk64) q4m->direct()->download_v_topk64_all(K + 1u, tk);
                auto row_dist = [&](uint32_t r) {
                    if (use_tk64) {
                        return build_target_dist_topk64(tk[r], Voc, sp, [&](float xsc) -> const float* {
                            if (q4m_lrow.size() != Voc) q4m_lrow.resize(Voc);
                            q4m->direct()->download_v_raw_logits_rescaled(r, xsc, q4m_lrow.data());
                            return q4m_lrow.data();
                        });
                    }
                    if (q4m_lrow.size() != Voc) q4m_lrow.resize(Voc);
                    q4m->direct()->download_v_logits_row(r, q4m_lrow.data());
                    return build_target_dist(q4m_lrow.data(), Voc, sp);
                };
                auto prob_of = [](const std::vector<std::pair<int32_t, double>>& d, int32_t id) -> double {
                    for (const auto& [t, pr] : d) if (t == id) return pr;
                    return 0.0;
                };
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                std::vector<std::pair<int32_t, double>> rej_p;
                while (j < K) {
                    auto pa = row_dist(j);
                    const int32_t dt = blk[j + 1];
                    const double pv = prob_of(pa, dt);
                    const double qv = prob_of(q_dists[j], dt);
                    const double alpha = (qv > 1e-12) ? std::min(1.0, pv / qv) : (pv > 0.0 ? 1.0 : 0.0);
                    if (u01(st.rng) < alpha) { ++j; }
                    else { rej_p = std::move(pa); break; }
                }
                if (j == K) {
                    bonus = draw_dist(row_dist(K), st.rng);
                } else {
                    std::vector<std::pair<int32_t, double>> res;
                    res.reserve(rej_p.size());
                    double tot = 0.0;
                    for (const auto& [t, pr] : rej_p) {
                        const double v = std::max(0.0, pr - prob_of(q_dists[j], t));
                        if (v > 0.0) { res.push_back({t, v}); tot += v; }
                    }
                    if (tot <= 1e-12) {
                        bonus = draw_dist(rej_p, st.rng);
                    } else {
                        for (auto& [t, v] : res) v /= tot;
                        bonus = draw_dist(res, st.rng);
                    }
                }
            }

            uint32_t m = 0;
            int32_t last_tok = bonus;
            bool keep = true;
            std::vector<int32_t> next_toks;
            next_toks.reserve(j + 1);
            for (uint32_t i = 0; i <= j; ++i) {
                const int32_t tok_i = (i < j) ? blk[i + 1] : bonus;
                next_toks.push_back(tok_i);
                last_tok = tok_i;
                ++m;
                if (!q4m_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) { keep = false; break; }
            }
            std::vector<int32_t> path(m);
            for (uint32_t i = 0; i < m; ++i) path[i] = int32_t(i);
            q4m->direct()->commit_verify(m, path, std::span<const int32_t>(blk.data(), m));

            const size_t tok_left_after = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;
            const bool cont_mtp = keep && (pos + m + V_mtp <= opt.max_model_len) && (tok_left_after >= 2);
            if (cont_mtp) {
                auto smp = make_mtp_sampler(st.next_mtp_q);
                q4m->direct()->mtp_commit_and_draft(m, path, next_toks, pos, K, !greedy, st.next_mtp,
                                                    greedy ? std::function<int32_t(uint32_t, const Qwen4MoeDirect::TopK64Part&)>{} : smp);
                st.has_next_mtp = true;
                st.next_mtp_pos = pos + m;
                st.next_mtp_anchor = last_tok;
            } else {
                // Keep exact mtp_pos_ == pos_ - 1 & mtp_last_hc_ invariant for T=1 fallback / live prefix reuse / snapshot!
                q4m->direct()->mtp_sync_after_commit(m, next_toks, pos);
                st.has_next_mtp = false;
            }
            st.history.insert(st.history.end(), blk.begin(), blk.begin() + long(m));
            st.pending_tok = last_tok;
            st.r.rounds++;
            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
            if (!keep || q4m->position() + 1 >= opt.max_model_len) q4m_finish_slot(s);
            return;
        }
        st.has_next_mtp = false;

        // Path C: T=1 Direct FP8 decode fallback
        if (!reserve_q4m_kv(s, pos + 1)) {
            q4m_finish_slot(s, "KV cache budget exceeded during decode", true);
            return;
        }
        q4m->select_slot(s);
        int32_t nt = 0;
        if (sp.greedy()) {
            nt = q4m->forward_argmax(std::span<const int32_t>(&st.pending_tok, 1));
        } else {
            const auto lg = q4m->forward(std::span<const int32_t>(&st.pending_tok, 1), true);
            nt = sample_logits(lg, sp, st.rng);
        }
        st.history.push_back(st.pending_tok);
        st.pending_tok = nt;
        st.r.rounds++;
        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
        if (!q4m_emit(s, nt) || q4m->position() + 1 >= opt.max_model_len) q4m_finish_slot(s);
    }

    void q4m_scheduler() {
        while (true) {
            std::vector<std::pair<uint32_t, std::shared_ptr<Job>>> starting;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&] {
                    if (has_pending_prefix_budget()) return true;
                    if (!queue.empty()) return true;
                    for (const auto& st : q4m_slots)
                        if (st.phase != Q4mSlot::Idle || st.snap_pending) return true;
                    return false;
                });
                uint64_t held = 0;
                for (uint32_t s = 0; s < q4m_slots.size(); ++s)
                    if (q4m_slots[s].phase != Q4mSlot::Idle) held += q4m->slot_kv(s);
                while (!queue.empty()) {
                    auto job = queue.front();
                    const uint64_t need = q4m_kv_estimate(*job);
                    if (held > 0 && held + need > kv_budget) break;
                    const uint64_t salt = ink_job_salt(*job);
                    const int s = pick_q4m_slot(*job, salt);
                    if (s < 0) break;
                    queue.pop_front();
                    q4m_slots[size_t(s)].phase = Q4mSlot::Prefill;
                    held += need;
                    starting.push_back({uint32_t(s), std::move(job)});
                }
            }
            apply_pending_prefix_budget();
            for (auto& [s, job] : starting) {
                try { q4m_begin_slot(s, std::move(job)); }
                catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] qwen4_moe slot %u begin: %s\n", s, e.what());
                    q4m_finish_slot(s, e.what(), true);
                }
            }
            std::vector<uint32_t> decoding, prefilling;
            for (uint32_t s = 0; s < q4m_slots.size(); ++s) {
                if (q4m_slots[s].phase == Q4mSlot::Decode) decoding.push_back(s);
                else if (q4m_slots[s].phase == Q4mSlot::Prefill) prefilling.push_back(s);
            }
            std::sort(decoding.begin(), decoding.end(), [&](uint32_t a, uint32_t b) {
                return q4m_slots[a].used < q4m_slots[b].used;
            });
            for (uint32_t s : decoding) {
                try { q4m_step_decode(s); }
                catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] qwen4_moe slot %u decode: %s\n", s, e.what());
                    q4m_finish_slot(s, e.what(), true);
                }
            }
            if (!prefilling.empty()) {
                const uint32_t s = prefilling.front();
                try { q4m_step_prefill(s, decoding.empty()); }
                catch (const std::exception& e) {
                    const std::string msg = e.what();
                    bool retried = false;
                    if (msg.find("synDeviceMalloc") != std::string::npos || msg.find("memory") != std::string::npos) {
                        bool freed = false;
                        while (evict_one_idle_q4m_slot(s)) freed = true;
                        if (freed) {
                            q4m->select_slot(s);
                            kv_used = q4m->kv_total();
                            std::fprintf(stderr, "[g2e] qwen4_moe slot %u prefill OOM (%s), evicted idle KV & retrying...\n", s, msg.c_str());
                            try { q4m_step_prefill(s, decoding.empty()); retried = true; }
                            catch (const std::exception& e2) {
                                std::fprintf(stderr, "[g2e] qwen4_moe slot %u prefill retry failed: %s\n", s, e2.what());
                                q4m_finish_slot(s, e2.what(), true);
                                retried = true;
                            }
                        }
                    }
                    if (!retried) {
                        std::fprintf(stderr, "[g2e] qwen4_moe slot %u prefill: %s\n", s, msg.c_str());
                        q4m_finish_slot(s, msg, true);
                    }
                }
            } else if (decoding.empty() && queued() == 0) {
                for (uint32_t s = 0; s < q4m_slots.size(); ++s) {
                    if (q4m_slots[s].phase == Q4mSlot::Idle && q4m_slots[s].snap_pending) {
                        q4m_flush_slot_snapshot(s, true);
                        break;
                    }
                }
            }
            uint32_t active = 0, ndec = 0, npf = 0;
            for (const auto& st : q4m_slots) {
                active += (st.phase != Q4mSlot::Idle);
                ndec += (st.phase == Q4mSlot::Decode);
                npf += (st.phase == Q4mSlot::Prefill);
            }
            slots_active = active;
            slots_decoding = ndec;
            slots_prefilling = npf;
            const uint64_t kvu = q4m->kv_total();
            if (kvu != kv_used.load(std::memory_order_relaxed) || !starting.empty() || active == 0) {
                kv_used = kvu;
                device_free_bytes = dev->info().free_bytes;
            }
        }
    }

    // ---- request decoding (vLLM semantics) ----------------------------------------------------------------------
    SamplingParams sampling(const ojson& req, uint32_t prompt_len) const {
        SamplingParams p;
        auto num = [&](const char* k, double dflt) {
            if (req.contains(k) && !req[k].is_null()) return req[k].get<double>();
            if (gen_defaults.contains(k)) return gen_defaults[k].get<double>();
            return dflt;
        };
        p.temperature = float(num("temperature", 1.0));
        p.top_p = float(num("top_p", 1.0));
        p.top_k = int(num("top_k", 0));
        if (p.top_k < 0) p.top_k = 0;  // vLLM: -1 disables
        p.min_p = float(num("min_p", 0.0));
        if (req.contains("seed") && !req["seed"].is_null()) p.seed = req["seed"].get<int64_t>();
        if (req.contains("stop_token_ids") && req["stop_token_ids"].is_array())
            for (auto& t : req["stop_token_ids"]) p.stop_token_ids.push_back(t.get<int32_t>());
        p.ignore_eos = req.value("ignore_eos", false);
        const uint32_t room = opt.max_model_len > prompt_len ? opt.max_model_len - prompt_len : 0;
        int64_t mt = -1;
        for (const char* k : {"max_completion_tokens", "max_tokens"})
            if (req.contains(k) && !req[k].is_null()) { mt = req[k].get<int64_t>(); break; }
        if (prompt_len >= opt.max_model_len)
            throw HttpError(400, "This model's maximum context length is " + std::to_string(opt.max_model_len) +
                                     " tokens. However, your request has " + std::to_string(prompt_len) +
                                     " input tokens. Please reduce the length of the input messages.");
        if (mt == -1) {
            p.max_tokens = room;
        } else {
            if (mt < 1) throw HttpError(400, "max_tokens must be at least 1, got " + std::to_string(mt) + ".");
            if (uint64_t(mt) > room)
                throw HttpError(400, "This model's maximum context length is " + std::to_string(opt.max_model_len) +
                                         " tokens. However, you requested " + std::to_string(prompt_len + mt) + " tokens (" +
                                         std::to_string(prompt_len) + " in the messages, " + std::to_string(mt) +
                                         " in the completion). Please reduce the length of the messages or completion.");
            p.max_tokens = uint32_t(mt);
        }
        return p;
    }

    // An image from a data URL (data:image/...;base64,...) -> processor patches.
    VisionImage load_image(const std::string& url) const {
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
        if (ink_vision) return preprocess_inkling_image(rgb.data(), w, h, ink_max_image_tokens, ink_vision->patch(), ink_vision->merge());
        return preprocess_image(rgb.data(), w, h, vision->min_pixels(), opt.max_image_pixels);
    }
    int32_t image_token() const { return ink_vision ? ink_vision->image_token() : vision->image_token(); }

    static std::vector<std::string> stop_strings(const ojson& req) {
        std::vector<std::string> s;
        if (req.contains("stop")) {
            if (req["stop"].is_string()) s.push_back(req["stop"]);
            else if (req["stop"].is_array()) for (auto& x : req["stop"]) s.push_back(x);
        }
        s.erase(std::remove(s.begin(), s.end(), std::string()), s.end());
        return s;
    }

    // Template variables from a chat request (assistant tool-call arguments become objects, as vLLM does).
    // `images` receives the image sources (URLs) in the order the template renders their placeholders.
    ojson chat_vars(const ojson& req, std::vector<std::string>* images = nullptr) const {
        if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].empty())
            throw HttpError(400, "messages must be a non-empty list");
        ojson msgs = ojson::array();
        for (auto m : req["messages"]) {
            if (m.contains("content") && m["content"].is_array()) {
                for (auto& part : m["content"]) {
                    const std::string type = part.value("type", "text");
                    if (type == "image_url" || type == "image") {
                        if (!vision && !ink_vision) throw HttpError(400, "this server was started without image input (--vision-pack)");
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
                        // OpenAI/Pydantic SDKs may serialize optional image/image_url fields as null on text parts;
                        // strip them so Jinja's `'image_url' in item` check never emits a spurious image placeholder!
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
        // OpenAI's reasoning_effort: the Inkling template takes it as is (none, minimal, low, medium, high, xhigh, max
        // or a number in [0, 0.99]); explicit chat_template_kwargs below win
        if (inkling && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
            auto e = req["reasoning_effort"];
            if (e.is_string()) {
                std::string x = e.get<std::string>();
                std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                if (x == "off") x = "none";
                e = x;
            }
            v["reasoning_effort"] = e;
        } else if ((q4e || q4m) && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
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
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object())
            for (auto& [k, val] : req["chat_template_kwargs"].items()) v[k] = val;
        return v;
    }

    // ---- one generation with stop strings, streaming decoded text ------------------------------------------
    struct TextResult {
        GenerationResult gen;
        std::string text;
        ojson stop_reason = nullptr;
        std::string finish;
    };
    // on_text(delta, tokens generated so far) returns false when the client is gone.
    // on_keepalive(), if provided, is invoked every 5s while waiting (e.g. during long 1M prefill) and returns false on disconnect.
    TextResult run(const std::vector<int32_t>& prompt, const SamplingParams& sp, const std::vector<std::string>& stops,
                   bool skip_special, bool include_stop, const std::function<bool(const std::string&, uint32_t)>& on_text,
                   const std::vector<VisionImage>& images = {},
                   const std::function<bool()>& on_keepalive = {}) {
        TextResult out;
        Detokenizer detok(*tok, skip_special);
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
        // the request goes to the scheduler (one engine thread, requests interleaved over the model slots); this
        // thread turns its tokens into text
        auto job = std::make_shared<Job>();
        job->prompt = prompt;
        job->sp = sp;
        job->images = images;
        submit(job);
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
        std::lock_guard slk(stats_mu);
        ++totals.requests;
        totals.prompt_tokens += out.gen.prompt_tokens;
        totals.cached_tokens += out.gen.reused_tokens;
        totals.cached_requests += out.gen.reused_tokens > 0;
        std::fprintf(stderr, "[g2e] prompt %u (cached %u, %.0f%%; all requests %.1f%%) %.0f ms | generated %zu in %.0f ms (%.1f tok/s) | rounds %u, %.2f tokens/round | %s\n",
                     out.gen.prompt_tokens, out.gen.reused_tokens,
                     out.gen.prompt_tokens ? 100.0 * out.gen.reused_tokens / out.gen.prompt_tokens : 0.0,
                     totals.prompt_tokens ? 100.0 * double(totals.cached_tokens) / double(totals.prompt_tokens) : 0.0,
                     out.gen.prompt_ms, out.gen.tokens.size(), out.gen.decode_ms,
                     tps, out.gen.rounds, out.gen.rounds ? double(out.gen.drafts_accepted + out.gen.rounds) / out.gen.rounds : 0.0,
                     out.finish.c_str());
        return out;
    }

    ojson usage(const TextResult& r) const {
        const uint32_t c = uint32_t(r.gen.tokens.size());
        return {{"prompt_tokens", r.gen.prompt_tokens}, {"total_tokens", r.gen.prompt_tokens + c}, {"completion_tokens", c},
                {"prompt_tokens_details", {{"cached_tokens", r.gen.reused_tokens}}}};
    }
    ojson timings(const TextResult& r) const {
        const uint32_t p_fresh = r.gen.prompt_tokens > r.gen.reused_tokens ? r.gen.prompt_tokens - r.gen.reused_tokens : 0u;
        const uint32_t c = uint32_t(r.gen.tokens.size());
        return {{"prompt_n", p_fresh}, {"cache_n", r.gen.reused_tokens}, {"prompt_ms", r.gen.prompt_ms},
                {"prompt_per_second", r.gen.prompt_ms > 0.0 ? double(p_fresh) / (r.gen.prompt_ms * 1e-3) : 0.0},
                {"predicted_n", c}, {"predicted_ms", r.gen.decode_ms},
                {"predicted_per_second", r.gen.decode_ms > 0.0 ? double(c) / (r.gen.decode_ms * 1e-3) : 0.0}};
    }
};

std::string sse(const ojson& j) { return "data: " + j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n"; }

// the output parser of the served model: Qwen3 (<think>, XML tool calls) or Inkling-2 (content blocks)
struct OutputParser {
    std::unique_ptr<Qwen3Parser> qwen;
    std::unique_ptr<InklingParser> ink;
    OutputParser(bool inkling, bool reasoning, bool thinking, const ojson& tools) {
        if (inkling) ink = std::make_unique<InklingParser>();
        else qwen = std::make_unique<Qwen3Parser>(reasoning, thinking, tools);
    }
    ParserDelta feed(const std::string& text, bool final) { return ink ? ink->feed(text, final) : qwen->feed(text, final); }
    int tool_calls_seen() const { return ink ? ink->tool_calls_seen() : qwen->tool_calls_seen(); }
};

}  // namespace

int main(int argc, char** argv) {
    Options opt;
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
    if (opt.model_dir.empty() || opt.target_pack.empty()) {
        std::fprintf(stderr, "usage: %s --model-dir DIR --target-pack T.g2w [--draft-pack D.g2w] ...\n", argv[0]);
        return 2;
    }
    opt.max_model_len = (opt.max_model_len + 127) / 128 * 128;
    if (opt.served_name.empty()) opt.served_name = opt.model_dir;
    setvbuf(stderr, nullptr, _IOLBF, 0);
    if (!std::getenv("G2E_NO_DIRECT_MME")) DirectRuntime::ensure_scal_config();
    Server S;
    S.opt = opt;
    try {
        {
            WeightPack probe(opt.target_pack);
            S.inkling = probe.header_json().find("\"inkling2_loop\"") != std::string::npos;
            S.qwen4_exp = probe.header_json().find("\"qwen4_exp\"") != std::string::npos;
            S.qwen4_moe = probe.header_json().find("\"qwen4_moe\"") != std::string::npos;
        }
        S.load();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[g2e] startup failed: %s\n", e.what());
        return 1;
    }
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
            j["slots"] = {{"total", (S.inkling || S.qwen4_exp || S.qwen4_moe) ? S.opt.slots : S.gens.size()}, {"active", S.slots_active.load()},
                          {"decoding", S.slots_decoding.load(std::memory_order_relaxed)},
                          {"prefilling", S.slots_prefilling.load(std::memory_order_relaxed)},
                          {"queued", S.queued()},
                          {"kv_used_gib", double(S.kv_used.load()) / (1ull << 30)},
                          {"kv_budget_gib", double(S.kv_budget) / (1ull << 30)}, {"kv_evictions", S.kv_evictions.load()}};
            if (S.inkling) {
                j["slots"]["kv_budget_tokens"] = S.ink_kv_budget_tokens;
                j["slots"]["device_free_gib"] = double(S.device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30);
                j["slots"]["device_total_gib"] = double(S.device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30);
                j["engine"] = S.ink->engine_summary();
                j["bf16_cache"] = {{"mode", S.ink_bf16_mode},
                                   {"cached_layers", S.ink_bf16_cached},
                                   {"total_layers", S.ink_bf16_total},
                                   {"staging", S.ink_bf16_staging},
                                   {"bytes_gib", double(S.ink_bf16_bytes) / double(1ull << 30)},
                                   {"kv_budget_gib", double(S.kv_budget) / double(1ull << 30)},
                                   {"kv_budget_tokens", S.ink_kv_budget_tokens},
                                   {"drafter_kv_reserve_gib", double(S.ink_dspark_kv_reserve) / double(1ull << 30)}};
            } else if (S.qwen4_exp) {
                j["slots"]["kv_budget_tokens"] = S.q4e_kv_budget_tokens;
                j["slots"]["device_free_gib"] = double(S.device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30);
                j["slots"]["device_total_gib"] = double(S.device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30);
                j["engine"] = S.q4e->engine_summary();
            } else if (S.qwen4_moe) {
                j["slots"]["kv_budget_tokens"] = S.q4m_kv_budget_tokens;
                j["slots"]["device_free_gib"] = double(S.device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30);
                j["slots"]["device_total_gib"] = double(S.device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30);
                j["engine"] = S.q4m->engine_summary();
            }
            j["live"] = {{"decode_tokens", S.live_decode_tokens.load(std::memory_order_relaxed)},
                         {"decode_rounds", S.live_decode_rounds.load(std::memory_order_relaxed)},
                         {"prefill_tokens", S.live_prefill_tokens.load(std::memory_order_relaxed)},
                         {"decoding_slots", S.slots_decoding.load(std::memory_order_relaxed)},
                         {"prefilling_slots", S.slots_prefilling.load(std::memory_order_relaxed)}};
            j["drafter"] = S.inkling ? (S.ink_drafter ? "DSpark" : "none")
                                     : S.qwen4_exp ? (S.q4e->dflash2_ready()
                                                          ? (S.q4e->dflash2()->tree16_ready() ? "DFlash2-0TrTree16" : "DFlash2-B8")
                                                          : "none")
                                     : S.qwen4_moe ? S.q4m_active_spec
                                     : (S.dspeed ? "DSpeed-R32" : (S.drafter ? "DSpine-b16" : "none"));
            if (S.prefix) {
                const auto& c = S.prefix_stats;
                j["prefix_cache"] = {{"host_gib", double(c.host_bytes) / (1ull << 30)},
                                     {"host_budget_gib", double(c.host_budget) / (1ull << 30)},
                                     {"disk_gib", double(c.disk_bytes) / (1ull << 30)}, {"spare_pinned_gib", double(c.spare_bytes) / (1ull << 30)},
                                     {"chunks", c.chunks}, {"snapshots", c.snapshots}, {"hits", c.hits},
                                     {"misses", c.misses}, {"restored_tokens", c.restored_tokens}};
            } else if (S.inkling || S.qwen4_exp || S.qwen4_moe) {
                j["prefix_cache"] = {{"host_gib", double(S.ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30)},
                                     {"host_budget_gib", double(S.ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30)},
                                     {"disk_gib", 0.0}, {"spare_pinned_gib", 0.0},
                                     {"chunks", 0}, {"snapshots", S.ink_snap_count.load(std::memory_order_relaxed)},
                                     {"hits", S.ink_snap_hits.load(std::memory_order_relaxed)},
                                     {"misses", S.ink_snap_misses.load(std::memory_order_relaxed)},
                                     {"restored_tokens", S.ink_snap_restored_tokens.load(std::memory_order_relaxed)}};
            }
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
            ojson out = {{"ok", true}, {"host_budget_gib", gb}};
            if (S.prefix) {
                std::lock_guard lock(S.stats_mu);
                const auto& c = S.prefix_stats;
                out["host_budget_gib"] = double(c.host_budget) / (1ull << 30);
                out["host_gib"] = double(c.host_bytes) / (1ull << 30);
                out["spare_pinned_gib"] = double(c.spare_bytes) / (1ull << 30);
                out["chunks"] = c.chunks;
                out["snapshots"] = c.snapshots;
            } else if (S.inkling || S.qwen4_exp || S.qwen4_moe) {
                out["host_budget_gib"] = double(S.ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30);
                out["host_gib"] = double(S.ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30);
                out["spare_pinned_gib"] = 0.0;
                out["chunks"] = 0;
                out["snapshots"] = S.ink_snap_count.load(std::memory_order_relaxed);
            }
            res.set_content(out.dump(), "application/json");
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
                   {"permission", ojson::array({perm})}};
        res.set_content(ojson({{"object", "list"}, {"data", ojson::array({m})}}).dump(), "application/json");
    });

    // ---- shared handler for both endpoints ----------------------------------------------------------------------
    auto handle = [&](const httplib::Request& hreq, httplib::Response& res, bool chat) {
        try {
            auto req = ojson::parse(hreq.body, nullptr, false);
            if (req.is_discarded() || !req.is_object()) throw HttpError(400, "the request body is not a JSON object");
            if (req.contains("n") && !req["n"].is_null() && req["n"].get<int>() != 1) throw HttpError(400, "only n=1 is supported");
            const bool reasoning = chat && (S.opt.reasoning_parser == "qwen3" || S.inkling);
            std::vector<int32_t> prompt;
            std::vector<VisionImage> images;
            ojson tools = nullptr;
            bool thinking = true;
            if (chat) {
                std::vector<std::string> urls;
                const auto vars = S.chat_vars(req, &urls);
                if (vars.contains("enable_thinking") && vars["enable_thinking"].is_boolean()) thinking = vars["enable_thinking"];
                const std::string tool_choice = req.contains("tool_choice") && req["tool_choice"].is_string() ? req["tool_choice"].get<std::string>() : "auto";
                if (vars.contains("tools") && tool_choice != "none") tools = vars["tools"];
                prompt = S.tok->encode(S.tpl->render(vars));
                if (!urls.empty()) {  // decode + preprocess, then one placeholder token per merged patch
                    for (const auto& u : urls) images.push_back(S.load_image(u));
                    std::vector<int32_t> expanded;
                    size_t k = 0;
                    for (int32_t t : prompt) {
                        if (t == S.image_token() && k < images.size())
                            expanded.insert(expanded.end(), images[k++].tokens(), t);
                        else
                            expanded.push_back(t);
                    }
                    if (k != images.size()) throw HttpError(400, "the chat template did not place every image");
                    prompt = std::move(expanded);
                }
            } else {
                if (!req.contains("prompt")) throw HttpError(400, "prompt is required");
                const auto& p = req["prompt"];
                if (p.is_string()) prompt = S.tok->encode(p.get<std::string>());
                else if (p.is_array() && !p.empty() && p[0].is_number_integer()) for (auto& t : p) prompt.push_back(t.get<int32_t>());
                else if (p.is_array() && p.size() == 1 && p[0].is_string()) prompt = S.tok->encode(p[0].get<std::string>());
                else throw HttpError(400, "prompt must be a string, a list with one string, or a list of token ids");
            }
            if (prompt.empty()) throw HttpError(400, "the prompt is empty");
            const auto sp = S.sampling(req, uint32_t(prompt.size()));
            const auto stops = Server::stop_strings(req);
            // Inkling chat: the parser needs the block markers (special tokens)
            const bool skip_special = (chat && S.inkling) ? false : req.value("skip_special_tokens", true);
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
                auto r = S.run(prompt, sp, stops, skip_special, include_stop, [](const std::string&, uint32_t) { return true; }, images);
                ojson choice = {{"index", 0}};
                std::string finish = r.finish == "abort" ? "stop" : r.finish;
                if (chat) {
                    OutputParser parser(S.inkling, reasoning, thinking, tools);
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
                resp["usage"] = S.usage(r);
                resp["timings"] = S.timings(r);
                resp["prompt_logprobs"] = nullptr;
                resp["prompt_token_ids"] = nullptr;
                resp["kv_transfer_params"] = nullptr;
                res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
                return;
            }
            // ---- streaming
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider("text/event-stream", [&S, prompt, sp, stops, skip_special, include_stop, include_usage, continuous_usage, id,
                                                                    created, model_name, chat, reasoning, thinking, tools, images](size_t, httplib::DataSink& sink) {
                const std::string obj = chat ? "chat.completion.chunk" : "text_completion";
                const uint32_t prompt_tokens = uint32_t(prompt.size());
                uint32_t done_tokens = 0;  // generated so far (continuous usage)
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
                OutputParser parser(S.inkling, reasoning, thinking, tools);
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
                auto r = S.run(prompt, sp, stops, skip_special, include_stop, [&](const std::string& text, uint32_t generated) {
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
                }, images, [&]() {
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
                                   {"usage", S.usage(r)}, {"timings", S.timings(r)}}));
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
                const auto vars = S.chat_vars(req, &urls);
                toks = S.tok->encode(S.tpl->render(vars));
                if (!urls.empty()) {
                    size_t extra = 0;
                    for (const auto& u : urls) {
                        const auto im = S.load_image(u);
                        if (im.tokens() > 1) extra += im.tokens() - 1;
                    }
                    ojson out = {{"count", toks.size() + extra}, {"max_model_len", opt.max_model_len}};
                    res.set_content(out.dump(), "application/json");
                    return;
                }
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
    const std::string q4m_banner = S.qwen4_moe ? (", Qwen4-35B-A3B-FP8 MoE (" + S.q4m_active_spec + ")") : "";
    std::fprintf(stderr, "[g2e] serving %s on %s:%d (max_model_len %u%s)\n", opt.served_name.c_str(), opt.host.c_str(), opt.port,
                 opt.max_model_len,
                 S.inkling ? ", Inkling-2 looped MoE"
                           : S.qwen4_exp ? (S.q4e->dflash2_ready() ? ", Qwen3.8-Flash-Next NVFP4 MoE + DFlash2-B8 speculative decoding"
                                                                   : ", Qwen3.8-Flash-Next NVFP4 MoE")
                           : S.qwen4_moe ? q4m_banner.c_str()
                           : S.dspeed ? ", DSpeed (MS32v1 + FGCB-Tree32) speculative decoding"
                                      : S.drafter ? ", DSpine speculative decoding" : "");
    if (!http.listen(opt.host, opt.port)) {
        std::fprintf(stderr, "[g2e] cannot listen on %s:%d\n", opt.host.c_str(), opt.port);
        return 1;
    }
    return 0;
}
