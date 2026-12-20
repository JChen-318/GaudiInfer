// Private Qwen4-35B-A3B Direct-SCAL (Native FP8 / BF16) server backend.
// Isolated module: zero cross-model includes from qwen4_moe / qwen35 / qwen4_exp / inkling2 / h3.
// Mounts the zero-Synapse Direct-SCAL engine (GDN-v3 Chunk-256 + QsaTileMax500k + Native FP8 Rolling-SRAM MoE
// + C=1..64 Dynamic 1M Paged-KV + DFlash2/MTP) directly behind GaudiInfer's shared C++ OpenAI HTTP frontend.
#include "common.hpp"

#include "qwen4_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace g2e::server {
namespace {

namespace qd = qwen4_direct;
namespace fs = std::filesystem;

static int resolve_module_id() {
    auto parse_first_int = [](const char* s, int& out) -> bool {
        if (!s || !*s) return false;
        char* end = nullptr;
        long v = std::strtol(s, &end, 10);
        if (end == s || v < 0 || v > 7) return false;
        out = static_cast<int>(v);
        return true;
    };
    int mid = 0;
    if (parse_first_int(std::getenv("G2E_Q4D_MODULE_ID"), mid)) return mid;
    if (parse_first_int(std::getenv("QWEN4_MODULE_ID"), mid)) return mid;
    if (parse_first_int(std::getenv("HABANA_VISIBLE_MODULES"), mid)) return mid;
    // Auto-detect single-card or first available Gaudi2 hardware module_id from sysfs!
    for (const char* sysfs_p : {
             "/sys/class/accel/accel0/device/module_id",
             "/sys/class/habanalabs/hl0/module_id",
             "/sys/class/habanalabs/hl0/device/module_id"}) {
        std::ifstream ifs(sysfs_p);
        std::string line;
        if (ifs && std::getline(ifs, line) && parse_first_int(line.c_str(), mid)) {
            return mid;
        }
    }
    return 0;
}

static bool probe_ep4w_is_fp8(const std::string& ep4w_path) {
    try {
        ep4_direct::Ep4wLoader probe(ep4w_path, /*sequential_hint=*/false);
        const auto* e = probe.find_entry("l0.moe.experts_gate_up");
        return e != nullptr && e->dtype == ep4_direct::DType::FP8_143;
    } catch (...) {
        return false;
    }
}

static std::string resolve_ple_manifest(const std::string& target_pack,
                                        const std::string& model_dir,
                                        bool is_fp8) {
    if (const char* e = std::getenv("G2E_Q4D_PLE_MANIFEST"); e && *e && fs::exists(e)) return e;
    if (const char* e = std::getenv("QWEN4_PLE_MANIFEST"); e && *e && fs::exists(e)) return e;
    const fs::path pdir = fs::path(target_pack).parent_path();
    const fs::path mdir = fs::path(model_dir);
    std::vector<fs::path> cands;
    if (is_fp8) {
        cands.push_back(pdir / "ple_mmap_manifest_fp8.json");
        cands.push_back(mdir / "ple_mmap_manifest_fp8.json");
    }
    cands.push_back(pdir / "ple_mmap_manifest.json");
    cands.push_back(mdir / "ple_mmap_manifest.json");
    if (!is_fp8) {
        cands.push_back(pdir / "ple_mmap_manifest_fp8.json");
        cands.push_back(mdir / "ple_mmap_manifest_fp8.json");
    }
    for (const auto& c : cands) {
        if (fs::is_regular_file(c)) return c.string();
    }
    return (pdir / (is_fp8 ? "ple_mmap_manifest_fp8.json" : "ple_mmap_manifest.json")).string();
}

static std::string resolve_df2_pack(const std::string& draft_pack,
                                    const std::string& target_pack) {
    if (!draft_pack.empty() && fs::is_regular_file(draft_pack)) return draft_pack;
    if (const char* e = std::getenv("G2E_Q4D_DF2_PACK"); e && *e && fs::is_regular_file(e)) return e;
    const fs::path pdir = fs::path(target_pack).parent_path();
    const fs::path cand = pdir / "qwen4_dflash2_bf16.ep4w";
    if (fs::is_regular_file(cand)) return cand.string();
    return {};
}

static qd::SamplingParams convert_sampling(const g2e::SamplingParams& in, uint64_t fallback_seed) noexcept {
    qd::SamplingParams out{};
    out.temperature        = in.greedy() ? 0.0f : in.temperature;
    out.top_p              = (in.top_p > 0.0f && in.top_p <= 1.0f) ? in.top_p : 1.0f;
    out.top_k              = (in.top_k > 0) ? in.top_k : 0;
    out.presence_penalty   = 0.0f;
    out.repetition_penalty = 1.0f;
    out.seed               = (in.seed >= 0) ? static_cast<uint64_t>(in.seed) : fallback_seed;
    return out;
}

class Qwen4DirectBackend final : public ServerBackend {
public:
    explicit Qwen4DirectBackend(Options opt_in) : ServerBackend(std::move(opt_in)) {}

    ~Qwen4DirectBackend() override {
        stop_flag_.store(true, std::memory_order_release);
        sched_cv.notify_all();
        if (sched_thread.joinable()) sched_thread.join();
        engine_.reset();
    }

    bool is_qwen4() const override { return true; }
    bool has_vision() const override { return false; }
    VisionImage preprocess_rgb(const uint8_t*, int, int) const override {
        throw HttpError(400, "qwen4_direct backend does not support image input; use qwen4_moe for Vision");
    }
    int32_t image_token() const override { return -1; }

    void load() override {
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
        for (const char* k : {"temperature", "top_p", "top_k", "min_p"}) {
            if (gc.contains(k)) gen_defaults[k] = gc[k];
        }
        eos = {248044, 248046};
        if (gc.contains("eos_token_id")) {
            eos.clear();
            if (gc["eos_token_id"].is_array()) {
                for (auto& e : gc["eos_token_id"]) eos.push_back(e.get<int32_t>());
            } else {
                eos.push_back(gc["eos_token_id"].get<int32_t>());
            }
        }

        const bool is_fp8 = probe_ep4w_is_fp8(opt.target_pack);
        const std::string ple_manifest = resolve_ple_manifest(opt.target_pack, opt.model_dir, is_fp8);
        const std::string df2_path = (opt.spec_mode == "off" || opt.spec_mode == "mtp")
            ? std::string{}
            : resolve_df2_pack(opt.draft_pack, opt.target_pack);

        qd::Qwen4EngineConfig ecfg{};
        ecfg.module_id = resolve_module_id();
        if (const char* sc = std::getenv("SCAL_CFG_FILE_PATH"); sc && *sc && fs::exists(sc)) {
            ecfg.scal_cfg = sc;
        } else if (const char* sc2 = std::getenv("SCAL_CONFIG_FILE_PATH"); sc2 && *sc2 && fs::exists(sc2)) {
            ecfg.scal_cfg = sc2;
        } else {
            ecfg.scal_cfg = qd::bf16_path("runtime/scal-gaudi2-direct.json");
        }

        ecfg.model_cfg.pack_path    = opt.target_pack;
        ecfg.model_cfg.ple_manifest = ple_manifest;
        ecfg.model_cfg.kv_cap       = std::clamp<uint32_t>((opt.max_model_len + 255u) / 256u * 256u, 4096u, 1048576u);
        ecfg.model_cfg.max_rope_pos = std::max<uint32_t>(ecfg.model_cfg.kv_cap, 1048576u);
        ecfg.model_cfg.max_verify_r = 8u;
        ecfg.model_cfg.verbose      = true;

        if (!df2_path.empty()) {
            ecfg.load_dflash2        = true;
            ecfg.df2_opts.ep4w_path  = df2_path;
        } else {
            ecfg.load_dflash2        = false;
        }

        // Speculative mode resolution
        if (opt.spec_mode == "off" || opt.spec_mode == "none") {
            ecfg.default_spec_mode = qd::SpecMode::NONE;
            ecfg.load_dflash2      = false;
        } else if (opt.spec_mode == "mtp") {
            ecfg.default_spec_mode = qd::SpecMode::MTP;
            ecfg.mtp_k             = std::clamp<uint32_t>(opt.mtp_k, 1u, 3u);
            ecfg.load_dflash2      = false;
        } else if (opt.spec_mode == "dflash2") {
            ecfg.default_spec_mode = ecfg.load_dflash2 ? qd::SpecMode::DFLASH2 : qd::SpecMode::NONE;
        } else {
            // auto: DFlash2 if pack available, else NONE (or MTP if single-slot requested explicitly)
            ecfg.default_spec_mode = ecfg.load_dflash2 ? qd::SpecMode::DFLASH2 : qd::SpecMode::NONE;
        }

        // Slot count & dynamic shared KV page budget
        uint32_t req_slots = opt.slots;
        if (const char* es = std::getenv("G2E_Q4D_MAX_SLOTS"); es && *es) {
            req_slots = static_cast<uint32_t>(std::strtoul(es, nullptr, 10));
        }
        if (ecfg.default_spec_mode == qd::SpecMode::MTP) {
            req_slots = 1u;  // MTP uses single-slot Qwen4SeqState
        }
        ecfg.max_slots   = std::clamp<uint32_t>(req_slots, 1u, qd::Qwen4PagedKvPool::kMaxSlotsLimit);
        ecfg.slot_kv_cap = ecfg.model_cfg.kv_cap;

        uint32_t kv_pages = is_fp8 ? 8192u : 3072u;
        if (const char* ep = std::getenv("G2E_Q4D_KV_PAGES"); ep && *ep) {
            kv_pages = static_cast<uint32_t>(std::strtoul(ep, nullptr, 10));
        } else if (const char* ep2 = std::getenv("QWEN4_KV_PAGES"); ep2 && *ep2) {
            kv_pages = static_cast<uint32_t>(std::strtoul(ep2, nullptr, 10));
        } else if (opt.kv_gib > 0.0) {
            // ~5.156 MiB per 256-token page across 10 QSA layers (K+V + indexer)
            const double est = (opt.kv_gib * double(1ull << 30)) / (5.15625 * double(1ull << 20));
            kv_pages = std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(est)), 256u, 10240u);
        }
        ecfg.kv_pages = kv_pages;

        if (const char* epc = std::getenv("G2E_PREFIX_CACHE_GB"); epc && *epc) {
            const double gb = std::max(0.0, std::atof(epc));
            ecfg.enable_prefix_cache    = (gb > 0.0);
            ecfg.prefix_cache_max_bytes = static_cast<uint64_t>(gb * double(1ull << 30));
        }
        ecfg.warm_buckets = (std::getenv("G2E_Q4D_NO_WARMUP") == nullptr);

        opt.max_model_len = ecfg.model_cfg.kv_cap;
        opt.slots         = ecfg.max_slots;

        std::fprintf(stderr,
                     "[g2e] qwen4_direct loading %s (%s) | module=%d | max_ctx=%u | slots=%u | kv_pages=%u (%u toks) | spec=%s | ple=%s\n",
                     opt.target_pack.c_str(),
                     is_fp8 ? "FP8_143" : "BF16",
                     ecfg.module_id,
                     ecfg.model_cfg.kv_cap,
                     ecfg.max_slots,
                     ecfg.kv_pages,
                     ecfg.kv_pages * qd::Qwen4PagedKvPool::kPageSize,
                     qd::spec_mode_name(ecfg.default_spec_mode),
                     ple_manifest.c_str());

        engine_ = std::make_unique<qd::Qwen4Engine>(ecfg);
        is_fp8_ = engine_->model().is_fp8_moe();
        active_spec_ = qd::spec_mode_name(engine_->default_spec_mode());
        if (engine_->is_multi_slot()) {
            kv_budget = static_cast<uint64_t>(engine_->kv_pages()) * 5373952ull;
        } else {
            kv_budget = static_cast<uint64_t>(engine_->kv_cap()) * 20992ull;
        }
        ink_snap_budget_live.store(ecfg.enable_prefix_cache ? ecfg.prefix_cache_max_bytes : 0ull,
                                   std::memory_order_relaxed);

        sched_thread = std::thread([this]() {
            if (engine_->is_multi_slot()) {
                run_multislot_loop();
            } else {
                run_single_slot_loop();
            }
        });
    }

    void fill_stats(ojson& j) override {
        const uint32_t total_pages = engine_ ? engine_->kv_pages() : 0u;
        const uint32_t free_pages  = (engine_ && engine_->is_multi_slot())
            ? engine_->paged_pool().num_free_pages()
            : 0u;
        const uint32_t used_pages  = (total_pages >= free_pages) ? (total_pages - free_pages) : 0u;
        j["slots"] = {
            {"total", opt.slots},
            {"active", slots_active.load(std::memory_order_relaxed)},
            {"decoding", slots_decoding.load(std::memory_order_relaxed)},
            {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
            {"queued", queued()},
            {"kv_used_gib", double(used_pages) * 5.125 / 1024.0},
            {"kv_budget_gib", double(kv_budget) / double(1ull << 30)},
            {"kv_evictions", kv_evictions.load(std::memory_order_relaxed)},
            {"kv_pages_total", total_pages},
            {"kv_pages_free", free_pages},
            {"kv_pool_tokens", engine_ ? engine_->kv_pool_tokens() : 0u},
        };
        j["engine"]  = is_fp8_ ? "qwen4_direct_fp8" : "qwen4_direct_bf16";
        j["drafter"] = active_spec_;
        j["prefix_cache"] = {
            {"host_gib", engine_ ? double(engine_->prefix_cache_bytes()) / double(1ull << 30) : 0.0},
            {"host_budget_gib", double(ink_snap_budget_live.load(std::memory_order_relaxed)) / double(1ull << 30)},
            {"disk_gib", 0.0},
            {"spare_pinned_gib", 0.0},
            {"chunks", 0},
            {"snapshots", engine_ ? engine_->prefix_cache_entries() : size_t(0)},
            {"hits", ink_snap_hits.load(std::memory_order_relaxed)},
            {"misses", ink_snap_misses.load(std::memory_order_relaxed)},
            {"restored_tokens", ink_snap_restored_tokens.load(std::memory_order_relaxed)},
        };
    }

    ojson prefix_budget_response(double requested_gb) override {
        ojson out = {{"ok", true}, {"host_budget_gib", requested_gb}};
        out["host_budget_gib"] = double(ink_snap_budget_live.load(std::memory_order_relaxed)) / double(1ull << 30);
        out["host_gib"] = engine_ ? double(engine_->prefix_cache_bytes()) / double(1ull << 30) : 0.0;
        out["spare_pinned_gib"] = 0.0;
        out["chunks"] = 0;
        out["snapshots"] = engine_ ? engine_->prefix_cache_entries() : size_t(0);
        return out;
    }

    std::string banner_suffix() const override {
        std::ostringstream oss;
        oss << ", Qwen4-35B-A3B Direct-SCAL " << (is_fp8_ ? "FP8" : "BF16")
            << " (" << active_spec_ << ", slots=" << opt.slots;
        if (engine_ && engine_->is_multi_slot()) {
            oss << ", paged_kv=" << engine_->kv_pool_tokens() << " tok";
        }
        oss << ")";
        return oss.str();
    }

private:
    std::unique_ptr<qd::Qwen4Engine> engine_;
    std::atomic<bool> stop_flag_{false};
    bool is_fp8_ = false;
    std::string active_spec_ = "none";
    std::atomic<uint64_t> seed_seq_{42ull};

    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
        if (engine_) {
            engine_->set_prefix_cache_enabled(req > 0ull);
            if (req == 0ull) engine_->clear_prefix_cache();
        }
        ink_snap_budget_live.store(req, std::memory_order_relaxed);
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
    }

    bool is_eos_token(int32_t t) const noexcept {
        return std::find(eos.begin(), eos.end(), t) != eos.end();
    }

    static bool is_extra_stop_token(const g2e::SamplingParams& sp, int32_t t) noexcept {
        return std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), t) != sp.stop_token_ids.end();
    }

    // -------------------------------------------------------------------------
    // Mode 1: Single-Slot Direct Loop (max_slots == 1, DFlash2 K=8 / MTP / Prefix Cache)
    // -------------------------------------------------------------------------
    void run_single_slot_loop() {
        while (!stop_flag_.load(std::memory_order_acquire)) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&]() {
                    return stop_flag_.load(std::memory_order_acquire) || !queue.empty() || has_pending_prefix_budget();
                });
                if (stop_flag_.load(std::memory_order_acquire)) break;
                if (!queue.empty()) {
                    job = std::move(queue.front());
                    queue.pop_front();
                }
            }
            apply_pending_prefix_budget();
            if (!job) continue;

            if (job->prompt.size() + 1u > opt.max_model_len) {
                std::lock_guard lk(job->mu);
                job->error = "prompt length exceeds max_model_len";
                job->done = true;
                job->cv.notify_all();
                continue;
            }

            slots_active.store(1u, std::memory_order_relaxed);
            slots_prefilling.store(1u, std::memory_order_relaxed);
            slots_decoding.store(0u, std::memory_order_relaxed);

            qd::GenerateOptions gopts{};
            gopts.max_tokens       = std::max<uint32_t>(1u, job->sp.max_tokens);
            gopts.spec_mode        = engine_->default_spec_mode();
            gopts.mtp_k            = engine_->cfg().mtp_k;
            gopts.sampling         = convert_sampling(job->sp, seed_seq_.fetch_add(1ull, std::memory_order_relaxed));
            gopts.use_prefix_cache = engine_->cfg().enable_prefix_cache;
            if (!job->sp.ignore_eos) {
                gopts.stop_ids.insert(gopts.stop_ids.end(), eos.begin(), eos.end());
            }
            gopts.stop_ids.insert(gopts.stop_ids.end(), job->sp.stop_token_ids.begin(), job->sp.stop_token_ids.end());

            GenerationResult res{};
            res.prompt_tokens = static_cast<uint32_t>(job->prompt.size());
            bool first_tok_seen = false;
            bool stopped_local  = false;
            std::vector<int32_t> out_tokens;

            auto on_tokens = [&](std::span<const int32_t> toks, uint32_t /*ver_r*/, float /*step_ms*/) {
                if (!first_tok_seen) {
                    first_tok_seen = true;
                    slots_prefilling.store(0u, std::memory_order_relaxed);
                    slots_decoding.store(1u, std::memory_order_relaxed);
                }
                if (toks.empty() || stopped_local) return;
                std::lock_guard lk(job->mu);
                for (int32_t t : toks) {
                    res.tokens.push_back(t);
                    job->tokens.push_back(t);
                    live_decode_tokens.fetch_add(1u, std::memory_order_relaxed);
                    if (!job->sp.ignore_eos && is_eos_token(t)) {
                        res.finish = "stop";
                        stopped_local = true;
                        break;
                    }
                    if (is_extra_stop_token(job->sp, t)) {
                        res.finish = "stop";
                        res.stop_token = t;
                        stopped_local = true;
                        break;
                    }
                    if (res.tokens.size() >= job->sp.max_tokens) {
                        res.finish = "length";
                        stopped_local = true;
                        break;
                    }
                }
                job->cv.notify_one();
            };

            auto should_cancel = [&]() -> bool {
                if (stop_flag_.load(std::memory_order_acquire) || stopped_local) return true;
                std::lock_guard lk(job->mu);
                return job->cancel;
            };

            std::string err_msg;
            try {
                const auto gst = engine_->generate(job->prompt, gopts, out_tokens, on_tokens, should_cancel);
                res.reused_tokens   = gst.cached_tokens;
                res.prompt_ms       = gst.ttft_ms;
                res.decode_ms       = gst.decode_ms;
                res.rounds          = gst.spec_steps;
                res.drafts_offered  = gst.spec_proposed;
                res.drafts_accepted = gst.spec_accepted;
                live_prefill_tokens.fetch_add(res.prompt_tokens > res.reused_tokens ? (res.prompt_tokens - res.reused_tokens) : 0u,
                                              std::memory_order_relaxed);
                live_decode_rounds.fetch_add(gst.spec_steps, std::memory_order_relaxed);
                if (res.reused_tokens > 0u) {
                    ink_snap_hits.fetch_add(1u, std::memory_order_relaxed);
                    ink_snap_restored_tokens.fetch_add(res.reused_tokens, std::memory_order_relaxed);
                } else {
                    ink_snap_misses.fetch_add(1u, std::memory_order_relaxed);
                }
                if (!stopped_local) {
                    if (gst.finish_reason == qd::FINISH_STOP) res.finish = "stop";
                    else if (gst.finish_reason == qd::FINISH_CANCELLED) res.finish = "abort";
                    else res.finish = "length";
                }
            } catch (const std::exception& e) {
                err_msg = e.what();
                res.finish = "abort";
            }

            slots_active.store(0u, std::memory_order_relaxed);
            slots_prefilling.store(0u, std::memory_order_relaxed);
            slots_decoding.store(0u, std::memory_order_relaxed);

            {
                std::lock_guard lk(job->mu);
                if (!err_msg.empty()) job->error = std::move(err_msg);
                job->gen  = std::move(res);
                job->done = true;
                job->cv.notify_all();
            }
        }
    }

    // -------------------------------------------------------------------------
    // Mode 2: Full C = 2..64 Dynamic 512K Paged-KV Continuous-Batching Loop
    // -------------------------------------------------------------------------
    struct WaitingJob {
        std::shared_ptr<Job> job;
        std::chrono::steady_clock::time_point t_enqueue;
    };

    struct ActiveSlot {
        bool active = false;
        uint32_t slot_id = 0u;
        std::shared_ptr<Job> job;
        qd::SpecMode spec_mode = qd::SpecMode::DFLASH2;
        qd::SamplingParams qsp{};
        bool fast_gpu_greedy = true;
        int32_t anchor = -1;

        bool df2_ctx_valid = false;
        bool has_pending_tap = false;
        uint32_t last_tap_b = 0u;
        uint32_t last_tap_k = 0u;
        int pending_tap_pos = 0;
        uint32_t pending_tap_n = 0u;

        // Phase 4A: token history (for 16-gram exact suffix draft) + deterministic DFlash2 confidence calibration
        std::vector<int32_t> hist_tokens;
        double acc_cal = 0.85;
        uint32_t suffix_cooldown = 0u;

        std::chrono::steady_clock::time_point t_enqueue{};
        std::chrono::steady_clock::time_point t_decode_start{};
        GenerationResult gen{};
        std::string error;
    };

    void run_multislot_loop() {
        constexpr uint32_t kMaxC = qd::Qwen4PagedKvPool::kMaxSlotsLimit;  // 64
        const uint32_t kMaxSlots = engine_->max_slots();
        auto& model = engine_->model();
        auto& pool  = engine_->paged_pool();
        auto* df2   = engine_->drafter();
        auto& rt    = engine_->runtime();

        const bool enable_coalesce = (std::getenv("QWEN4_NO_COALESCE") == nullptr);
        const bool allow_c64_k2 = []() {
            const char* e = std::getenv("QWEN4_C64_K2");
            if (!e || !*e) return true;
            return std::atoi(e) != 0;
        }();
        const uint32_t df2_max_b = allow_c64_k2 ? kMaxSlots : 32u;

        const bool allow_adaptive_k = (std::getenv("QWEN4_NO_ADAPTIVE_K") == nullptr);
        const bool allow_suffix_draft = (std::getenv("QWEN4_NO_SUFFIX_DRAFT") == nullptr);
        const uint32_t fixed_k_override = []() -> uint32_t {
            const char* e = std::getenv("QWEN4_FIXED_K");
            if (!e || !*e) return 0u;
            const int v = std::atoi(e);
            if (v == 2 || v == 4 || v == 6 || v == 8) return static_cast<uint32_t>(v);
            return 0u;
        }();
        auto try_suffix_draft = [](const std::vector<int32_t>& hist, uint32_t min_ngram, int32_t out_draft_7[7]) -> uint32_t {
            const size_t n = hist.size();
            if (n < size_t(min_ngram) + 4u) return 0u;
            constexpr size_t kMaxSearchBack = 32768u;
            const size_t lo_bound = (n > kMaxSearchBack) ? (n - kMaxSearchBack) : 0u;
            constexpr std::array<uint32_t, 2> kNgrams = {16u, 12u};
            for (uint32_t ng : kNgrams) {
                if (ng < min_ngram || n < size_t(ng) + 4u) continue;
                const int32_t last_tok = hist[n - 1u];
                const int32_t prev_tok = hist[n - 2u];
                // Need at least 3 following tokens after match end (match_end = i + 1 <= n - 3 => i <= n - 4)
                const size_t max_i = n - 4u;
                const size_t min_i = std::max<size_t>(lo_bound + ng - 1u, size_t(ng - 1u));
                if (max_i < min_i) continue;
                for (size_t i = max_i; i >= min_i; --i) {
                    if (hist[i] != last_tok || hist[i - 1u] != prev_tok) {
                        if (i == min_i) break;
                        continue;
                    }
                    bool ok = true;
                    for (uint32_t k = 2u; k < ng; ++k) {
                        if (hist[i - k] != hist[n - 1u - k]) { ok = false; break; }
                    }
                    if (ok) {
                        const size_t follow_beg = i + 1u;
                        const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(7u, n - follow_beg));
                        for (uint32_t j = 0u; j < avail; ++j) out_draft_7[j] = hist[follow_beg + j];
                        return avail;
                    }
                    if (i == min_i) break;
                }
            }
            return 0u;
        };
        auto est_round_ms = [](uint32_t k, int pos, bool fast_greedy) noexcept -> double {
            // Silicon-calibrated Phase 4B-2 round latency (drf 0.91ms + fused GDN/LM verify(K) + cmt 0.03ms)
            double base = (k == 2u) ? 7.5 : ((k == 4u) ? 8.6 : ((k == 6u) ? 9.5 : 10.5));
            if (pos + int(k) > 2048) {
                base = (k == 2u) ? 8.3 : ((k == 4u) ? 9.6 : ((k == 6u) ? 10.8 : 11.6));
                base += 0.004 * double(std::min(pos, 524288)) / 1024.0;
            }
            if (!fast_greedy) base += 0.02 * double(k);
            return base;
        };

        std::vector<ActiveSlot> streams(kMaxSlots);
        for (uint32_t s = 0u; s < kMaxSlots; ++s) streams[s].slot_id = s;
        std::vector<uint32_t> active_order;
        active_order.reserve(kMaxSlots);
        std::deque<WaitingJob> waiting;
        uint32_t hwm_active = 0u;

        std::vector<uint32_t> df_slots, none_slots, oom_slots;
        df_slots.reserve(kMaxSlots);
        none_slots.reserve(kMaxSlots);
        oom_slots.reserve(kMaxSlots);
        std::vector<int32_t> cand_tokens, ver_out, next_toks;
        cand_tokens.reserve(128u);
        ver_out.reserve(128u);
        next_toks.reserve(kMaxSlots);
        std::vector<uint32_t> commit_lens;
        commit_lens.reserve(kMaxSlots);
        std::array<int32_t, kMaxC> anchors_arr{};
        std::array<int, kMaxC> pos_arr{};
        std::array<int, kMaxC> ing_pos_arr{};
        std::array<uint32_t, kMaxC> acc_arr{};
        std::array<int32_t, kMaxC * 7u> drafts_flat{};
        std::array<std::array<qd::SparseDraftDist, 7>, kMaxC> sparse_dists{};
        std::array<std::array<int32_t, 8>, kMaxC> emitted_blk{};
        std::array<uint32_t, kMaxC> emitted_n{};
        std::array<int32_t, kMaxC> bonus_arr{};
        std::array<uint32_t, kMaxC> acc_cnt{};
        const std::vector<int32_t> empty_seen{};

        auto drain_incoming = [&](bool wait_if_idle) {
            std::unique_lock lk(sched_mu);
            if (wait_if_idle && queue.empty() && waiting.empty() && active_order.empty()) {
                sched_cv.wait(lk, [&]() {
                    return stop_flag_.load(std::memory_order_acquire) || !queue.empty() || has_pending_prefix_budget();
                });
            }
            const auto now = std::chrono::steady_clock::now();
            while (!queue.empty()) {
                waiting.push_back(WaitingJob{std::move(queue.front()), now});
                queue.pop_front();
            }
        };

        auto flush_all_pending_taps = [&]() {
            if (!df2) {
                for (uint32_t s : active_order) streams[s].has_pending_tap = false;
                return;
            }
            constexpr uint64_t kRowBytes = uint64_t(qd::DFlash2Dims::kTapCatH) * sizeof(uint16_t);
            std::vector<uint32_t> fl_slots;
            std::vector<uint64_t> fl_addrs;
            std::vector<int> fl_pos, fl_n;
            for (uint32_t s : active_order) {
                auto& st = streams[s];
                if (st.has_pending_tap && st.pending_tap_n > 0u) {
                    const uint64_t src = engine_->df2_verify_tap_addr() +
                                         uint64_t(st.last_tap_b * st.last_tap_k) * kRowBytes;
                    fl_slots.push_back(st.slot_id);
                    fl_addrs.push_back(src);
                    fl_pos.push_back(st.pending_tap_pos);
                    fl_n.push_back(static_cast<int>(st.pending_tap_n));
                    st.has_pending_tap = false;
                }
            }
            if (!fl_slots.empty()) {
                (void)df2->ingest_context_batch(static_cast<uint32_t>(fl_slots.size()),
                                                fl_slots.data(), fl_addrs.data(), fl_pos.data(), fl_n.data());
            }
        };

        auto finish_and_release = [&](uint32_t slot_id, bool remove_from_active) {
            auto& st = streams[slot_id];
            if (st.gen.tokens.size() > 1u) {
                st.gen.decode_ms = qd::engine_detail::elapsed_ms(st.t_decode_start);
            }
            engine_->release_paged_slot(slot_id);
            if (st.job) {
                std::lock_guard lk(st.job->mu);
                if (!st.error.empty()) st.job->error = std::move(st.error);
                st.job->gen  = std::move(st.gen);
                st.job->done = true;
                st.job->cv.notify_all();
                st.job.reset();
            }
            st.active          = false;
            st.df2_ctx_valid   = false;
            st.has_pending_tap = false;
            if (remove_from_active) {
                auto it = std::find(active_order.begin(), active_order.end(), slot_id);
                if (it != active_order.end()) active_order.erase(it);
            }
            slots_active.store(static_cast<uint32_t>(active_order.size()), std::memory_order_relaxed);
            slots_decoding.store(static_cast<uint32_t>(active_order.size()), std::memory_order_relaxed);
        };

        auto emit_tokens = [&](ActiveSlot& st, std::span<const int32_t> batch) -> bool {
            auto& job = *st.job;
            const auto& sp = job.sp;
            bool finished = false;
            bool cancelled = false;
            {
                std::lock_guard lk(job.mu);
                for (int32_t tk : batch) {
                    st.gen.tokens.push_back(tk);
                    st.hist_tokens.push_back(tk);
                    job.tokens.push_back(tk);
                    live_decode_tokens.fetch_add(1u, std::memory_order_relaxed);
                    if (!sp.ignore_eos && is_eos_token(tk)) {
                        st.gen.finish = "stop";
                        finished = true;
                        break;
                    }
                    if (is_extra_stop_token(sp, tk)) {
                        st.gen.finish = "stop";
                        st.gen.stop_token = tk;
                        finished = true;
                        break;
                    }
                    if (st.gen.tokens.size() >= sp.max_tokens) {
                        st.gen.finish = "length";
                        finished = true;
                        break;
                    }
                }
                cancelled = job.cancel;
                job.cv.notify_one();
            }
            if (!finished && cancelled) {
                st.gen.finish = "abort";
                finished = true;
            }
            return finished;
        };

        auto pages_needed_for = [](uint32_t prompt_len) noexcept -> uint32_t {
            const uint32_t want = (prompt_len + 256u + qd::Qwen4PagedKvPool::kPageSize - 1u) /
                                  qd::Qwen4PagedKvPool::kPageSize;
            return std::min<uint32_t>(want, qd::Qwen4PagedKvPool::kMaxPagesPerSlot);
        };

        auto pick_free_slot = [&](uint64_t reserved_mask) -> int {
            if (active_order.empty() && reserved_mask == 0ull && !streams[0].active) return 0;
            for (uint32_t s = 0u; s < kMaxSlots; ++s) {
                if (!streams[s].active && ((reserved_mask & (1ull << s)) == 0ull)) return static_cast<int>(s);
            }
            return -1;
        };

        auto init_slot = [&](uint32_t slot_id, WaitingJob& wj) -> ActiveSlot& {
            auto& st = streams[slot_id];
            st = ActiveSlot{};
            st.active          = true;
            st.slot_id         = slot_id;
            st.job             = std::move(wj.job);
            st.t_enqueue       = wj.t_enqueue;
            st.spec_mode       = engine_->has_dflash2() ? engine_->default_spec_mode() : qd::SpecMode::NONE;
            st.qsp             = convert_sampling(st.job->sp, seed_seq_.fetch_add(1ull, std::memory_order_relaxed));
            st.fast_gpu_greedy = st.qsp.is_greedy() && !st.qsp.has_penalties();
            st.gen.prompt_tokens = static_cast<uint32_t>(st.job->prompt.size());
            {
                constexpr size_t kMaxInitHist = 32768u;
                const auto& pr = st.job->prompt;
                const size_t off = (pr.size() > kMaxInitHist) ? (pr.size() - kMaxInitHist) : 0u;
                st.hist_tokens.assign(pr.begin() + static_cast<std::ptrdiff_t>(off), pr.end());
            }
            return st;
        };

        auto admit_waiting = [&]() {
            const uint32_t df2_win = engine_->df2_win_size();
            uint32_t admitted_this_tick = 0u;

            while (!waiting.empty() && !stop_flag_.load(std::memory_order_acquire)) {
                // Reject over-length or already-cancelled requests immediately
                {
                    auto& front_j = *waiting.front().job;
                    bool cancelled = false;
                    {
                        std::lock_guard lk(front_j.mu);
                        cancelled = front_j.cancel;
                    }
                    if (cancelled || front_j.prompt.size() + 1u > opt.max_model_len) {
                        auto wj = std::move(waiting.front());
                        waiting.pop_front();
                        std::lock_guard lk(wj.job->mu);
                        if (!cancelled) wj.job->error = "prompt length exceeds max_model_len";
                        wj.job->gen.prompt_tokens = static_cast<uint32_t>(wj.job->prompt.size());
                        wj.job->gen.finish = "abort";
                        wj.job->done = true;
                        wj.job->cv.notify_all();
                        continue;
                    }
                }

                const uint32_t free_pages_avail = pool.num_free_pages();
                if (pick_free_slot(0ull) < 0) break;

                const uint32_t front_len = static_cast<uint32_t>(waiting.front().job->prompt.size());
                const bool front_is_long = (front_len > df2_win);

                // Long prompt FIFO admission
                if (front_is_long) {
                    const uint32_t need_pg = pages_needed_for(front_len);
                    if (need_pg <= free_pages_avail) {
                        if (front_len > 4608u && !active_order.empty() && admitted_this_tick > 0u) break;
                        const int sl = pick_free_slot(0ull);
                        if (sl < 0) break;
                        auto wj = std::move(waiting.front());
                        waiting.pop_front();
                        const uint32_t slot_id = static_cast<uint32_t>(sl);
                        auto& st = init_slot(slot_id, wj);
                        const bool want_df2 = (st.spec_mode == qd::SpecMode::DFLASH2 && engine_->has_dflash2() &&
                                               (active_order.size() + 1u <= df2_max_b));
                        slots_prefilling.store(1u, std::memory_order_relaxed);
                        int32_t first_tok = -1;
                        double ing_ms = 0.0, smp_ms = 0.0;
                        const bool pf_prof = (std::getenv("QWEN4_PF_PROF") != nullptr) ||
                                             ((std::getenv("QWEN4_DYN_PROF") != nullptr) && (::access("/tmp/q4d_pf_prof", F_OK) == 0));
                        qd::Qwen4ProfileStats pf_st{};
                        if (pf_prof) model.set_profile(&pf_st);
                        try {
                            (void)engine_->prefill_paged_slot(slot_id, st.job->prompt, want_df2,
                                                              st.qsp, st.fast_gpu_greedy, empty_seen,
                                                              first_tok, ing_ms, smp_ms);
                        } catch (const std::exception& e) {
                            if (pf_prof) model.set_profile(nullptr);
                            slots_prefilling.store(0u, std::memory_order_relaxed);
                            st.error = e.what();
                            st.gen.finish = "abort";
                            finish_and_release(slot_id, false);
                            continue;
                        }
                        if (pf_prof) {
                            model.set_profile(nullptr);
                            std::fprintf(stderr,
                                "[PF_PROF len=%u] tot=%.2f | hp=%.2f(ep=%.2f h2d=%.2f) ple=%.2f gdn=%.2f(core=%.2f) "
                                "attn(pre=%.2f core=%.2f out=%.2f) moe(poll=%.2f cpu=%.2f wsh=%.2f wav=%.2f fin=%.2f) hd=%.2f ing=%.2f\n",
                                st.gen.prompt_tokens, pf_st.total_ms, pf_st.host_prep_ms, pf_st.host_embed_ple_ms, pf_st.host_h2d_embed_ms,
                                pf_st.ple_ms, pf_st.partA_gdn_ms, pf_st.gdn_core_ms, pf_st.attn_pre_ms, pf_st.attn_core_ms, pf_st.attn_out_ms,
                                pf_st.moe_poll_hist_ms, pf_st.moe_cpu_bin_patch_ms, pf_st.moe_wait_sh_ms, pf_st.moe_waves_ms, pf_st.moe_fin_ms,
                                pf_st.head_ms, ing_ms);
                            std::fflush(stderr);
                        }
                        slots_prefilling.store(0u, std::memory_order_relaxed);
                        live_prefill_tokens.fetch_add(st.gen.prompt_tokens, std::memory_order_relaxed);
                        st.gen.prompt_ms = qd::engine_detail::elapsed_ms(st.t_enqueue);
                        st.df2_ctx_valid = want_df2;
                        std::array<int32_t, 1> t1 = {first_tok};
                        if (emit_tokens(st, t1)) {
                            finish_and_release(slot_id, false);
                        } else {
                            st.anchor = first_tok;
                            st.t_decode_start = std::chrono::steady_clock::now();
                            active_order.push_back(slot_id);
                        }
                        admitted_this_tick++;
                        drain_incoming(false);
                        if (st.gen.prompt_tokens > 4608u && !active_order.empty()) break;
                        continue;
                    }
                }

                // Pack short/medium prompts into one prefill_batch (R_total <= 8192)
                std::vector<size_t> pack_widx;
                std::vector<uint32_t> pack_slots;
                uint64_t reserved_mask = 0ull;
                uint32_t sum_toks = 0u;
                uint32_t pages_rem = free_pages_avail;
                for (size_t i = 0; i < waiting.size(); ++i) {
                    const uint32_t plen = static_cast<uint32_t>(waiting[i].job->prompt.size());
                    if (plen > df2_win) continue;
                    const uint32_t need_pg = pages_needed_for(plen);
                    if (need_pg > pages_rem) continue;
                    if (sum_toks + plen > qd::Qwen4Engine::kDf2BatchPrefillTapCap) continue;
                    const int sl = pick_free_slot(reserved_mask);
                    if (sl < 0) break;
                    reserved_mask |= (1ull << sl);
                    pack_widx.push_back(i);
                    pack_slots.push_back(static_cast<uint32_t>(sl));
                    sum_toks += plen;
                    pages_rem -= need_pg;
                    if (pack_widx.size() >= kMaxSlots) break;
                }

                if (enable_coalesce && !pack_widx.empty() && active_order.size() >= 6u && !front_is_long) {
                    const uint32_t cur_B = static_cast<uint32_t>(active_order.size());
                    const uint32_t ref_C = std::max<uint32_t>(cur_B, hwm_active);
                    uint32_t target_pack = 2u;
                    double max_wait_ms   = 80.0;
                    if (ref_C >= 40u)      { target_pack = 12u; max_wait_ms = 260.0; }
                    else if (ref_C >= 20u) { target_pack = 6u;  max_wait_ms = 220.0; }
                    else if (ref_C >= 10u) { target_pack = 4u;  max_wait_ms = 180.0; }
                    const double oldest_ms = qd::engine_detail::elapsed_ms(waiting[pack_widx[0]].t_enqueue);
                    const bool full     = (pack_widx.size() >= target_pack) || (sum_toks >= (qd::Qwen4Engine::kDf2BatchPrefillTapCap * 3u) / 4u);
                    const bool expired  = (oldest_ms >= max_wait_ms);
                    const bool backfill = (hwm_active >= 8u && cur_B < (3u * hwm_active) / 4u);
                    const bool tight    = (pages_rem < 2u);
                    if (!full && !expired && !backfill && !tight) break;
                }

                if (pack_widx.empty()) break;

                const size_t N = pack_widx.size();
                std::vector<WaitingJob> chosen(N);
                for (size_t k = N; k-- > 0; ) {
                    chosen[k] = std::move(waiting[pack_widx[k]]);
                    waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(pack_widx[k]));
                }
                const bool projected_allow_df2 = (active_order.size() + N <= df2_max_b);
                slots_prefilling.store(static_cast<uint32_t>(N), std::memory_order_relaxed);

                if (N == 1u) {
                    const uint32_t slot_id = pack_slots[0];
                    auto& st = init_slot(slot_id, chosen[0]);
                    const bool want_df2 = (st.spec_mode == qd::SpecMode::DFLASH2 && engine_->has_dflash2() && projected_allow_df2);
                    int32_t first_tok = -1;
                    double ing_ms = 0.0, smp_ms = 0.0;
                    const bool pf_prof = (std::getenv("QWEN4_PF_PROF") != nullptr) ||
                                             ((std::getenv("QWEN4_DYN_PROF") != nullptr) && (::access("/tmp/q4d_pf_prof", F_OK) == 0));
                    qd::Qwen4ProfileStats pf_st{};
                    if (pf_prof) model.set_profile(&pf_st);
                    try {
                        (void)engine_->prefill_paged_slot(slot_id, st.job->prompt, want_df2,
                                                          st.qsp, st.fast_gpu_greedy, empty_seen,
                                                          first_tok, ing_ms, smp_ms);
                    } catch (const std::exception& e) {
                        if (pf_prof) model.set_profile(nullptr);
                        slots_prefilling.store(0u, std::memory_order_relaxed);
                        st.error = e.what();
                        st.gen.finish = "abort";
                        finish_and_release(slot_id, false);
                        continue;
                    }
                    if (pf_prof) {
                        model.set_profile(nullptr);
                        std::fprintf(stderr,
                            "[PF_PROF len=%u] tot=%.2f | hp=%.2f(ep=%.2f h2d=%.2f) ple=%.2f gdn=%.2f "
                            "attn(pre=%.2f core=%.2f out=%.2f) moe(poll=%.2f cpu=%.2f wsh=%.2f wav=%.2f fin=%.2f) hd=%.2f ing=%.2f\n",
                            st.gen.prompt_tokens, pf_st.total_ms, pf_st.host_prep_ms, pf_st.host_embed_ple_ms, pf_st.host_h2d_embed_ms,
                            pf_st.ple_ms, pf_st.gdn_core_ms, pf_st.attn_pre_ms, pf_st.attn_core_ms, pf_st.attn_out_ms,
                            pf_st.moe_poll_hist_ms, pf_st.moe_cpu_bin_patch_ms, pf_st.moe_wait_sh_ms, pf_st.moe_waves_ms, pf_st.moe_fin_ms,
                            pf_st.head_ms, ing_ms);
                        std::fflush(stderr);
                    }
                    slots_prefilling.store(0u, std::memory_order_relaxed);
                    live_prefill_tokens.fetch_add(st.gen.prompt_tokens, std::memory_order_relaxed);
                    st.gen.prompt_ms = qd::engine_detail::elapsed_ms(st.t_enqueue);
                    st.df2_ctx_valid = want_df2;
                    std::array<int32_t, 1> t1 = {first_tok};
                    if (emit_tokens(st, t1)) {
                        finish_and_release(slot_id, false);
                    } else {
                        st.anchor = first_tok;
                        st.t_decode_start = std::chrono::steady_clock::now();
                        active_order.push_back(slot_id);
                    }
                    admitted_this_tick++;
                } else {
                    std::vector<qd::Qwen4PrefillBatchItem> items(N);
                    std::vector<uint8_t> use_df2_flags(N, 0u);
                    std::vector<qd::SamplingParams> sps(N);
                    std::vector<uint8_t> fast_greedy_flags(N, 1u);
                    std::vector<std::vector<int32_t>> seen_lists(N);
                    for (size_t k = 0; k < N; ++k) {
                        const uint32_t slot_id = pack_slots[k];
                        auto& st = init_slot(slot_id, chosen[k]);
                        const bool want_df2 = (st.spec_mode == qd::SpecMode::DFLASH2 && engine_->has_dflash2() && projected_allow_df2);
                        items[k].slot_id     = slot_id;
                        items[k].prompt_ids  = st.job->prompt;
                        use_df2_flags[k]     = want_df2 ? 1u : 0u;
                        sps[k]               = st.qsp;
                        fast_greedy_flags[k] = st.fast_gpu_greedy ? 1u : 0u;
                    }
                    std::vector<int32_t> first_toks;
                    double ing_ms = 0.0, smp_ms = 0.0;
                    bool ok = true;
                    std::string berr;
                    try {
                        (void)engine_->prefill_paged_batch(items, use_df2_flags, sps, fast_greedy_flags,
                                                           seen_lists, first_toks, ing_ms, smp_ms);
                    } catch (const std::exception& e) {
                        ok = false;
                        berr = e.what();
                    }
                    slots_prefilling.store(0u, std::memory_order_relaxed);
                    if (!ok) {
                        for (size_t k = 0; k < N; ++k) {
                            streams[pack_slots[k]].error = berr;
                            streams[pack_slots[k]].gen.finish = "abort";
                            finish_and_release(pack_slots[k], false);
                        }
                        continue;
                    }
                    live_prefill_tokens.fetch_add(sum_toks, std::memory_order_relaxed);
                    for (size_t k = 0; k < N; ++k) {
                        const uint32_t slot_id = pack_slots[k];
                        auto& st = streams[slot_id];
                        st.gen.prompt_ms = qd::engine_detail::elapsed_ms(st.t_enqueue);
                        st.df2_ctx_valid = (use_df2_flags[k] != 0u);
                        std::array<int32_t, 1> t1 = {first_toks[k]};
                        if (emit_tokens(st, t1)) {
                            finish_and_release(slot_id, false);
                        } else {
                            st.anchor = first_toks[k];
                            st.t_decode_start = std::chrono::steady_clock::now();
                            active_order.push_back(slot_id);
                        }
                    }
                    admitted_this_tick += static_cast<uint32_t>(N);
                }

                hwm_active = std::max<uint32_t>(hwm_active, static_cast<uint32_t>(active_order.size()));
                slots_active.store(static_cast<uint32_t>(active_order.size()), std::memory_order_relaxed);
                slots_decoding.store(static_cast<uint32_t>(active_order.size()), std::memory_order_relaxed);
                drain_incoming(false);
            }
        };

        auto run_decode_tick = [&]() {
            if (active_order.empty()) return;

            // Check client cancellations before launching next decode step
            std::vector<uint32_t> cancelled_slots;
            for (uint32_t s : active_order) {
                std::lock_guard lk(streams[s].job->mu);
                if (streams[s].job->cancel) cancelled_slots.push_back(s);
            }
            if (!cancelled_slots.empty()) {
                for (uint32_t s : cancelled_slots) streams[s].has_pending_tap = false;
                flush_all_pending_taps();
                for (uint32_t s : cancelled_slots) {
                    streams[s].gen.finish = "abort";
                    finish_and_release(s, true);
                }
                if (active_order.empty()) return;
            }

            const bool force_k1 = (active_order.size() > df2_max_b);
            df_slots.clear();
            none_slots.clear();
            oom_slots.clear();
            for (uint32_t s : active_order) {
                const auto& st = streams[s];
                const auto& psl = pool.slots[s];
                const bool want_df2 = (!force_k1 && st.spec_mode == qd::SpecMode::DFLASH2 && st.df2_ctx_valid && engine_->has_dflash2());
                const uint32_t need_k = want_df2
                    ? ((active_order.size() == 1u) ? ((s == 0u) ? 8u : 6u) : ((active_order.size() <= 32u) ? 4u : 2u))
                    : 1u;
                if (want_df2 && (psl.seq_len + need_k <= psl.kv_cap) &&
                    model.ensure_slot_pages(pool, s, psl.seq_len + need_k)) {
                    df_slots.push_back(s);
                } else if ((psl.seq_len + 1u <= psl.kv_cap) &&
                           model.ensure_slot_pages(pool, s, psl.seq_len + 1u)) {
                    none_slots.push_back(s);
                } else {
                    oom_slots.push_back(s);
                }
            }
            if (!oom_slots.empty()) {
                for (uint32_t s : oom_slots) streams[s].has_pending_tap = false;
                flush_all_pending_taps();
                for (uint32_t s : oom_slots) {
                    streams[s].gen.finish = "length";
                    finish_and_release(s, true);
                }
                if (df_slots.empty() && none_slots.empty()) return;
            }

            std::vector<uint32_t> finished_slots;
            finished_slots.reserve(kMaxSlots);

            // 1. Non-speculative K=1 slots
            if (!none_slots.empty()) {
                if (!df_slots.empty()) flush_all_pending_taps();
                else for (uint32_t s : none_slots) streams[s].has_pending_tap = false;
                engine_->disable_dflash_hook();
                const uint32_t Bn = static_cast<uint32_t>(none_slots.size());
                cand_tokens.resize(Bn);
                bool any_non_greedy = false;
                for (uint32_t b = 0u; b < Bn; ++b) {
                    auto& st = streams[none_slots[b]];
                    st.df2_ctx_valid   = false;
                    st.has_pending_tap = false;
                    cand_tokens[b] = st.anchor;
                    if (!st.fast_gpu_greedy) any_non_greedy = true;
                }
                model.decode_batch(pool, none_slots, cand_tokens, next_toks);
                if (any_non_greedy) {
                    rt.download_pinned_sync(engine_->logits_hbm(), engine_->host_logits_bf16(),
                                            uint64_t(Bn) * qd::Qwen4Dims::kVocab * sizeof(uint16_t));
                    const uint16_t* base = engine_->host_logits_bf16().as<uint16_t>();
                    for (uint32_t b = 0u; b < Bn; ++b) {
                        auto& st = streams[none_slots[b]];
                        if (!st.fast_gpu_greedy) {
                            std::span<const uint16_t> lspan(base + size_t(b) * qd::Qwen4Dims::kVocab, qd::Qwen4Dims::kVocab);
                            next_toks[b] = qd::sample_logits_bf16(lspan, st.qsp, pool.slots[none_slots[b]].seq_len, empty_seen);
                        }
                    }
                }
                live_decode_rounds.fetch_add(1u, std::memory_order_relaxed);
                for (uint32_t b = 0u; b < Bn; ++b) {
                    auto& st = streams[none_slots[b]];
                    st.gen.rounds++;
                    std::array<int32_t, 1> t1 = {next_toks[b]};
                    if (emit_tokens(st, t1)) finished_slots.push_back(none_slots[b]);
                    else st.anchor = next_toks[b];
                }
            }

            // 2. Adaptive DFlash2 + 16-gram Suffix speculative step (B=1 Slot0: dynamic K in {2,4,6,8}; B>1: 4/2)
            if (!df_slots.empty()) {
                const uint32_t B = static_cast<uint32_t>(df_slots.size());
                const bool single_slot0_k8 = (B == 1u && df_slots[0] == 0u);
                uint32_t K = single_slot0_k8 ? 8u : ((B == 1u) ? 6u : ((B <= 32u) ? 4u : 2u));
                uint32_t D = K - 1u;

                bool any_pending = false;
                uint32_t tap_stride = 0u;
                bool aligned = true;
                for (uint32_t b = 0u; b < B; ++b) {
                    const auto& st = streams[df_slots[b]];
                    if (st.has_pending_tap) {
                        any_pending = true;
                        if (st.last_tap_b != b) aligned = false;
                        if (tap_stride == 0u) tap_stride = st.last_tap_k;
                        else if (st.last_tap_k != tap_stride) aligned = false;
                    }
                }
                if (any_pending && !aligned) {
                    flush_all_pending_taps();
                    any_pending = false;
                }

                bool any_non_greedy = false;
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t s = df_slots[b];
                    const auto& st = streams[s];
                    anchors_arr[b] = st.anchor;
                    pos_arr[b]     = static_cast<int>(pool.slots[s].seq_len);
                    if (st.has_pending_tap) {
                        ing_pos_arr[b] = st.pending_tap_pos;
                        acc_arr[b]     = st.pending_tap_n;
                    } else {
                        ing_pos_arr[b] = pos_arr[b];
                        acc_arr[b]     = 0u;
                    }
                    if (!st.fast_gpu_greedy) any_non_greedy = true;
                }

                const bool tick_prof = (std::getenv("QWEN4_TICK_PROF") != nullptr);
                const auto t_tk0 = tick_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                bool used_suffix = false;
                double pred_acc_raw = 0.0;
                if (single_slot0_k8) {
                    auto& st0 = streams[0];
                    uint32_t suf_len = 0u;
                    if (allow_suffix_draft && fixed_k_override == 0u && st0.suffix_cooldown == 0u) {
                        const uint32_t min_ng = 12u;
                        suf_len = try_suffix_draft(st0.hist_tokens, min_ng, drafts_flat.data());
                    }
                    if (suf_len >= 3u) {
                        used_suffix = true;
                        K = (suf_len >= 7u) ? 8u : ((suf_len >= 5u) ? 6u : 4u);
                        D = K - 1u;
                        if (any_pending) {
                            df2->ingest_context(engine_->df2_verify_tap_addr(), st0.pending_tap_pos,
                                                int(st0.pending_tap_n));
                        }
                        if (!st0.fast_gpu_greedy) {
                            const double one = 1.0;
                            for (uint32_t j = 0u; j < D; ++j) {
                                const int32_t tk = drafts_flat[j];
                                sparse_dists[0][j] = qd::SparseDraftDist::from_top_m(
                                    std::span<const int32_t>(&tk, 1u),
                                    std::span<const double>(&one, 1u), tk, false);
                            }
                        }
                    } else {
                        if (st0.suffix_cooldown > 0u) --st0.suffix_cooldown;
                        if (any_pending) {
                            df2->ingest_and_draft(engine_->df2_verify_tap_addr(), st0.pending_tap_pos,
                                                  int(st0.pending_tap_n), st0.anchor, drafts_flat.data(),
                                                  0.0f, 1.0f, nullptr, nullptr);
                        } else {
                            df2->draft_block(st0.anchor, pos_arr[0], drafts_flat.data(), 0.0f, 1.0f, nullptr, nullptr);
                        }
                        if (!st0.fast_gpu_greedy) {
                            engine_->df2_sample_sparse_block_from(
                                st0.anchor, 7u, df2->host_top16_vals(), df2->host_top16_idx(), df2->host_z_proj(),
                                st0.qsp, uint64_t(pos_arr[0]) + 1ull, empty_seen,
                                drafts_flat.data(), sparse_dists[0].data());
                        }
                        if (fixed_k_override != 0u) {
                            K = fixed_k_override;
                            D = K - 1u;
                        } else if (allow_adaptive_k) {
                            std::array<double, 7> p_raw{};
                            const float* conf7 = df2->last_draft_conf();
                            for (uint32_t e = 0u; e < 7u; ++e) {
                                p_raw[e] = st0.fast_gpu_greedy
                                    ? std::clamp(double(conf7[e]), 0.0, 1.0)
                                    : std::clamp(sparse_dists[0][e].sampled_prob, 0.0, 1.0);
                            }
                            // Choose K in {2, 4, 6, 8} maximizing E[tokens](K) / T_est(K, pos)
                            uint32_t best_k = 8u;
                            double best_tps = -1.0;
                            constexpr std::array<uint32_t, 4> kCands = {2u, 4u, 6u, 8u};
                            for (uint32_t kc : kCands) {
                                double e_tok = 1.0;
                                double prod = 1.0;
                                for (uint32_t e = 0u; e + 1u < kc; ++e) {
                                    prod *= std::clamp(st0.acc_cal * p_raw[e], 0.0, 0.99);
                                    e_tok += prod;
                                }
                                const double tps_est = e_tok / est_round_ms(kc, pos_arr[0], st0.fast_gpu_greedy);
                                if (tps_est > best_tps) {
                                    best_tps = tps_est;
                                    best_k   = kc;
                                }
                            }
                            K = best_k;
                            D = K - 1u;
                            double prod_raw = 1.0;
                            pred_acc_raw = 0.0;
                            for (uint32_t e = 0u; e < D; ++e) {
                                prod_raw *= p_raw[e];
                                pred_acc_raw += prod_raw;
                            }
                        }
                    }
                } else if (!any_non_greedy) {
                    if (any_pending) {
                        df2->ingest_and_draft_batch(B, df_slots.data(), engine_->df2_verify_tap_addr(), tap_stride,
                                                    ing_pos_arr.data(), acc_arr.data(), anchors_arr.data(), K,
                                                    drafts_flat.data(), nullptr, nullptr, nullptr, nullptr);
                    } else {
                        df2->draft_batch(B, df_slots.data(), anchors_arr.data(), pos_arr.data(), K,
                                         drafts_flat.data(), nullptr, nullptr, nullptr, nullptr);
                    }
                } else {
                    const uint32_t max_nb = (K == 2u) ? qd::DFlash2Dims::kMaxNativeB_K2
                                          : ((K == 4u) ? qd::DFlash2Dims::kMaxNativeB_K4 : qd::DFlash2Dims::kMaxNativeB_K6);
                    const uint64_t tap_slot_bytes = uint64_t(tap_stride) * qd::DFlash2Dims::kTapCatH * sizeof(uint16_t);
                    for (uint32_t off = 0u; off < B; off += max_nb) {
                        const uint32_t cb = std::min<uint32_t>(max_nb, B - off);
                        if (any_pending) {
                            df2->ingest_and_draft_batch(cb, df_slots.data() + off,
                                                        engine_->df2_verify_tap_addr() + uint64_t(off) * tap_slot_bytes,
                                                        tap_stride, ing_pos_arr.data() + off, acc_arr.data() + off,
                                                        anchors_arr.data() + off, K,
                                                        drafts_flat.data() + size_t(off) * D,
                                                        nullptr, nullptr, nullptr, nullptr);
                        } else {
                            df2->draft_batch(cb, df_slots.data() + off, anchors_arr.data() + off,
                                             pos_arr.data() + off, K, drafts_flat.data() + size_t(off) * D,
                                             nullptr, nullptr, nullptr, nullptr);
                        }
                        for (uint32_t lb = 0u; lb < cb; ++lb) {
                            const uint32_t b = off + lb;
                            const auto& st = streams[df_slots[b]];
                            if (!st.fast_gpu_greedy) {
                                engine_->df2_sample_sparse_block_from(
                                    st.anchor, D,
                                    df2->host_batch_top16_vals() + size_t(lb * D) * qd::DFlash2Dims::kSelTopK,
                                    df2->host_batch_top16_idx()  + size_t(lb * D) * qd::DFlash2Dims::kSelTopK,
                                    df2->host_batch_z_proj()     + size_t(lb * D) * qd::DFlash2Dims::kSelRank,
                                    st.qsp, uint64_t(pos_arr[b]) + 1ull, empty_seen,
                                    drafts_flat.data() + size_t(b * D), sparse_dists[b].data());
                            }
                        }
                    }
                }

                cand_tokens.resize(size_t(B) * K);
                for (uint32_t b = 0u; b < B; ++b) {
                    cand_tokens[size_t(b) * K] = anchors_arr[b];
                    for (uint32_t j = 0u; j < D; ++j) {
                        cand_tokens[size_t(b) * K + 1u + j] = drafts_flat[size_t(b) * D + j];
                    }
                }
                qd::Qwen4DFlashHook ver_hook{};
                ver_hook.enabled         = true;
                ver_hook.row_major_10240 = true;
                ver_hook.tap_dev_addr    = engine_->df2_verify_tap_addr();
                ver_hook.tap_max_tokens  = B * K;
                model.set_dflash_hook(ver_hook);
                const double drf_ms = tick_prof ? qd::engine_detail::elapsed_ms(t_tk0) : 0.0;
                const auto t_ver0 = tick_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const uint32_t total_rows = B * K;
                bool any_pen = false;
                for (uint32_t b = 0u; b < B; ++b) {
                    if (streams[df_slots[b]].qsp.has_penalties()) { any_pen = true; break; }
                }
                if (!any_non_greedy) {
                    model.set_verify_head_mode(qd::Qwen4VerifyHeadMode::GreedyFused);
                } else if (total_rows <= 12u && !any_pen) {
                    std::array<float, 16> h_inv_t{};
                    std::array<int32_t, 16> h_dtok{};
                    for (uint32_t b = 0u; b < B; ++b) {
                        const auto& st = streams[df_slots[b]];
                        const float inv_t = st.fast_gpu_greedy ? 1.0f : (1.0f / std::max(st.qsp.temperature, 1.0e-6f));
                        for (uint32_t k = 0u; k < K; ++k) {
                            h_inv_t[b * K + k] = inv_t;
                            h_dtok[b * K + k]  = (k < D) ? drafts_flat[size_t(b) * D + k] : -1;
                        }
                    }
                    model.set_verify_head_mode(qd::Qwen4VerifyHeadMode::Top64Cert,
                                               std::span<const float>(h_inv_t.data(), total_rows),
                                               std::span<const int32_t>(h_dtok.data(), total_rows));
                } else {
                    model.set_verify_head_mode(qd::Qwen4VerifyHeadMode::FullLogitsHbm);
                }
                model.verify_batch(pool, df_slots, K, cand_tokens, ver_out, /*save_rollback=*/true);
                const double ver_ms = tick_prof ? qd::engine_detail::elapsed_ms(t_ver0) : 0.0;
                engine_->disable_dflash_hook();

                bool downloaded_full_logits = false;
                auto ensure_full_logits_downloaded = [&]() {
                    if (downloaded_full_logits) return;
                    if (model.last_verify_top64_ready()) {
                        model.materialize_verify_logits_hbm();
                    }
                    rt.download_pinned_sync(engine_->logits_hbm(), engine_->host_logits_bf16(),
                                            uint64_t(B) * K * qd::Qwen4Dims::kVocab * sizeof(uint16_t));
                    downloaded_full_logits = true;
                };
                if (any_non_greedy && !model.last_verify_top64_ready()) {
                    ensure_full_logits_downloaded();
                }

                commit_lens.resize(B);
                std::array<qd::Top64RowCert, 8> t64_rows{};
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t s = df_slots[b];
                    auto& st = streams[s];
                    uint32_t acc = 0u;
                    int32_t bonus = -1;
                    uint32_t n_emit = 0u;
                    if (st.fast_gpu_greedy) {
                        for (uint32_t j = 0u; j < D; ++j) {
                            const int32_t d_tok = drafts_flat[size_t(b) * D + j];
                            if (ver_out[size_t(b) * K + j] == d_tok) {
                                emitted_blk[b][n_emit++] = d_tok;
                                ++acc;
                            } else {
                                break;
                            }
                        }
                        bonus = ver_out[size_t(b) * K + acc];
                        emitted_blk[b][n_emit++] = bonus;
                    } else {
                        qd::BlockVerifyResult vres{};
                        bool cert_ok = false;
                        if (model.last_verify_top64_ready() && K <= 8u) {
                            bool all_rows = true;
                            for (uint32_t k = 0u; k < K; ++k) {
                                if (!model.get_verify_top64_row(b * K + k, t64_rows[k])) { all_rows = false; break; }
                            }
                            if (all_rows) {
                                cert_ok = qd::verify_speculative_block_top64(
                                    std::span<const qd::Top64RowCert>(t64_rows.data(), K),
                                    qd::Qwen4Dims::kVocab,
                                    std::span<const int32_t>(drafts_flat.data() + size_t(b) * D, D),
                                    st.qsp, uint64_t(pos_arr[b]) + 1ull, empty_seen,
                                    std::span<const qd::SparseDraftDist>(sparse_dists[b].data(), D),
                                    vres);
                            }
                        }
                        if (!cert_ok) {
                            ensure_full_logits_downloaded();
                            const uint16_t* slot_logits = engine_->host_logits_bf16().as<uint16_t>() +
                                                          size_t(b) * K * qd::Qwen4Dims::kVocab;
                            vres = qd::verify_speculative_block_bf16(
                                slot_logits, K, qd::Qwen4Dims::kVocab,
                                std::span<const int32_t>(drafts_flat.data() + size_t(b) * D, D),
                                st.qsp, uint64_t(pos_arr[b]) + 1ull, empty_seen,
                                std::span<const qd::SparseDraftDist>(sparse_dists[b].data(), D));
                        }
                        acc = static_cast<uint32_t>(vres.n_accepted);
                        bonus = vres.bonus_token;
                        for (int32_t tk : vres.emitted_tokens) emitted_blk[b][n_emit++] = tk;
                    }
                    acc_cnt[b]     = acc;
                    bonus_arr[b]   = bonus;
                    emitted_n[b]   = n_emit;
                    commit_lens[b] = 1u + acc;
                }

                const auto t_cmt0 = tick_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                model.commit_verify_batch(pool, df_slots, commit_lens);
                const double cmt_ms = tick_prof ? qd::engine_detail::elapsed_ms(t_cmt0) : 0.0;
                if (tick_prof) {
                    const double tot_ms = qd::engine_detail::elapsed_ms(t_tk0);
                    std::fprintf(stderr,
                        "[TICK_PROF B=%u K=%u pos=%d acc=%u suf=%d] tot=%.2f | drf=%.2f ver=%.2f cmt=%.2f\n",
                        B, K, pos_arr[0], acc_cnt[0], int(used_suffix), tot_ms, drf_ms, ver_ms, cmt_ms);
                    std::fflush(stderr);
                }
                if (single_slot0_k8) {
                    auto& st0 = streams[0];
                    if (used_suffix) {
                        if (acc_cnt[0] == 0u) st0.suffix_cooldown = 2u;
                    } else if (allow_adaptive_k && fixed_k_override == 0u && pred_acc_raw >= 0.35) {
                        const double ratio = std::clamp(double(acc_cnt[0]) / pred_acc_raw, 0.35, 1.15);
                        st0.acc_cal = std::clamp(0.85 * st0.acc_cal + 0.15 * ratio, 0.45, 1.05);
                    }
                }
                live_decode_rounds.fetch_add(1u, std::memory_order_relaxed);

                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t s = df_slots[b];
                    auto& st = streams[s];
                    st.gen.rounds++;
                    st.gen.drafts_offered  += D;
                    st.gen.drafts_accepted += acc_cnt[b];
                    st.has_pending_tap      = true;
                    st.last_tap_b           = b;
                    st.last_tap_k           = K;
                    st.pending_tap_pos      = pos_arr[b];
                    st.pending_tap_n        = commit_lens[b];
                    st.anchor               = bonus_arr[b];
                    if (emit_tokens(st, std::span<const int32_t>(emitted_blk[b].data(), emitted_n[b]))) {
                        finished_slots.push_back(s);
                    }
                }
            }

            if (!finished_slots.empty()) {
                for (uint32_t s : finished_slots) streams[s].has_pending_tap = false;
                flush_all_pending_taps();
                for (uint32_t s : finished_slots) finish_and_release(s, true);
            }
            if (active_order.empty()) hwm_active = 0u;
        };

        while (!stop_flag_.load(std::memory_order_acquire)) {
            drain_incoming(/*wait_if_idle=*/true);
            if (stop_flag_.load(std::memory_order_acquire)) break;
            try {
                apply_pending_prefix_budget();
                admit_waiting();
                run_decode_tick();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[g2e] qwen4_direct multislot tick ERROR: %s\n", e.what());
                std::fflush(stderr);
                for (uint32_t s : std::vector<uint32_t>(active_order)) {
                    streams[s].has_pending_tap = false;
                    streams[s].gen.finish = "error";
                    finish_and_release(s, false);
                }
            }
        }

        // Graceful drain on shutdown
        for (uint32_t s : std::vector<uint32_t>(active_order)) {
            streams[s].gen.finish = "abort";
            finish_and_release(s, true);
        }
        while (!waiting.empty()) {
            auto wj = std::move(waiting.front());
            waiting.pop_front();
            std::lock_guard lk(wj.job->mu);
            wj.job->gen.finish = "abort";
            wj.job->done = true;
            wj.job->cv.notify_all();
        }
    }
};

}  // namespace

std::unique_ptr<ServerBackend> make_qwen4_direct_backend(Options opt) {
    return std::make_unique<Qwen4DirectBackend>(std::move(opt));
}

}  // namespace g2e::server
