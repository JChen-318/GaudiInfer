// Qwen4-35B-A3B-FP8 (Qwen4Moe) server backend (256E FP8 MoE + Rolling-SRAM QSA + Hybrid-4/8 + MTP + DFlash2).
// Isolated module: zero includes or symbols from Qwen3.5 / Qwen4-Exp / Inkling-2 / H3.
#include "common.hpp"
#include "dflash2_verify.hpp"

#include "g2e/qwen4_dflash2.hpp"
#include "g2e/qwen4_moe.hpp"
#include "g2e/qwen4_moe_direct.hpp"
#include "g2e/vision.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace g2e::server {
namespace {

class Qwen4MoeBackend final : public ServerBackend {
public:
    explicit Qwen4MoeBackend(Options opt_in) : ServerBackend(std::move(opt_in)) {}

    void load() override { load_q4m(); }
    bool is_qwen4() const override { return true; }
    bool has_vision() const override { return vision != nullptr; }
    VisionImage preprocess_rgb(const uint8_t* rgb, int w, int h) const override {
        return preprocess_image(rgb, w, h, vision->min_pixels(), opt.max_image_pixels);
    }
    int32_t image_token() const override { return vision->image_token(); }

    void fill_stats(ojson& j) override {
        j["slots"] = {{"total", opt.slots}, {"active", slots_active.load()},
                      {"decoding", slots_decoding.load(std::memory_order_relaxed)},
                      {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
                      {"queued", queued()},
                      {"kv_used_gib", double(kv_used.load()) / (1ull << 30)},
                      {"kv_budget_gib", double(kv_budget) / (1ull << 30)},
                      {"kv_evictions", kv_evictions.load()},
                      {"kv_budget_tokens", q4m_kv_budget_tokens},
                      {"device_free_gib", double(device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)},
                      {"device_total_gib", double(device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)}};
        j["engine"] = q4m->engine_summary();
        j["drafter"] = q4m_active_spec;
        j["prefix_cache"] = {{"host_gib", double(ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30)},
                             {"host_budget_gib", double(ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30)},
                             {"disk_gib", 0.0}, {"spare_pinned_gib", 0.0},
                             {"chunks", 0}, {"snapshots", ink_snap_count.load(std::memory_order_relaxed)},
                             {"hits", ink_snap_hits.load(std::memory_order_relaxed)},
                             {"misses", ink_snap_misses.load(std::memory_order_relaxed)},
                             {"restored_tokens", ink_snap_restored_tokens.load(std::memory_order_relaxed)}};
    }

    ojson prefix_budget_response(double requested_gb) override {
        ojson out = {{"ok", true}, {"host_budget_gib", requested_gb}};
        out["host_budget_gib"] = double(ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30);
        out["host_gib"] = double(ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30);
        out["spare_pinned_gib"] = 0.0;
        out["chunks"] = 0;
        out["snapshots"] = ink_snap_count.load(std::memory_order_relaxed);
        return out;
    }

    std::string banner_suffix() const override {
        return ", Qwen4-35B-A3B-FP8 MoE (" + q4m_active_spec + ")";
    }

private:
    int32_t im_start = -1;
    std::unique_ptr<Vision> vision;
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
        bool adapt_use_df2 = true;
        bool adapt_pure_df2 = false;
        bool adapt_cur_was_suffix = false;
        bool adapt_cur_was_df2 = true;
        bool adapt_mtp_synced = false;
        float adapt_ema_df2 = 300.0f;
        float adapt_ema_mtp = 265.0f;
        double adapt_last_post_ms = 1.25;
        int adapt_df2_rds = 0, adapt_mtp_rds = 0, adapt_df2_lo = 0;
        int adapt_probe_iv = 64, adapt_probe_cd = 64, adapt_mtp_hi = 0, adapt_ng_cd = 0;
        bool adapt_in_probe = false;
        std::unordered_map<uint64_t, uint32_t> adapt_ng16;
        size_t adapt_ng_indexed = 0;
        void reset_adapt(bool init_use_df2) {
            adapt_use_df2 = init_use_df2;
            adapt_pure_df2 = false;
            adapt_cur_was_suffix = false;
            adapt_cur_was_df2 = init_use_df2;
            adapt_mtp_synced = false;
            adapt_ema_df2 = 300.0f;
            adapt_ema_mtp = 265.0f;
            adapt_last_post_ms = 1.25;
            adapt_df2_rds = 0;
            adapt_mtp_rds = 0;
            adapt_df2_lo = 0;
            adapt_probe_iv = 64;
            adapt_probe_cd = 64;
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

    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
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
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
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
            if (q4m_use_mtp && q4m->direct()->verify_ready(6u)) {
                const uint32_t p6 = q4m->position();
                std::array<std::array<int32_t, 3>, 6> pos6{};
                for (int k = 0; k < 6; ++k) pos6[size_t(k)] = {int32_t(p6 + k), int32_t(p6 + k), int32_t(p6 + k)};
                std::vector<int32_t> am6;
                q4m->direct()->verify_block(6u, std::span<const int32_t>(blk.data(), 6u), pos6, {}, false, nullptr, &am6);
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
        // Warm ALL standard prefill buckets (128..8192 + cap-independent 16K sparse ext_sel) at startup so the very
        // first 512..1M request avoids ~450 ms cold Synapse recipe loading!
        {
            const uint32_t max_wb = (q4m->direct() && q4m->direct()->prefill_ready())
                                        ? std::min<uint32_t>(q4m->direct()->prefill_max_t(), opt.max_model_len)
                                        : 128u;
            std::vector<int32_t> blk;
            blk.reserve(std::min<uint32_t>(std::max<uint32_t>(max_wb * 2u, 128u), opt.max_model_len));
            for (uint32_t wb : {128u, 512u, 1024u, 2048u, 4096u, 8192u}) {
                if (wb > max_wb) break;
                // Match real prompt+template capacity rounding (e.g. 4096+tpl -> 8192, 8192+tpl -> 16384)
                const uint32_t wcap = std::min<uint32_t>(opt.max_model_len,
                    (wb >= 8192u) ? 16384u : ((wb >= 4096u) ? 8192u : 4096u));
                if (q4m->slot_capacity(0) < wcap) q4m->set_capacity(wcap);
                blk.assign(wb, ids.back());
                for (size_t i = 0; i < std::min<size_t>(ids.size(), wb); ++i) blk[i] = ids[i];
                q4m->reset();
                q4m->forward(std::span<const int32_t>(blk.data(), wb), true);
            }
            if (max_wb >= 8192u && opt.max_model_len >= 16384u) {
                // Warm the single cap-independent ext_sel sparse QSA post recipe (used across 16K..1M!)
                blk.assign(8192u, ids.back());
                for (size_t i = 0; i < std::min<size_t>(ids.size(), 8192u); ++i) blk[i] = ids[i];
                if (q4m->slot_capacity(0) < 16384u) q4m->set_capacity(16384u);
                q4m->reset();
                q4m->forward(std::span<const int32_t>(blk.data(), 8192u), false, false);
                q4m->forward(std::span<const int32_t>(blk.data(), 8192u), true, false);
            }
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
        const uint64_t salt = job_image_salt(*st.job);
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
            const int mtp_tree_mode = -2;  // Dynamic MTP Smart-4/6/8 at both T=0 and T>0!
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

            const uint32_t tv = d16.count;
            const uint32_t V = (tv <= 4u) ? 4u : ((tv <= 6u) ? 6u : ((tv <= 8u) ? 8u : 16u));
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
                                            std::span<const int32_t>(d16.par.data(), V), false, nullptr, &v_am, false, tv);
                if (q4m->dflash2_ready() && pos > 2048u) q4m->dflash2()->vc_set_topb_valid(s, true);
                int32_t cur = 0;
                acc_path.push_back(0); acc_toks.push_back(d16.tokens[0]);
                while (true) {
                    const int32_t tok = v_am[size_t(cur)];
                    emitted.push_back(tok);
                    int32_t nxt = -1;
                    for (int32_t n = cur + 1; n < int32_t(tv); ++n)
                        if (d16.par[size_t(n)] == cur && d16.rank[size_t(n)] < 100 && d16.tokens[size_t(n)] == tok) { nxt = n; break; }
                    if (nxt >= 0) { acc_path.push_back(nxt); acc_toks.push_back(tok); cur = nxt; }
                    else break;
                }
            } else if (sp.top_k > 0 && sp.top_k <= 64) {
                q4m->direct()->verify_block(V, std::span<const int32_t>(d16.tokens.data(), V), pos3d,
                                            std::span<const int32_t>(d16.par.data(), V), true, nullptr, nullptr, true, tv);
                if (q4m->dflash2_ready() && pos > 2048u) q4m->dflash2()->vc_set_topb_valid(s, true);
                Qwen4MoeDirect::TopK64Part tk[16];
                q4m->direct()->download_v_topk64_all(V, tk);
                q4e_eq11_verify_tree_dist(d16, [&](int32_t cur) {
                    return build_target_dist_topk64(tk[size_t(cur)], Voc, sp, [&](float xsc) -> const float* {
                        if (q4m_lrow.size() != Voc) q4m_lrow.resize(Voc);
                        q4m->direct()->download_v_raw_logits_rescaled(uint32_t(cur), xsc, q4m_lrow.data());
                        return q4m_lrow.data();
                    });
                }, st.rng, acc_path, acc_toks, emitted, int32_t(tv));
            } else {
                if (q4m_lrow.size() != Voc) q4m_lrow.resize(Voc);
                q4m->direct()->verify_block(V, std::span<const int32_t>(d16.tokens.data(), V), pos3d,
                                            std::span<const int32_t>(d16.par.data(), V), true, nullptr, nullptr, false, tv);
                if (q4m->dflash2_ready() && pos > 2048u) q4m->dflash2()->vc_set_topb_valid(s, true);
                auto fetch_row = [&](int32_t cur) -> const float* {
                    q4m->direct()->download_v_logits_row(uint32_t(cur), q4m_lrow.data());
                    return q4m_lrow.data();
                };
                q4e_eq11_verify_tree(d16, fetch_row, Voc, sp, st.rng, acc_path, acc_toks, emitted, int32_t(tv));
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

            // Update Smooth Hysteresis tok/s EMA router (exact causal wall-clock round latency!)
            const auto t_post0 = std::chrono::steady_clock::now();
            const double v_ms = std::chrono::duration<double, std::milli>(t_post0 - t_rd0).count();
            if (rd_was_suffix) {
                if (m <= 2u) st.adapt_ng_cd = 4;
            } else {
                if (st.adapt_ng_cd > 0) --st.adapt_ng_cd;
                if (can_df2_a && can_mtp_a) {
                    const float rd_tps = 1000.0f * float(m) / float(std::max(v_ms + st.adapt_last_post_ms, 2.0));
                    if (rd_was_df2) {
                        ++st.adapt_df2_rds;
                        const float a = (st.adapt_df2_rds <= 4) ? (1.0f / float(st.adapt_df2_rds)) : 0.14f;
                        st.adapt_ema_df2 = (st.adapt_df2_rds == 1) ? rd_tps : ((1.0f - a) * st.adapt_ema_df2 + a * rd_tps);
                        if (st.adapt_df2_rds >= 16) { st.adapt_in_probe = false; st.adapt_probe_iv = 64; }
                        if (st.adapt_pure_df2) {
                            st.adapt_df2_lo = (m <= 2u) ? (st.adapt_df2_lo + 1) : 0;
                            if (st.adapt_ema_df2 < 320.0f || st.adapt_df2_lo >= 2) {
                                st.adapt_pure_df2 = false;
                                st.adapt_df2_lo = 0;
                            }
                        } else if (st.adapt_df2_rds >= 4 && st.adapt_ema_df2 >= 335.0f) {
                            st.adapt_pure_df2 = true;
                            st.adapt_df2_lo = 0;
                        }
                        const bool fast_exit = (st.adapt_df2_rds == 4 && st.adapt_ema_df2 < 230.0f);
                        const bool norm_exit = (st.adapt_df2_rds >= 6 && st.adapt_ema_df2 < st.adapt_ema_mtp * 0.96f);
                        if (fast_exit || norm_exit) {
                            st.adapt_use_df2 = false;
                            st.adapt_pure_df2 = false;
                            st.adapt_df2_lo = 0;
                            st.adapt_mtp_rds = 0;
                            st.adapt_mtp_hi = 0;
                            st.adapt_probe_iv = (st.adapt_in_probe && st.adapt_df2_rds <= 12)
                                                    ? std::min(st.adapt_probe_iv * 2, 160)
                                                    : 64;
                            st.adapt_probe_cd = st.adapt_probe_iv;
                            st.adapt_in_probe = false;
                        }
                    } else {
                        ++st.adapt_mtp_rds;
                        const float a = (st.adapt_mtp_rds <= 4) ? (1.0f / float(st.adapt_mtp_rds)) : 0.18f;
                        st.adapt_ema_mtp = (st.adapt_mtp_rds == 1) ? rd_tps : ((1.0f - a) * st.adapt_ema_mtp + a * rd_tps);
                        st.adapt_mtp_hi = (m >= 4u) ? (st.adapt_mtp_hi + 1) : 0;
                        const bool mtp_hot = (st.adapt_mtp_rds >= 10 && st.adapt_ema_mtp >= 295.0f);
                        if (--st.adapt_probe_cd <= 0 || st.adapt_mtp_hi >= (mtp_tree_mode == -2 ? 5 : 3) || mtp_hot) {
                            st.adapt_use_df2 = true;
                            st.adapt_pure_df2 = false;
                            st.adapt_df2_lo = 0;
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
                            if (st.adapt_pure_df2) {
                                nd.also_mtp_kv = true;
                            } else {
                                nd.also_mtp_step0 = true;
                                nd.mtp_topk64 = true;
                                nd.mtp_tk_out = &step0_tk;
                            }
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
                        if (st.adapt_pure_df2) {
                            if (!nd.mtp_kv_done) {
                                q4m->direct()->mtp_ingest_kv_only(next_toks, q4m->direct()->verify_hc_last_addr(), pos);
                            }
                        } else {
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
                st.adapt_last_post_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_post0).count();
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
        } else if (sp.top_k > 0 && sp.top_k <= 64 && q4m->direct() && q4m->direct()->ready()) {
            const int32_t p = int32_t(int64_t(pos) + q4m->mrope_delta());
            Qwen4MoeDirect::TopK64Part tk;
            q4m->direct()->step(st.pending_tok, {p, p, p}, false, nullptr, nullptr, &tk);
            const size_t Voc = q4m->config().vocab;
            thread_local std::vector<float> q4m_t1_lrow;
            auto dist = build_target_dist_topk64(tk, Voc, sp, [&](float xsc) -> const float* {
                if (q4m_t1_lrow.size() != Voc) q4m_t1_lrow.resize(Voc);
                q4m->direct()->download_t1_raw_logits_rescaled(xsc, q4m_t1_lrow.data());
                return q4m_t1_lrow.data();
            });
            nt = draw_dist(dist, st.rng);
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
                    const uint64_t salt = job_image_salt(*job);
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

};

}  // namespace

std::unique_ptr<ServerBackend> make_qwen4_moe_backend(Options opt) {
    return std::make_unique<Qwen4MoeBackend>(std::move(opt));
}

}  // namespace g2e::server
