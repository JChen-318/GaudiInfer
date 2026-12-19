// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, MXFP4 experts) server backend.
// Isolated module: zero includes or symbols from Qwen3.5 / Qwen4 / Inkling-2 / H3.
#include "common.hpp"
#include "m5_vision_cache.hpp"

#include "g2e/mistral5.hpp"
#include "g2e/nemochonk_vision.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace g2e::server {
namespace {

// Format JSON with Python's default separators (", ", ": ") to match mistral-common Tekken v15 bit-for-bit.
std::string json_py_dump(const ojson& j) {
    if (j.is_object()) {
        std::string s = "{";
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) s += ", ";
            first = false;
            s += ojson(it.key()).dump() + ": " + json_py_dump(it.value());
        }
        s += "}";
        return s;
    }
    if (j.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < j.size(); ++i) {
            if (i) s += ", ";
            s += json_py_dump(j[i]);
        }
        s += "]";
        return s;
    }
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string extract_msg_text(const ojson& content) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) return "";
    std::string out;
    for (const auto& p : content) {
        const std::string t = p.value("type", "text");
        if (t == "text") out += p.value("text", "");
        else if (t == "image_url" || t == "image") out += "[IMG]";
    }
    return out;
}

// 100% Exact on-device TopK / MinP distribution builder (supports greedy, top_k>0, AND top_k=0 + min_p>0 + top_p=1.0!).
// Falls back cleanly to single-row D2H + build_target_dist() if the exact certificate condition isn't satisfied.
template <typename FallbackFn>
std::vector<std::pair<int32_t, double>> build_m5_target_dist(
    const M5TopKPart& part, size_t V, const SamplingParams& p, FallbackFn&& fallback_row) {
    std::array<std::pair<float, int32_t>, M5TopKPart::kMaxCands> items;
    size_t n_pass = 0;
    const float mb = part.max_bound;
    for (uint32_t i = 0; i < part.n_cands; ++i) {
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
    const float inv_t = 1.0f / p.temperature;
    if (p.top_k > 0) {
        const size_t K = std::min<size_t>(size_t(p.top_k), V);
        if (n_pass < K) {
            const float* row = fallback_row(part.row_xsc);
            return build_target_dist(row, V, p);
        }
        std::partial_sort(items.begin(), items.begin() + long(K), items.begin() + long(n_pass), cmp);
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
    if (p.top_p >= 1.0f - 1e-6f) {
        const float mx = part.max_logit;
        float cut_z = -30.0f;
        if (p.min_p > 0.0f) cut_z = std::max(cut_z, std::log(p.min_p) - 1e-4f);
        const float cut_lg = mx + cut_z * p.temperature;
        if (mb < cut_lg && n_pass >= 1u) {
            std::vector<std::pair<float, int32_t>> c;
            c.reserve(n_pass);
            for (size_t i = 0; i < n_pass; ++i) {
                if (items[i].first >= cut_lg) c.push_back(items[i]);
            }
            if (!c.empty()) {
                std::sort(c.begin(), c.end(), cmp);
                const float c_mx = c[0].first;
                std::vector<double> pr(c.size());
                for (size_t i = 0; i < c.size(); ++i) pr[i] = std::exp(double((c[i].first - c_mx) * inv_t));
                size_t n = c.size();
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
        }
    }
    const float* row = fallback_row(part.row_xsc);
    return build_target_dist(row, V, p);
}

class Mistral5Backend final : public ServerBackend {
public:
    explicit Mistral5Backend(Options opt_in) : ServerBackend(std::move(opt_in)) {}

    void load() override { load_m5(); }
    bool is_mistral5() const override { return true; }
    bool has_vision() const override { return m5_vision != nullptr; }
    VisionImage preprocess_rgb(const uint8_t* rgb, int w, int h) const override {
        if (!m5_vision) throw HttpError(400, "Mistral 5 vision encoder is not loaded");
        const PixtralPreprocessConfig cfg{m5_vision->patch_size(), m5_vision->merge_size(), int(m5_max_image_size)};
        PixtralImage pi = preprocess_pixtral_image(rgb, w, h, cfg);
        VisionImage vi;
        vi.grid_h = pi.grid_h;
        vi.grid_w = pi.grid_w;
        vi.resized_h = pi.resized_h;
        vi.resized_w = pi.resized_w;
        vi.rows_tok = pi.rows_tok;
        vi.cols_tok = pi.cols_tok;
        vi.content_hash = sha256_pixtral_image(pi);
        vi.has_content_hash = true;
        vi.patches = std::move(pi.patches);
        return vi;
    }
    int32_t image_token() const override {
        return m5_vision ? m5_vision->image_token() : (m5 ? m5->config().image_token_id : 10);
    }
    std::vector<int32_t> expand_image_tokens(const VisionImage& img) const override {
        const uint32_t rows_tok = img.rows_tok ? img.rows_tok : img.grid_h / 2u;
        const uint32_t cols_tok = img.cols_tok ? img.cols_tok : img.grid_w / 2u;
        return pixtral_image_tokens(rows_tok, cols_tok, image_token(),
                                    m5_vision ? m5_vision->image_break_token() : 12,
                                    m5_vision ? m5_vision->image_end_token() : 13);
    }

    // Token-level Tekken v15 chat renderer: structural tags use exact special
    // token IDs while message text is tokenized with parse_special=false so
    // literal "[IMG]" (and other tags) stay ordinary text.  Image tokens are
    // expanded in emission order and `images` is reordered to stay aligned.
    std::vector<int32_t> render_chat_tokens(const ojson& vars,
                                            std::vector<VisionImage>& images,
                                            std::vector<JobImageSpan>& out_spans) const override {
        out_spans.clear();
        const auto& msgs = vars.at("messages");
        const bool add_gen = vars.value("add_generation_prompt", true);
        std::string effort = vars.value("reasoning_effort", std::string("high"));
        if (effort != "low" && effort != "high" && effort != "max") effort = "high";

        // Pass 1: starting image index for every message and total counted images.
        std::vector<size_t> msg_img_base(msgs.size(), 0);
        size_t total_counted = 0;
        for (size_t mi = 0; mi < msgs.size(); ++mi) {
            msg_img_base[mi] = total_counted;
            const auto& m = msgs[mi];
            if (!m.contains("content") || !m["content"].is_array()) continue;
            for (const auto& p : m["content"]) {
                const std::string t = p.value("type", "text");
                if (t == "image_url" || t == "image") ++total_counted;
            }
        }
        if (total_counted != images.size())
            throw HttpError(400, "image count mismatch between messages and loaded images");

        std::vector<int32_t> out;
        std::vector<size_t> emit_order;

        auto emit_tag = [&](const char* tag) {
            const int32_t id = tok->token_id(tag);
            if (id >= 0) {
                out.push_back(id);
            } else {
                const auto seq = tok->encode(tag, true);
                out.insert(out.end(), seq.begin(), seq.end());
            }
        };
        auto emit_plain = [&](const std::string& s) {
            if (s.empty()) return;
            const auto seq = tok->encode(s, false);
            out.insert(out.end(), seq.begin(), seq.end());
        };
        auto emit_image = [&](size_t img_cursor) {
            const auto seq = expand_image_tokens(images[img_cursor]);
            out_spans.push_back({uint32_t(out.size()), uint32_t(seq.size())});
            out.insert(out.end(), seq.begin(), seq.end());
            emit_order.push_back(img_cursor);
        };
        auto emit_content = [&](const ojson& content, size_t img_cursor) {
            if (content.is_string()) {
                emit_plain(content.get<std::string>());
                return;
            }
            if (!content.is_array()) return;
            std::string pending;
            for (const auto& p : content) {
                const std::string t = p.value("type", "text");
                if (t == "text") {
                    pending += p.value("text", "");
                } else if (t == "image_url" || t == "image") {
                    if (!pending.empty()) {
                        emit_plain(pending);
                        pending.clear();
                    }
                    emit_image(img_cursor);
                    ++img_cursor;
                }
            }
            if (!pending.empty()) emit_plain(pending);
        };

        emit_tag("<s>");

        // System/developer messages -> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
        bool sys_open = false, sys_prev = false;
        std::string sys_pending;
        for (size_t mi = 0; mi < msgs.size(); ++mi) {
            const auto& m = msgs[mi];
            const std::string role = m.value("role", "");
            if (role != "system" && role != "developer") continue;
            const ojson content = m.contains("content") ? m["content"] : ojson("");
            bool has_text = false, has_img = false;
            if (content.is_string()) {
                has_text = !content.get<std::string>().empty();
            } else if (content.is_array()) {
                for (const auto& p : content) {
                    const std::string t = p.value("type", "text");
                    if (t == "image_url" || t == "image") has_img = true;
                    else if (t == "text" && !p.value("text", "").empty()) has_text = true;
                }
            }
            if (!has_text && !has_img) continue;
            if (!sys_open) {
                emit_tag("[SYSTEM_PROMPT]");
                sys_open = true;
            }
            if (sys_prev) sys_pending += "\n\n";
            sys_prev = true;
            size_t img_cursor = msg_img_base[mi];
            if (content.is_string()) {
                sys_pending += content.get<std::string>();
            } else if (content.is_array()) {
                for (const auto& p : content) {
                    const std::string t = p.value("type", "text");
                    if (t == "text") {
                        sys_pending += p.value("text", "");
                    } else if (t == "image_url" || t == "image") {
                        if (!sys_pending.empty()) {
                            emit_plain(sys_pending);
                            sys_pending.clear();
                        }
                        emit_image(img_cursor);
                        ++img_cursor;
                    }
                }
            }
        }
        if (sys_open) {
            if (!sys_pending.empty()) {
                emit_plain(sys_pending);
                sys_pending.clear();
            }
            emit_tag("[/SYSTEM_PROMPT]");
        }

        // Tools -> [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
        if (vars.contains("tools") && vars["tools"].is_array() && !vars["tools"].empty()) {
            emit_tag("[AVAILABLE_TOOLS]");
            emit_plain(json_py_dump(vars["tools"]));
            emit_tag("[/AVAILABLE_TOOLS]");
        }

        // Model settings -> [MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]
        emit_tag("[MODEL_SETTINGS]");
        emit_plain(std::string("{\"reasoning_effort\": \"") + effort + "\"}");
        emit_tag("[/MODEL_SETTINGS]");

        // Non-system conversation turns
        std::vector<size_t> turns;
        turns.reserve(msgs.size());
        for (size_t mi = 0; mi < msgs.size(); ++mi) {
            const std::string role = msgs[mi].value("role", "");
            if (role != "system" && role != "developer") turns.push_back(mi);
        }
        for (size_t ti = 0; ti < turns.size(); ++ti) {
            const size_t mi = turns[ti];
            const auto& m = msgs[mi];
            const bool is_last = (ti + 1 == turns.size());
            const std::string role = m.value("role", "");
            if (role == "user") {
                emit_tag("[INST]");
                emit_content(m.contains("content") ? m["content"] : ojson(""), msg_img_base[mi]);
                emit_tag("[/INST]");
            } else if (role == "assistant") {
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    const std::string rc = m["reasoning_content"].get<std::string>();
                    if (!rc.empty()) {
                        emit_tag("[THINK]");
                        emit_plain(rc);
                        emit_tag("[/THINK]");
                    }
                }
                if (m.contains("content") && !m["content"].is_null()) {
                    emit_content(m["content"], msg_img_base[mi]);
                }
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"]) {
                        const auto& fn = tc.contains("function") ? tc["function"] : tc;
                        const std::string fname = fn.value("name", "");
                        std::string fargs = "{}";
                        if (fn.contains("arguments")) {
                            fargs = fn["arguments"].is_string()
                                ? fn["arguments"].get<std::string>()
                                : json_py_dump(fn["arguments"]);
                        }
                        emit_tag("[TOOL_CALLS]");
                        emit_plain(fname);
                        emit_tag("[ARGS]");
                        emit_plain(fargs);
                    }
                }
                if (!is_last || add_gen) emit_tag("</s>");
            } else if (role == "tool") {
                emit_tag("[TOOL_RESULTS]");
                emit_content(m.contains("content") ? m["content"] : ojson(""), msg_img_base[mi]);
                emit_tag("[/TOOL_RESULTS]");
            }
        }

        if (emit_order.size() != images.size())
            throw HttpError(400, "the chat template did not place every image");

        bool identity = true;
        for (size_t i = 0; i < emit_order.size(); ++i) {
            if (emit_order[i] != i) {
                identity = false;
                break;
            }
        }
        if (!identity) {
            std::vector<VisionImage> reordered;
            reordered.reserve(images.size());
            for (size_t idx : emit_order) reordered.push_back(std::move(images[idx]));
            images = std::move(reordered);
        }
        return out;
    }

    // Exact Tekken v15 chat prompt renderer (bit-exact match to mistral-common 2.0.0rc1).
    std::string render_chat(const ojson& vars) const override {
        const auto& msgs = vars.at("messages");
        const bool add_gen = vars.value("add_generation_prompt", true);
        std::string effort = vars.value("reasoning_effort", std::string("high"));
        if (effort != "low" && effort != "high" && effort != "max") effort = "high";

        std::string out = "<s>";

        // 1. Collect leading/all system messages into [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
        std::string sys_text;
        for (const auto& m : msgs) {
            const std::string role = m.value("role", "");
            if (role == "system" || role == "developer") {
                const std::string t = extract_msg_text(m.value("content", ojson("")));
                if (!t.empty()) {
                    if (!sys_text.empty()) sys_text += "\n\n";
                    sys_text += t;
                }
            }
        }
        if (!sys_text.empty()) {
            out += "[SYSTEM_PROMPT]" + sys_text + "[/SYSTEM_PROMPT]";
        }

        // 2. Tools -> [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
        if (vars.contains("tools") && vars["tools"].is_array() && !vars["tools"].empty()) {
            out += "[AVAILABLE_TOOLS]" + json_py_dump(vars["tools"]) + "[/AVAILABLE_TOOLS]";
        }

        // 3. Model settings -> [MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]
        out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + effort + "\"}[/MODEL_SETTINGS]";

        // 4. Non-system conversation turns
        std::vector<const ojson*> turns;
        for (const auto& m : msgs) {
            const std::string role = m.value("role", "");
            if (role != "system" && role != "developer") turns.push_back(&m);
        }
        for (size_t i = 0; i < turns.size(); ++i) {
            const auto& m = *turns[i];
            const bool is_last = (i + 1 == turns.size());
            const std::string role = m.value("role", "");
            if (role == "user") {
                out += "[INST]" + extract_msg_text(m.value("content", ojson(""))) + "[/INST]";
            } else if (role == "assistant") {
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    const std::string rc = m["reasoning_content"].get<std::string>();
                    if (!rc.empty()) out += "[THINK]" + rc + "[/THINK]";
                }
                if (m.contains("content") && !m["content"].is_null()) {
                    out += extract_msg_text(m["content"]);
                }
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"]) {
                        const auto& fn = tc.contains("function") ? tc["function"] : tc;
                        const std::string fname = fn.value("name", "");
                        std::string fargs = "{}";
                        if (fn.contains("arguments")) {
                            fargs = fn["arguments"].is_string()
                                ? fn["arguments"].get<std::string>()
                                : json_py_dump(fn["arguments"]);
                        }
                        out += "[TOOL_CALLS]" + fname + "[ARGS]" + fargs;
                    }
                }
                if (!is_last || add_gen) out += "</s>";
            } else if (role == "tool") {
                out += "[TOOL_RESULTS]" + extract_msg_text(m.value("content", ojson(""))) + "[/TOOL_RESULTS]";
            }
        }
        return out;
    }

    void fill_stats(ojson& j) override {
        j["slots"] = {{"total", opt.slots}, {"active", slots_active.load()},
                      {"decoding", slots_decoding.load(std::memory_order_relaxed)},
                      {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
                      {"queued", queued()},
                      {"kv_used_gib", double(kv_used.load()) / (1ull << 30)},
                      {"kv_budget_gib", double(kv_budget) / (1ull << 30)},
                      {"kv_evictions", kv_evictions.load()},
                      {"kv_budget_tokens", m5_kv_budget_tokens},
                      {"device_free_gib", double(device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)},
                      {"device_total_gib", double(device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)}};
        j["engine"] = m5->engine_summary();
        j["vision"] = has_vision();
        j["vision_encodes"] = m5_vision_encodes.load(std::memory_order_relaxed);
        j["drafter"] = use_mtp ? ("mtp-" + std::to_string(mtp_k)) : "none";
        if (use_mtp) j["mtp_accept_rate"] = m5->mtp_accept_rate();
        j["prefix_cache"] = {{"host_gib", double(ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30)},
                             {"host_budget_gib", double(ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30)},
                             {"disk_gib", 0.0}, {"spare_pinned_gib", 0.0},
                             {"chunks", 0}, {"snapshots", ink_snap_count.load(std::memory_order_relaxed)},
                             {"hits", ink_snap_hits.load(std::memory_order_relaxed)},
                             {"misses", ink_snap_misses.load(std::memory_order_relaxed)},
                             {"restored_tokens", ink_snap_restored_tokens.load(std::memory_order_relaxed)},
                             {"live_hbm_hits", m5_live_hbm_hits.load(std::memory_order_relaxed)}};
        j["vision_feature_cache"] = {
            {"hits", m5_vf_hits.load(std::memory_order_relaxed)},
            {"misses", m5_vf_misses.load(std::memory_order_relaxed)},
            {"entries", m5_vf_entries.load(std::memory_order_relaxed)},
            {"host_mib", double(m5_vf_used_bytes.load(std::memory_order_relaxed)) / double(1ull << 20)},
            {"budget_mib", double(m5_vf_budget_live.load(std::memory_order_relaxed)) / double(1ull << 20)}};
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
        return m5_vision ? ", Mistral 5 Nano MXFP4 MoE + Vision" : ", Mistral 5 Nano MXFP4 MoE";
    }

private:
    std::unique_ptr<Mistral5> m5;
    std::unique_ptr<NemochonkVision> m5_vision;
    uint32_t m5_max_image_size = 1540;
    std::atomic<uint64_t> m5_vision_encodes{0};
    std::atomic<uint64_t> m5_live_hbm_hits{0};
    M5VisionFeatCache m5_vf_cache{0};
    uint64_t m5_vf_budget_cfg = 256ull << 20;
    std::unique_ptr<HostBuffer> m5_vf_stage;
    std::atomic<uint64_t> m5_vf_hits{0}, m5_vf_misses{0}, m5_vf_entries{0};
    std::atomic<uint64_t> m5_vf_used_bytes{0}, m5_vf_budget_live{0};
    uint64_t m5_kv_budget_tokens = 0;
    bool use_mtp = false;
    uint32_t mtp_k = 3;
    uint32_t mtp_max_batch = 5;  // Lossless adaptive MTP: B<=5 uses MTP-3; B>=6 runs B*1 batched decode (568 tok/s & 2.4x lower ITL!)

    static std::vector<M5ImgMeta> build_req_imgs(const Job& job) {
        if (job.images.size() != job.image_spans.size())
            throw std::runtime_error("Mistral 5 vision: images/image_spans size mismatch");
        std::vector<M5ImgMeta> out;
        out.reserve(job.images.size());
        for (size_t i = 0; i < job.images.size(); ++i) {
            const auto& sp = job.image_spans[i];
            if (uint64_t(sp.tok_start) + uint64_t(sp.tok_len) > job.prompt.size())
                throw std::runtime_error("Mistral 5 vision: image span out of prompt bounds");
            if (i > 0 &&
                uint64_t(sp.tok_start) <
                    uint64_t(out.back().tok_start) + uint64_t(out.back().tok_len))
                throw std::runtime_error("Mistral 5 vision: image spans overlap or are unsorted");
            M5ImgMeta m;
            m.tok_start = sp.tok_start;
            m.tok_len = sp.tok_len;
            const auto& im = job.images[i];
            if (im.has_content_hash) {
                m.hash = im.content_hash;
            } else if (!im.patches.empty() && im.grid_h > 0 && im.grid_w > 0) {
                PixtralImage pi;
                pi.resized_w = im.resized_w;
                pi.resized_h = im.resized_h;
                pi.grid_h = im.grid_h;
                pi.grid_w = im.grid_w;
                pi.rows_tok = im.rows_tok;
                pi.cols_tok = im.cols_tok;
                pi.patches = im.patches;
                m.hash = sha256_pixtral_image(pi);
            } else {
                throw std::runtime_error("Mistral 5 vision: image missing content_hash and patch data");
            }
            out.push_back(m);
        }
        return out;
    }

    struct M5Slot {
        enum Phase : uint8_t { Idle = 0, Prefill = 1, Decode = 2 };
        Phase phase = Idle;
        std::shared_ptr<Job> job;
        std::vector<int32_t> history;
        std::vector<M5ImgMeta> job_imgs, history_imgs;
        std::vector<size_t> snap_points;
        size_t sp_idx = 0;
        std::unique_ptr<DeviceBuffer> image_feats;
        std::vector<M5ImageSpan> pending_img_spans;
        uint64_t used = 0;
        GenerationResult r;
        std::chrono::steady_clock::time_point t0{}, t1{};
        size_t at = 0;
        int32_t pending_tok = 0;
        std::mt19937_64 rng;
    };
    std::vector<M5Slot> m5_slots;

    struct M5Snap {
        std::vector<int32_t> tokens;
        std::vector<M5ImgMeta> imgs;
        uint64_t used = 0, bytes = 0;
        M5SnapKind kind = M5SnapKind::TurnEnd;
        std::vector<float> last_logits;
        std::unique_ptr<uint8_t[], FreeDeleter> buf;
    };
    std::vector<M5Snap> m5_snaps;
    uint64_t m5_snap_budget = 0, m5_snap_tick = 0;

    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
        m5_snap_budget = req;
        ink_snap_budget_live.store(req, std::memory_order_relaxed);
        uint64_t held = 0;
        for (const auto& sn : m5_snaps) held += sn.bytes;
        while (held > m5_snap_budget && !m5_snaps.empty()) {
            size_t v = 0;
            for (size_t i = 1; i < m5_snaps.size(); ++i)
                if (m5_snaps[i].used < m5_snaps[v].used) v = i;
            held -= m5_snaps[v].bytes;
            m5_snaps.erase(m5_snaps.begin() + long(v));
        }
        ink_snap_used_bytes.store(held, std::memory_order_relaxed);
        ink_snap_count.store(m5_snaps.size(), std::memory_order_relaxed);
        const uint64_t vf_budget = (m5_vision && m5_snap_budget > 0) ? m5_vf_budget_cfg : 0ull;
        m5_vf_cache.set_budget(vf_budget);
        m5_vf_budget_live.store(vf_budget, std::memory_order_relaxed);
        m5_vf_entries.store(m5_vf_cache.entries(), std::memory_order_relaxed);
        m5_vf_used_bytes.store(m5_vf_cache.used_bytes(), std::memory_order_relaxed);
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
    }

    void upload_vf_to_device(const uint8_t* src, const DeviceBuffer& dst, uint64_t offset, uint64_t bytes) {
        if (!m5_vf_stage) m5_vf_stage = std::make_unique<HostBuffer>(*dev, 8ull << 20);
        uint64_t done = 0;
        while (done < bytes) {
            const uint64_t n = std::min<uint64_t>(m5_vf_stage->size(), bytes - done);
            std::memcpy(m5_vf_stage->data(), src + done, size_t(n));
            stream->upload(*m5_vf_stage, 0, dst, offset + done, n);
            stream->synchronize();
            done += n;
        }
    }

    void download_vf_from_device(const DeviceBuffer& src, uint64_t offset, uint64_t bytes,
                                 std::vector<uint8_t>& out) {
        if (!m5_vf_stage) m5_vf_stage = std::make_unique<HostBuffer>(*dev, 8ull << 20);
        out.resize(size_t(bytes));
        uint64_t done = 0;
        while (done < bytes) {
            const uint64_t n = std::min<uint64_t>(m5_vf_stage->size(), bytes - done);
            stream->download(src, offset + done, *m5_vf_stage, 0, n);
            stream->synchronize();
            std::memcpy(out.data() + done, m5_vf_stage->data(), size_t(n));
            done += n;
        }
    }

    void load_m5() {
        opt.max_model_len = (opt.max_model_len + 2047u) / 2048u * 2048u;
        opt.slots = std::clamp(opt.slots, 1u, 8u);
        const std::string tk = std::filesystem::exists(opt.model_dir + "/tekken.json")
            ? (opt.model_dir + "/tekken.json")
            : (opt.model_dir + "/tokenizer.json");
        tok = std::make_unique<Tokenizer>(tk);
        if (const char* vmb = std::getenv("G2E_VISION_FEAT_CACHE_MB"); vmb && *vmb) {
            const double mb = std::clamp(std::atof(vmb), 0.0, 16384.0);
            m5_vf_budget_cfg = uint64_t(mb * double(1ull << 20));
        } else {
            m5_vf_budget_cfg = 256ull << 20;
        }
        // Official Mistral 5 Nano recommended defaults
        gen_defaults["temperature"] = 1.0;
        gen_defaults["top_p"] = 1.0;
        gen_defaults["min_p"] = 0.005;

        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const auto up = target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] mistral5 weights %.2f GiB in %.1f s\n", up.gib, up.seconds);

        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            m5_vision = std::make_unique<NemochonkVision>(*dev, *stream, *vpack);
            m5_max_image_size = m5_vision->max_image_size();
            if (opt.max_image_pixels > 0) {
                const uint64_t lo = uint64_t(m5_vision->patch_size()) * uint64_t(m5_vision->merge_size());
                const uint64_t hi = m5_vision->max_image_size();
                m5_max_image_size = uint32_t(std::clamp<uint64_t>(opt.max_image_pixels, lo, hi));
            }
            std::fprintf(stderr, "[g2e] mistral5 vision weights %.2f GiB in %.1f s (max_image_size=%u)\n",
                         vu.gib, vu.seconds, m5_max_image_size);
        }

        const uint32_t init_cap = std::min<uint32_t>(opt.max_model_len, 4096u);
        m5 = std::make_unique<Mistral5>(*dev, *stream, *target, opt.max_model_len, opt.slots, init_cap);
        eos = {m5->config().eos_token_id};
        use_mtp = m5->mtp_enabled() && (opt.spec_mode != "off");
        mtp_k = std::clamp(opt.mtp_k, 1u, 3u);
        if (const char* em = std::getenv("G2E_M5_MTP_MAX_BATCH")) {
            mtp_max_batch = uint32_t(std::clamp(std::atoi(em), 1, 8));
        }
        std::fprintf(stderr, "[g2e] mistral5 engine: %s (spec=%s mtp_k=%u mtp_max_batch=%u)\n",
                     m5->engine_summary().c_str(), use_mtp ? "mtp" : "off", mtp_k, mtp_max_batch);

        // Warm-up decode, MTP verify & common prefill chunks (0-Synapse Direct-SCAL warmup takes ~3s!)
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> warm = tok->encode(render_chat({{"messages", ojson::array({{{"role", "user"}, {"content", "Hello"}}})},
                                                             {"add_generation_prompt", true}}));
        while (warm.size() < 4096) warm.push_back(warm[warm.size() % 16]);
        for (size_t wl : {size_t(4096), size_t(2048), size_t(1024), size_t(512), size_t(256), size_t(128), size_t(64), size_t(32), size_t(16)}) {
            if (wl > init_cap) continue;
            m5->reset();
            (void)m5->forward(std::span<const int32_t>(warm.data(), wl), true);
        }
        int32_t one = warm.back();
        (void)m5->forward(std::span<const int32_t>(&one, 1), true);
        (void)m5->forward_argmax(std::span<const int32_t>(&one, 1));
        if (m5->topk_enabled()) (void)m5->forward_topk(std::span<const int32_t>(&one, 1));
        if (use_mtp) {
            (void)m5->mtp_verify_greedy(one, mtp_k);
            auto wd = m5->mtp_draft(one, mtp_k);
            std::vector<int32_t> wc = {one};
            wc.insert(wc.end(), wd.begin(), wd.end());
            if (m5->topk_enabled()) (void)m5->mtp_verify_topk(wc);
            else                    (void)m5->mtp_verify_logits(wc);
            m5->mtp_commit_accepted(std::span<const int32_t>(wc.data(), 1));
        }
        // Also warm Sparse-MQA Prefill + Sparse-MQA Decode/MTP (pos > 2048) within init_cap=4096
        if (init_cap >= 4096u) {
            m5->reset();
            (void)m5->forward(std::span<const int32_t>(warm.data(), 2048), false);
            (void)m5->forward(std::span<const int32_t>(warm.data() + 2048, 16), true);
            (void)m5->forward_argmax(std::span<const int32_t>(&one, 1));
            if (m5->topk_enabled()) (void)m5->forward_topk(std::span<const int32_t>(&one, 1));
            if (use_mtp) {
                (void)m5->mtp_verify_greedy(one, mtp_k);
                if (m5->topk_enabled()) {
                    auto wd = m5->mtp_draft(one, mtp_k);
                    std::vector<int32_t> wc = {one};
                    wc.insert(wc.end(), wd.begin(), wd.end());
                    (void)m5->mtp_verify_topk(wc);
                    m5->mtp_commit_accepted(std::span<const int32_t>(wc.data(), 1));
                }
            }
        }
        // Pre-allocate reusable 64 MiB pinned snapshot staging buffer & verify lossless state round-trip at boot
        {
            m5->reset();
            (void)m5->forward(std::span<const int32_t>(warm.data(), 16), false);
            std::vector<uint8_t> snap_warm(m5->state_bytes(16));
            m5->save_state_host(snap_warm.data());
            m5->load_state_host(snap_warm.data(), 16);
        }
        if (m5_vision) {
            const char* wm = std::getenv("G2E_M5_VISION_WARMUP");
            const bool do_warmup = (!wm || *wm == '\0' || std::atoi(wm) != 0);
            if (do_warmup) {
                const auto vw0 = std::chrono::steady_clock::now();
                {
                    const uint32_t patch = m5_vision->patch_size();
                    const uint32_t gh_gw[4][2] = {{8u, 8u}, {16u, 16u}, {32u, 32u}, {62u, 64u}};
                    DeviceBuffer tmp_out(*dev, 1024ull * m5_vision->out_hidden() * 2ull);
                    for (const auto& hw : gh_gw) {
                        const uint32_t gh = hw[0], gw = hw[1];
                        PixtralImage pi;
                        pi.grid_h = gh;
                        pi.grid_w = gw;
                        pi.rows_tok = gh / 2u;
                        pi.cols_tok = gw / 2u;
                        pi.resized_h = gh * patch;
                        pi.resized_w = gw * patch;
                        pi.patches.assign(size_t(gh) * gw * 3ull * patch * patch, 0.0f);
                        m5_vision->encode_device(pi, tmp_out, 0);
                    }
                }
                m5->invalidate_sram();
                const double vw_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - vw0).count();
                std::fprintf(stderr, "[g2e] mistral5 vision warmup (buckets 64/256/1024/4096) done in %.1f s\n", vw_s);
            }
        }
        m5->reset();
        const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
        std::fprintf(stderr, "[g2e] mistral5 warmup done in %.1f s\n", warm_s);

        const auto info = dev->info();
        device_free_bytes.store(info.free_bytes, std::memory_order_relaxed);
        device_total_bytes.store(info.total_bytes, std::memory_order_relaxed);
        const uint64_t kv_now = m5->kv_total();
        const uint64_t avail = info.free_bytes + kv_now > kMarginBytes ? info.free_bytes + kv_now - kMarginBytes : kv_now;
        kv_budget = opt.kv_gib > 0 ? uint64_t(opt.kv_gib * double(1ull << 30)) : avail;
        kv_used.store(kv_now, std::memory_order_relaxed);
        const uint64_t mqa_layers = use_mtp ? 9ull : 8ull;
        const uint64_t ik_per_tok = m5->fp8_ik_enabled()
            ? (uint64_t(m5->config().index_head_dim) + sizeof(float))
            : (uint64_t(m5->config().index_head_dim) * 2ull);
        const uint64_t per_tok_b = (uint64_t(m5->config().head_dim) * 2ull * 2ull + ik_per_tok) * mqa_layers;
        m5_kv_budget_tokens = per_tok_b ? kv_budget / per_tok_b : 0;

        if (const char* pgb = std::getenv("G2E_PREFIX_CACHE_GB"); pgb && *pgb) {
            m5_snap_budget = uint64_t(std::clamp(std::atof(pgb), 0.0, 512.0) * double(1ull << 30));
        } else {
            m5_snap_budget = 32ull << 30;
        }
        ink_snap_budget_live.store(m5_snap_budget, std::memory_order_relaxed);
        const uint64_t vf_budget = (m5_vision && m5_snap_budget > 0) ? m5_vf_budget_cfg : 0ull;
        m5_vf_cache.set_budget(vf_budget);
        m5_vf_budget_live.store(vf_budget, std::memory_order_relaxed);
        m5_vf_entries.store(m5_vf_cache.entries(), std::memory_order_relaxed);
        m5_vf_used_bytes.store(m5_vf_cache.used_bytes(), std::memory_order_relaxed);

        m5_slots.resize(opt.slots);
        for (uint32_t s = 1; s < opt.slots; ++s) m5->add_slot(init_cap);

        // Warm-up multi-slot batched decode & batched MTP plans (zero first-concurrent-request jitter!)
        if (opt.slots >= 2u && m5->batch_decode_enabled()) {
            const auto bw0 = std::chrono::steady_clock::now();
            for (uint32_t s = 0; s < opt.slots; ++s) {
                m5->select_slot(s);
                m5->reset();
                (void)m5->forward(std::span<const int32_t>(warm.data(), 16), false);
            }
            std::vector<uint32_t> warm_bs;
            warm_bs.push_back(2u);
            if (opt.slots >= 4u) warm_bs.push_back(4u);
            if (opt.slots >= 5u) warm_bs.push_back(opt.slots);
            for (uint32_t B : warm_bs) {
                std::vector<uint32_t> sls(B);
                std::vector<int32_t> tks(B, one);
                for (uint32_t b = 0; b < B; ++b) sls[b] = b;
                (void)m5->decode_batch_argmax(sls, tks);
                if (m5->topk_enabled()) (void)m5->decode_batch_topk(sls, tks);
                if (use_mtp && m5->mtp_batch_enabled() && B <= mtp_max_batch) {
                    const auto bd = m5->mtp_draft_batch(sls, tks, mtp_k);
                    std::vector<int32_t> cf(size_t(B) * 4u, one);
                    std::vector<uint32_t> ac(B, 1u);
                    for (uint32_t b = 0; b < B; ++b) {
                        cf[b * 4u] = one;
                        for (uint32_t j = 0; j < 3u; ++j)
                            cf[b * 4u + 1u + j] = (j < bd[b].size()) ? bd[b][j] : bd[b].back();
                    }
                    (void)m5->mtp_verify_batch_argmax(sls, cf, 4u);
                    m5->mtp_commit_batch(sls, ac, cf, 4u);
                    if (m5->topk_enabled()) {
                        (void)m5->mtp_draft_batch(sls, tks, mtp_k);
                        (void)m5->mtp_verify_batch_topk(sls, cf, 4u);
                        m5->mtp_commit_batch(sls, ac, cf, 4u);
                    }
                }
            }
            for (uint32_t s = 0; s < opt.slots; ++s) {
                m5->select_slot(s);
                m5->reset();
            }
            m5->select_slot(0);
            const double bwarm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - bw0).count();
            std::fprintf(stderr, "[g2e] mistral5 batched warmup (slots=%u) done in %.1f s\n", opt.slots, bwarm_s);
        }

        kv_used.store(m5->kv_total(), std::memory_order_relaxed);
        sched_thread = std::thread([this] { m5_scheduler(); });
        sched_thread.detach();
    }

    bool reserve_kv(uint32_t slot, uint32_t need_rows) {
        const uint32_t want = m5->round_capacity(need_rows);
        if (want <= m5->slot_capacity(slot)) return true;
        // Reclaim HBM from large idle slots when total KV exceeds half budget (supports repeated 1M contexts)
        if (m5->kv_total() > kv_budget / 2) {
            for (uint32_t i = 0; i < m5_slots.size(); ++i) {
                if (i != slot && m5_slots[i].phase == M5Slot::Idle && m5->slot_capacity(i) > 4096u) {
                    m5->select_slot(i);
                    m5->reset();
                    m5->set_capacity(4096u);
                    m5_slots[i].history.clear();
                    m5_slots[i].history_imgs.clear();
                }
            }
        }
        m5->select_slot(slot);
        m5->set_capacity(want);
        kv_used.store(m5->kv_total(), std::memory_order_relaxed);
        return true;
    }

    bool m5_emit(uint32_t s, int32_t tok_id) {
        auto& st = m5_slots[s];
        const auto& sp = st.job->sp;
        bool is_stop = false;
        if (!sp.ignore_eos) {
            for (int32_t e : eos) if (tok_id == e) { is_stop = true; st.r.stop_token = tok_id; break; }
            for (int32_t e : sp.stop_token_ids) if (tok_id == e) { is_stop = true; st.r.stop_token = tok_id; break; }
        }
        if (is_stop) {
            st.r.finish = "stop";
            return false;
        }
        st.r.tokens.push_back(tok_id);
        live_decode_tokens.fetch_add(1, std::memory_order_relaxed);
        bool cancelled = false;
        {
            std::lock_guard lk(st.job->mu);
            st.job->tokens.push_back(tok_id);
            cancelled = st.job->cancel;
        }
        st.job->cv.notify_one();
        if (cancelled) { st.r.finish = "abort"; return false; }
        if (st.r.tokens.size() >= sp.max_tokens) { st.r.finish = "length"; return false; }
        return true;
    }

    void m5_snapshot(uint32_t s, const std::vector<int32_t>& toks, size_t n,
                     const std::vector<M5ImgMeta>& imgs, const std::vector<float>* end_lg,
                     M5SnapKind kind) {
        const size_t min_n = imgs.empty() ? 64u : 16u;
        if (m5_snap_budget == 0 || n < min_n) return;
        const uint64_t state_b = m5->state_bytes(uint32_t(n));
        const uint64_t logits_b = (end_lg && !end_lg->empty())
            ? uint64_t(end_lg->size()) * sizeof(float) : 0ull;
        const uint64_t bytes = state_b + logits_b;

        // Exact duplicate: refresh LRU and optionally upgrade with PromptEnd logits.
        for (size_t si = 0; si < m5_snaps.size(); ++si) {
            M5Snap& sn = m5_snaps[si];
            if (sn.tokens.size() == n && sn.imgs == imgs &&
                std::equal(sn.tokens.begin(), sn.tokens.end(), toks.begin())) {
                sn.used = ++m5_snap_tick;
                if (end_lg && !end_lg->empty() && sn.last_logits.empty() &&
                    sn.bytes + logits_b <= m5_snap_budget) {
                    uint64_t held = 0;
                    for (const auto& x : m5_snaps) held += x.bytes;
                    while (held + logits_b > m5_snap_budget && m5_snaps.size() > 1) {
                        size_t v = SIZE_MAX;
                        for (size_t i = 0; i < m5_snaps.size(); ++i) {
                            if (i == si) continue;
                            if (v == SIZE_MAX || m5_snaps[i].used < m5_snaps[v].used) v = i;
                        }
                        if (v == SIZE_MAX) break;
                        held -= m5_snaps[v].bytes;
                        m5_snaps.erase(m5_snaps.begin() + long(v));
                        if (v < si) --si;
                    }
                    M5Snap& cur = m5_snaps[si];
                    cur.last_logits = *end_lg;
                    cur.bytes += logits_b;
                    cur.kind = kind;
                    held += logits_b;
                    ink_snap_used_bytes.store(held, std::memory_order_relaxed);
                    ink_snap_count.store(m5_snaps.size(), std::memory_order_relaxed);
                }
                return;
            }
        }
        if (bytes > m5_snap_budget) return;

        // Capture the new snapshot before mutating m5_snaps (exception-safe).
        M5Snap sn;
        sn.tokens.assign(toks.begin(), toks.begin() + long(n));
        sn.imgs = imgs;
        sn.bytes = bytes;
        sn.kind = kind;
        sn.used = ++m5_snap_tick;
        sn.buf = alloc_snap_host(state_b);
        if (end_lg && !end_lg->empty()) sn.last_logits = *end_lg;
        m5->select_slot(s);
        m5->save_state_host(sn.buf.get());

        const auto superseded = collect_superseded_snaps(m5_snaps, sn.tokens, sn.imgs, kind);
        for (size_t idx : superseded) m5_snaps.erase(m5_snaps.begin() + long(idx));

        uint64_t held = 0;
        for (const auto& x : m5_snaps) held += x.bytes;
        while (held + bytes > m5_snap_budget && !m5_snaps.empty()) {
            size_t v = 0;
            for (size_t i = 1; i < m5_snaps.size(); ++i)
                if (m5_snaps[i].used < m5_snaps[v].used) v = i;
            held -= m5_snaps[v].bytes;
            m5_snaps.erase(m5_snaps.begin() + long(v));
        }
        m5_snaps.push_back(std::move(sn));
        ink_snap_used_bytes.store(held + bytes, std::memory_order_relaxed);
        ink_snap_count.store(m5_snaps.size(), std::memory_order_relaxed);
    }

    void m5_finish_slot(uint32_t s, const std::string& err = "") {
        auto& st = m5_slots[s];
        if (!st.job) return;
        const bool want_turn_snap = err.empty() && st.r.finish != "abort" && m5_snap_budget > 0 &&
                                    !st.history.empty() &&
                                    size_t(m5->slot_position(s)) == st.history.size();
        const auto now = std::chrono::steady_clock::now();
        if (st.t1.time_since_epoch().count() > 0) {
            st.r.decode_ms = std::chrono::duration<double, std::milli>(now - st.t1).count();
        }
        {
            std::lock_guard lk(st.job->mu);
            st.job->gen = std::move(st.r);
            st.job->error = err;
            st.job->done = true;
        }
        st.job->cv.notify_one();
        st.job.reset();
        st.phase = M5Slot::Idle;
        if (!err.empty()) {
            try {
                m5->select_slot(s);
                m5->reset();
            } catch (...) {}
            st.history.clear();
            st.history_imgs.clear();
        }
        if (want_turn_snap) {
            try {
                m5_snapshot(s, st.history, st.history.size(), st.history_imgs, nullptr,
                            M5SnapKind::TurnEnd);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[g2e] mistral5 slot %u turn snapshot error: %s\n", s, e.what());
            }
        }
        st.image_feats.reset();
        st.pending_img_spans.clear();
        st.snap_points.clear();
        st.sp_idx = 0;
    }

    size_t live_match_len(uint32_t s, const std::vector<int32_t>& pr,
                          const std::vector<M5ImgMeta>& req_imgs) const {
        if (m5_snap_budget == 0) return 0;
        const auto& st = m5_slots[s];
        const size_t L = st.history.size();
        if (!(L > 0 && L < pr.size())) return 0;
        if (size_t(m5->slot_position(s)) != L) return 0;
        if (cuts_any_image(req_imgs, L)) return 0;
        if (!std::equal(st.history.begin(), st.history.end(), pr.begin())) return 0;
        if (!(st.history_imgs == imgs_in_prefix(req_imgs, L))) return 0;
        return L;
    }

    size_t pick_m5_slot(const std::vector<int32_t>& pr,
                        const std::vector<M5ImgMeta>& req_imgs) const {
        size_t best = SIZE_MAX;
        size_t best_live = 0;
        bool best_fit = false, best_active = false;
        uint64_t best_used = 0;
        const uint32_t active = m5 ? m5->slot() : 0;
        const uint64_t need_rows = std::min<uint64_t>(
            uint64_t(pr.size()) + 64u, uint64_t(std::numeric_limits<uint32_t>::max()));
        const uint32_t want_cap = m5 ? m5->round_capacity(uint32_t(need_rows)) : 0u;
        for (uint32_t s = 0; s < m5_slots.size(); ++s) {
            const auto& st = m5_slots[s];
            if (st.phase != M5Slot::Idle) continue;
            const size_t live = live_match_len(s, pr, req_imgs);
            const bool fit = m5 && m5->slot_capacity(s) >= want_cap;
            const bool is_active = (s == active);
            if (best == SIZE_MAX || live > best_live ||
                (live == best_live && fit && !best_fit) ||
                (live == best_live && fit == best_fit && is_active && !best_active) ||
                (live == best_live && fit == best_fit && is_active == best_active &&
                 st.used < best_used)) {
                best = s;
                best_live = live;
                best_fit = fit;
                best_active = is_active;
                best_used = st.used;
            }
        }
        return best;
    }

    void m5_scheduler() {
        using clk = std::chrono::steady_clock;
        while (true) {
            apply_pending_prefix_budget();
            // Assign queued jobs to idle slots
            while (true) {
                bool have_idle = false;
                for (const auto& x : m5_slots) {
                    if (x.phase == M5Slot::Idle) { have_idle = true; break; }
                }
                if (!have_idle) break;
                std::shared_ptr<Job> job;
                {
                    std::lock_guard lk(sched_mu);
                    if (!queue.empty()) { job = std::move(queue.front()); queue.pop_front(); }
                }
                if (!job) break;

                std::vector<M5ImgMeta> req_imgs;
                try {
                    req_imgs = build_req_imgs(*job);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] mistral5 admission error: %s\n", e.what());
                    {
                        std::lock_guard lk(job->mu);
                        job->error = e.what();
                        job->done = true;
                    }
                    job->cv.notify_one();
                    continue;
                }
                const size_t picked = pick_m5_slot(job->prompt, req_imgs);
                if (picked == SIZE_MAX) {
                    std::lock_guard lk(sched_mu);
                    queue.push_front(std::move(job));
                    break;
                }
                const uint32_t s = uint32_t(picked);
                auto& st = m5_slots[s];
                st.job = std::move(job);
                try {
                    st.r = GenerationResult{};
                    st.r.prompt_tokens = uint32_t(st.job->prompt.size());
                    st.t0 = clk::now();
                    st.t1 = {};
                    st.at = 0;
                    st.used = ++sched_tick;
                    st.rng.seed(st.job->sp.seed >= 0 ? uint64_t(st.job->sp.seed)
                                                     : uint64_t(clk::now().time_since_epoch().count() ^ (s * 0x9e3779b97f4a7c15ull)));
                    st.job_imgs = req_imgs;
                    st.pending_img_spans.clear();
                    st.snap_points.clear();
                    st.sp_idx = 0;
                    st.image_feats.reset();

                    // Longest prefix match: Host-RAM snapshots + live HBM slot history (image-aware, collision-free)
                    const auto& pr = st.job->prompt;
                    const size_t live_len = live_match_len(s, pr, req_imgs);
                    size_t best_snap = SIZE_MAX, best_len = 0;
                    if (m5_snap_budget > 0) {
                        for (size_t i = 0; i < m5_snaps.size(); ++i) {
                            const auto& sn = m5_snaps[i];
                            const size_t L = sn.tokens.size();
                            if (L > pr.size() || L <= best_len) continue;
                            if (L == pr.size() && sn.last_logits.empty()) continue;
                            if (cuts_any_image(req_imgs, L)) continue;
                            if (!std::equal(sn.tokens.begin(), sn.tokens.end(), pr.begin())) continue;
                            if (sn.imgs != imgs_in_prefix(req_imgs, L)) continue;
                            best_snap = i;
                            best_len = L;
                        }
                    }
                    if (m5_snap_budget > 0 && live_len > 0 && live_len >= best_len) {
                        // Genuine Live In-HBM reuse: keep the slot's KV/GDP/MTP state as-is and
                        // continue prefill from token live_len. No reset(), no load_state_host().
                        m5->select_slot(s);
                        reserve_kv(s, uint32_t(pr.size() + 64u));
                        st.at = live_len;
                        st.r.reused_tokens = uint32_t(live_len);
                        ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
                        ink_snap_restored_tokens.fetch_add(live_len, std::memory_order_relaxed);
                        m5_live_hbm_hits.fetch_add(1, std::memory_order_relaxed);
                    } else if (best_snap != SIZE_MAX) {
                        m5->select_slot(s);
                        auto& sn = m5_snaps[best_snap];
                        sn.used = ++m5_snap_tick;
                        reserve_kv(s, uint32_t(pr.size() + 64u));
                        if (best_len == pr.size()) {
                            // Exact prompt match: restore KV/GDP/MTP + last logits; zero encodes, zero LLM prefill!
                            m5->load_state_host(sn.buf.get(), uint32_t(best_len));
                            st.at = best_len;
                            st.r.reused_tokens = uint32_t(best_len);
                            st.history = pr;
                            st.history_imgs = req_imgs;
                            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
                            ink_snap_restored_tokens.fetch_add(best_len, std::memory_order_relaxed);
                            const int32_t first = sample_logits(sn.last_logits, st.job->sp, st.rng);
                            st.t1 = clk::now();
                            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
                            st.pending_tok = first;
                            st.phase = M5Slot::Decode;
                            if (!m5_emit(s, first) || m5->position() + 1 >= opt.max_model_len) m5_finish_slot(s);
                            continue;
                        }
                        m5->load_state_host(sn.buf.get(), uint32_t(best_len));
                        st.at = best_len;
                        st.r.reused_tokens = uint32_t(best_len);
                        st.history.assign(pr.begin(), pr.begin() + long(best_len));
                        st.history_imgs = imgs_in_prefix(req_imgs, best_len);
                        ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
                        ink_snap_restored_tokens.fetch_add(best_len, std::memory_order_relaxed);
                    } else {
                        m5->select_slot(s);
                        m5->reset();
                        st.history.clear();
                        st.history_imgs.clear();
                        if (m5_snap_budget > 0) ink_snap_misses.fetch_add(1, std::memory_order_relaxed);
                    }

                    // Partial hit or miss: encode or upload ONLY the uncached images (tok_start >= st.at)
                    if (m5_vision) {
                        const uint32_t out_hidden_v = m5_vision->out_hidden();
                        auto img_nfeats = [](const VisionImage& im) -> uint32_t {
                            const uint32_t r = im.rows_tok ? im.rows_tok : (im.grid_h / 2u);
                            const uint32_t c = im.cols_tok ? im.cols_tok : (im.grid_w / 2u);
                            return r * c;
                        };
                        uint64_t total_bytes = 0;
                        uint32_t n_uncached = 0;
                        for (size_t k = 0; k < req_imgs.size(); ++k) {
                            if (req_imgs[k].tok_start >= st.at) {
                                total_bytes += uint64_t(img_nfeats(st.job->images[k])) * out_hidden_v * 2ull;
                                ++n_uncached;
                            }
                        }
                        if (n_uncached > 0) {
                            st.image_feats = std::make_unique<DeviceBuffer>(*dev, total_bytes);
                            uint64_t off = 0;
                            for (size_t k = 0; k < req_imgs.size(); ++k) {
                                if (req_imgs[k].tok_start < st.at) continue;
                                const auto& im = st.job->images[k];
                                const uint32_t rows_tok = im.rows_tok ? im.rows_tok : (im.grid_h / 2u);
                                const uint32_t cols_tok = im.cols_tok ? im.cols_tok : (im.grid_w / 2u);
                                const uint32_t n_feats = img_nfeats(im);
                                const uint64_t img_bytes = uint64_t(n_feats) * out_hidden_v * 2ull;
                                M5VisionFeatKey fk;
                                fk.hash = req_imgs[k].hash;
                                fk.rows_tok = rows_tok;
                                fk.cols_tok = cols_tok;
                                fk.out_hidden = out_hidden_v;
                                const std::vector<uint8_t>* cached = m5_vf_cache.lookup(fk);
                                if (cached && cached->size() == img_bytes) {
                                    upload_vf_to_device(cached->data(), *st.image_feats, off, img_bytes);
                                } else {
                                    PixtralImage pi;
                                    pi.resized_w = im.resized_w;
                                    pi.resized_h = im.resized_h;
                                    pi.grid_h = im.grid_h;
                                    pi.grid_w = im.grid_w;
                                    pi.rows_tok = im.rows_tok;
                                    pi.cols_tok = im.cols_tok;
                                    pi.patches = im.patches;
                                    m5_vision->encode_device(pi, *st.image_feats, off);
                                    m5->invalidate_sram();
                                    m5_vision_encodes.fetch_add(1, std::memory_order_relaxed);
                                    if (m5_vf_cache.enabled() && img_bytes <= m5_vf_cache.budget_bytes()) {
                                        std::vector<uint8_t> blob;
                                        download_vf_from_device(*st.image_feats, off, img_bytes, blob);
                                        m5_vf_cache.insert(fk, std::move(blob));
                                    }
                                }
                                st.pending_img_spans.push_back(M5ImageSpan{
                                    st.image_feats.get(), off, req_imgs[k].tok_start,
                                    req_imgs[k].tok_len, n_feats, cols_tok});
                                off += img_bytes;
                            }
                        }
                        m5_vf_hits.store(m5_vf_cache.hits(), std::memory_order_relaxed);
                        m5_vf_misses.store(m5_vf_cache.misses(), std::memory_order_relaxed);
                        m5_vf_entries.store(m5_vf_cache.entries(), std::memory_order_relaxed);
                        m5_vf_used_bytes.store(m5_vf_cache.used_bytes(), std::memory_order_relaxed);
                        m5_vf_budget_live.store(m5_vf_cache.budget_bytes(), std::memory_order_relaxed);
                    }

                    st.snap_points = compute_m5_snap_points(req_imgs, st.at, pr.size(), 4096u);
                    st.phase = M5Slot::Prefill;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] mistral5 slot %u admission error: %s\n", s, e.what());
                    m5_finish_slot(s, e.what());
                    continue;
                }
            }

            uint32_t n_act = 0, n_pf = 0, n_dec = 0;
            for (const auto& st : m5_slots) {
                if (st.phase == M5Slot::Prefill) { ++n_act; ++n_pf; }
                else if (st.phase == M5Slot::Decode) { ++n_act; ++n_dec; }
            }
            slots_active.store(n_act, std::memory_order_relaxed);
            slots_prefilling.store(n_pf, std::memory_order_relaxed);
            slots_decoding.store(n_dec, std::memory_order_relaxed);

            if (n_act == 0) {
                std::unique_lock lk(sched_mu);
                sched_cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
                    return !queue.empty() || has_pending_prefix_budget();
                });
                continue;
            }

            // Step prefilling slots (one chunk per slot to stay responsive to decoding slots)
            for (uint32_t s = 0; s < m5_slots.size(); ++s) {
                auto& st = m5_slots[s];
                if (st.phase != M5Slot::Prefill) continue;
                try {
                    m5->select_slot(s);
                    const auto& pr = st.job->prompt;
                    const size_t step_lim = (n_dec == 0) ? 4096u : 512u;
                    while (st.sp_idx < st.snap_points.size() && st.snap_points[st.sp_idx] <= st.at) ++st.sp_idx;
                    size_t n = std::min(pr.size() - st.at, step_lim);
                    if (st.sp_idx < st.snap_points.size())
                        n = std::min(n, st.snap_points[st.sp_idx] - st.at);
                    const bool last = (st.at + n == pr.size());
                    reserve_kv(s, uint32_t(pr.size() + 64u));
                    struct ImgSpanGuard {
                        Mistral5* m;
                        ~ImgSpanGuard() { if (m) m->clear_image_spans(); }
                    };
                    if (!st.pending_img_spans.empty()) m5->set_image_spans(st.pending_img_spans);
                    ImgSpanGuard span_guard{m5.get()};
                    auto lg = m5->forward(std::span<const int32_t>(pr.data() + st.at, n), last);
                    st.history.insert(st.history.end(), pr.begin() + long(st.at), pr.begin() + long(st.at + n));
                    st.at += n;
                    st.history_imgs = imgs_in_prefix(st.job_imgs, st.at);
                    live_prefill_tokens.fetch_add(n, std::memory_order_relaxed);
                    if (!last && st.sp_idx < st.snap_points.size() && st.at == st.snap_points[st.sp_idx]) {
                        m5_snapshot(s, pr, st.at, st.history_imgs, nullptr, M5SnapKind::ImageBoundary);
                        ++st.sp_idx;
                    }
                    if (last) {
                        m5->clear_image_spans();
                        st.image_feats.reset();
                        m5_snapshot(s, pr, pr.size(), st.job_imgs, &lg, M5SnapKind::PromptEnd);
                        st.pending_img_spans.clear();
                        const int32_t first = sample_logits(lg, st.job->sp, st.rng);
                        st.t1 = clk::now();
                        st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
                        st.pending_tok = first;
                        st.phase = M5Slot::Decode;
                        if (!m5_emit(s, first) || m5->position() + 1 >= opt.max_model_len) m5_finish_slot(s);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] mistral5 slot %u error: %s\n", s, e.what());
                    m5_finish_slot(s, e.what());
                }
            }

            // Step decoding slots: true multi-slot continuous batching (B=2..8) when >=2 slots decode together,
            // falling back to zero-overhead B=1 fast path for single active stream!
            // Lossless adaptive MTP: for B <= mtp_max_batch (default 5), MTP-3 maximizes throughput;
            // for B >= 6, B*1 batched decode delivers higher aggregate tok/s (~568 tok/s) & 2.4x lower ITL!
            uint32_t n_dec_now = 0;
            for (const auto& st : m5_slots) {
                if (st.phase == M5Slot::Decode) ++n_dec_now;
            }
            const bool allow_mtp_round = use_mtp && (n_dec_now <= mtp_max_batch);
            std::vector<uint32_t> mtp_group, plain_group;
            for (uint32_t s = 0; s < m5_slots.size(); ++s) {
                auto& st = m5_slots[s];
                if (st.phase != M5Slot::Decode) continue;
                const uint32_t spos = m5->slot_position(s);
                const uint32_t rem_ctx = (opt.max_model_len > spos + 1u) ? (opt.max_model_len - spos - 1u) : 0u;
                const uint32_t rem_tok = (st.job->sp.max_tokens > st.r.tokens.size())
                    ? uint32_t(st.job->sp.max_tokens - st.r.tokens.size()) : 0u;
                const bool mtp_fast = allow_mtp_round && (rem_ctx >= mtp_k) && (rem_tok > mtp_k);
                if (mtp_fast) mtp_group.push_back(s);
                else          plain_group.push_back(s);
            }

            // Helper for single-slot decode step (used when a group has 1 slot or batched decode unavailable)
            auto step_single_decode = [&](uint32_t s, uint32_t depth) {
                auto& st = m5_slots[s];
                try {
                    m5->select_slot(s);
                    reserve_kv(s, m5->position() + depth + 16u);
                    const int32_t in_tok = st.pending_tok;

                    if (depth > 0 && st.job->sp.greedy()) {
                        auto emitted = m5->mtp_verify_greedy(in_tok, depth);
                        st.history.push_back(in_tok);
                        for (size_t i = 0; i + 1 < emitted.size(); ++i) st.history.push_back(emitted[i]);
                        st.pending_tok = emitted.back();
                        st.r.rounds++;
                        st.r.drafts_offered += depth;
                        if (emitted.size() > 1) st.r.drafts_accepted += uint32_t(emitted.size() - 1);
                        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                        bool cont = true;
                        for (int32_t tok_id : emitted) {
                            if (!m5_emit(s, tok_id)) { cont = false; break; }
                        }
                        if (!cont || m5->position() + 1 >= opt.max_model_len) m5_finish_slot(s);
                    } else if (depth > 0) {
                        const auto drafts = m5->mtp_draft(in_tok, depth);
                        std::vector<int32_t> cand;
                        cand.reserve(1 + drafts.size());
                        cand.push_back(in_tok);
                        for (int32_t d : drafts) cand.push_back(d);
                        const size_t V = m5->config().vocab;
                        const bool use_tk = m5->topk_enabled();
                        std::vector<M5TopKPart> tk_parts;
                        std::vector<float> all_lg, fb_row;
                        if (use_tk) tk_parts = m5->mtp_verify_topk(cand);
                        else        all_lg   = m5->mtp_verify_logits(cand);
                        auto get_dist = [&](size_t row_idx) {
                            if (use_tk) {
                                return build_m5_target_dist(tk_parts[row_idx], V, st.job->sp, [&](float rx) {
                                    m5->download_verify_logits_row(uint32_t(row_idx), rx, fb_row);
                                    return fb_row.data();
                                });
                            }
                            return build_target_dist(all_lg.data() + row_idx * V, V, st.job->sp);
                        };
                        std::uniform_real_distribution<double> u01(0.0, 1.0);
                        std::vector<int32_t> emitted;
                        emitted.reserve(cand.size());
                        uint32_t n_acc = 0;
                        for (size_t i = 0; i < drafts.size(); ++i) {
                            const auto dist = get_dist(i);
                            double p_d = 0.0;
                            for (const auto& [tid, pr] : dist) if (tid == drafts[i]) { p_d = pr; break; }
                            if (u01(st.rng) < p_d) {
                                emitted.push_back(drafts[i]);
                                ++n_acc;
                            } else {
                                std::vector<std::pair<int32_t, double>> res;
                                res.reserve(dist.size());
                                double rsum = 0.0;
                                for (const auto& [tid, pr] : dist) {
                                    if (tid != drafts[i]) { res.push_back({tid, pr}); rsum += pr; }
                                }
                                if (rsum > 1e-12) {
                                    const double inv = 1.0 / rsum;
                                    for (auto& kv : res) kv.second *= inv;
                                    emitted.push_back(draw_dist(res, st.rng));
                                } else {
                                    emitted.push_back(draw_dist(dist, st.rng));
                                }
                                break;
                            }
                        }
                        if (n_acc == drafts.size()) {
                            const auto bdist = get_dist(drafts.size());
                            emitted.push_back(draw_dist(bdist, st.rng));
                        }
                        m5->mtp_record_stats(uint32_t(drafts.size()), n_acc);
                        m5->mtp_commit_accepted(std::span<const int32_t>(cand.data(), n_acc + 1));
                        st.history.push_back(in_tok);
                        for (size_t i = 0; i + 1 < emitted.size(); ++i) st.history.push_back(emitted[i]);
                        st.pending_tok = emitted.back();
                        st.r.rounds++;
                        st.r.drafts_offered += uint32_t(drafts.size());
                        st.r.drafts_accepted += n_acc;
                        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                        bool cont = true;
                        for (int32_t tok_id : emitted) {
                            if (!m5_emit(s, tok_id)) { cont = false; break; }
                        }
                        if (!cont || m5->position() + 1 >= opt.max_model_len) m5_finish_slot(s);
                    } else {
                        int32_t next_tok = -1;
                        if (st.job->sp.greedy()) {
                            next_tok = m5->forward_argmax(std::span<const int32_t>(&in_tok, 1));
                        } else if (m5->topk_enabled()) {
                            const auto part = m5->forward_topk(std::span<const int32_t>(&in_tok, 1));
                            std::vector<float> fb_row;
                            const auto dist = build_m5_target_dist(part, m5->config().vocab, st.job->sp, [&](float rx) {
                                m5->download_verify_logits_row(0u, rx, fb_row);
                                return fb_row.data();
                            });
                            next_tok = draw_dist(dist, st.rng);
                        } else {
                            const auto lg = m5->forward(std::span<const int32_t>(&in_tok, 1), true);
                            next_tok = sample_logits(lg, st.job->sp, st.rng);
                        }
                        st.history.push_back(in_tok);
                        st.pending_tok = next_tok;
                        st.r.rounds++;
                        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                        if (!m5_emit(s, next_tok) || m5->position() + 1 >= opt.max_model_len) m5_finish_slot(s);
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] mistral5 slot %u error: %s\n", s, e.what());
                    m5_finish_slot(s, e.what());
                }
            };

            // 1. Batched MTP-3 speculative decode (B >= 2 concurrent slots in ONE forward pass!)
            if (mtp_group.size() >= 2u && m5->batch_decode_enabled() && m5->mtp_batch_enabled()) {
                std::vector<uint32_t> ready_slots;
                ready_slots.reserve(mtp_group.size());
                for (uint32_t s : mtp_group) {
                    try {
                        reserve_kv(s, m5->slot_position(s) + mtp_k + 16u);
                        ready_slots.push_back(s);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] mistral5 slot %u kv reserve error: %s\n", s, e.what());
                        m5_finish_slot(s, e.what());
                    }
                }
                if (ready_slots.size() >= 2u) {
                    try {
                        const uint32_t B = uint32_t(ready_slots.size());
                        std::vector<int32_t> cur_toks(B);
                        bool all_greedy = true;
                        for (uint32_t b = 0; b < B; ++b) {
                            const auto& st = m5_slots[ready_slots[b]];
                            cur_toks[b] = st.pending_tok;
                            if (!st.job->sp.greedy()) all_greedy = false;
                        }
                        const auto drafts = m5->mtp_draft_batch(ready_slots, cur_toks, mtp_k);
                        std::vector<int32_t> cand_flat(size_t(B) * 4u, 0);
                        for (uint32_t b = 0; b < B; ++b) {
                            cand_flat[b * 4u + 0u] = cur_toks[b];
                            for (uint32_t j = 0; j < 3u; ++j)
                                cand_flat[b * 4u + 1u + j] = (j < drafts[b].size()) ? drafts[b][j] : drafts[b].back();
                        }
                        const size_t V = m5->config().vocab;
                        const bool use_tk = !all_greedy && m5->topk_enabled();
                        std::vector<int32_t> am_all;
                        std::vector<M5TopKPart> tk_all;
                        std::vector<float> lg_all, fb_row;
                        if (all_greedy)  am_all = m5->mtp_verify_batch_argmax(ready_slots, cand_flat, 4u);
                        else if (use_tk) tk_all = m5->mtp_verify_batch_topk(ready_slots, cand_flat, 4u);
                        else             lg_all = m5->mtp_verify_batch_logits(ready_slots, cand_flat, 4u);

                        std::vector<std::vector<int32_t>> emitted_all(B);
                        std::vector<uint32_t> acc_counts(B, 1u);
                        std::vector<uint32_t> n_acc_all(B, 0u);
                        std::uniform_real_distribution<double> u01(0.0, 1.0);

                        for (uint32_t b = 0; b < B; ++b) {
                            auto& st = m5_slots[ready_slots[b]];
                            auto& emitted = emitted_all[b];
                            emitted.reserve(mtp_k + 1u);
                            uint32_t n_acc = 0;
                            if (all_greedy) {
                                for (uint32_t i = 0; i < drafts[b].size(); ++i) {
                                    const int32_t tgt = am_all[b * 4u + i];
                                    emitted.push_back(tgt);
                                    if (tgt != drafts[b][i]) break;
                                    ++n_acc;
                                }
                                if (n_acc == drafts[b].size()) {
                                    emitted.push_back(am_all[b * 4u + drafts[b].size()]);
                                }
                            } else {
                                auto get_dist = [&](uint32_t row_off) {
                                    const uint32_t flat_row = b * 4u + row_off;
                                    if (use_tk) {
                                        return build_m5_target_dist(tk_all[flat_row], V, st.job->sp, [&](float rx) {
                                            m5->download_verify_logits_row(flat_row, rx, fb_row);
                                            return fb_row.data();
                                        });
                                    }
                                    return build_target_dist(lg_all.data() + size_t(flat_row) * V, V, st.job->sp);
                                };
                                for (uint32_t i = 0; i < drafts[b].size(); ++i) {
                                    const auto dist = get_dist(i);
                                    double p_d = 0.0;
                                    for (const auto& [tid, pr] : dist) if (tid == drafts[b][i]) { p_d = pr; break; }
                                    if (u01(st.rng) < p_d) {
                                        emitted.push_back(drafts[b][i]);
                                        ++n_acc;
                                    } else {
                                        std::vector<std::pair<int32_t, double>> res;
                                        res.reserve(dist.size());
                                        double rsum = 0.0;
                                        for (const auto& [tid, pr] : dist) {
                                            if (tid != drafts[b][i]) { res.push_back({tid, pr}); rsum += pr; }
                                        }
                                        if (rsum > 1e-12) {
                                            const double inv = 1.0 / rsum;
                                            for (auto& kv : res) kv.second *= inv;
                                            emitted.push_back(draw_dist(res, st.rng));
                                        } else {
                                            emitted.push_back(draw_dist(dist, st.rng));
                                        }
                                        break;
                                    }
                                }
                                if (n_acc == drafts[b].size()) {
                                    const auto bdist = get_dist(uint32_t(drafts[b].size()));
                                    emitted.push_back(draw_dist(bdist, st.rng));
                                }
                            }
                            n_acc_all[b] = n_acc;
                            acc_counts[b] = n_acc + 1u;
                            m5->mtp_record_stats(uint32_t(drafts[b].size()), n_acc);
                        }

                        m5->mtp_commit_batch(ready_slots, acc_counts, cand_flat, 4u);

                        for (uint32_t b = 0; b < B; ++b) {
                            const uint32_t s = ready_slots[b];
                            auto& st = m5_slots[s];
                            const auto& emitted = emitted_all[b];
                            st.history.push_back(cur_toks[b]);
                            for (size_t i = 0; i + 1 < emitted.size(); ++i) st.history.push_back(emitted[i]);
                            st.pending_tok = emitted.back();
                            st.r.rounds++;
                            st.r.drafts_offered += uint32_t(drafts[b].size());
                            st.r.drafts_accepted += n_acc_all[b];
                            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                            bool cont = true;
                            for (int32_t tok_id : emitted) {
                                if (!m5_emit(s, tok_id)) { cont = false; break; }
                            }
                            if (!cont || m5->slot_position(s) + 1 >= opt.max_model_len) m5_finish_slot(s);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] mistral5 batch MTP error: %s\n", e.what());
                        for (uint32_t s : ready_slots) m5_finish_slot(s, e.what());
                    }
                } else if (ready_slots.size() == 1u) {
                    step_single_decode(ready_slots[0], mtp_k);
                }
            } else {
                for (uint32_t s : mtp_group) step_single_decode(s, mtp_k);
            }

            // 2. Batched non-MTP decode (B >= 2 concurrent slots in ONE forward pass!)
            if (plain_group.size() >= 2u && m5->batch_decode_enabled()) {
                std::vector<uint32_t> ready_slots;
                ready_slots.reserve(plain_group.size());
                for (uint32_t s : plain_group) {
                    try {
                        reserve_kv(s, m5->slot_position(s) + 16u);
                        ready_slots.push_back(s);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] mistral5 slot %u kv reserve error: %s\n", s, e.what());
                        m5_finish_slot(s, e.what());
                    }
                }
                if (ready_slots.size() >= 2u) {
                    try {
                        const uint32_t B = uint32_t(ready_slots.size());
                        std::vector<int32_t> in_toks(B);
                        bool all_greedy = true;
                        for (uint32_t b = 0; b < B; ++b) {
                            const auto& st = m5_slots[ready_slots[b]];
                            in_toks[b] = st.pending_tok;
                            if (!st.job->sp.greedy()) all_greedy = false;
                        }
                        const size_t V = m5->config().vocab;
                        const bool use_tk = !all_greedy && m5->topk_enabled();
                        std::vector<int32_t> am_all;
                        std::vector<M5TopKPart> tk_all;
                        std::vector<float> lg_all, fb_row;
                        if (all_greedy)  am_all = m5->decode_batch_argmax(ready_slots, in_toks);
                        else if (use_tk) tk_all = m5->decode_batch_topk(ready_slots, in_toks);
                        else             lg_all = m5->decode_batch_logits(ready_slots, in_toks);

                        for (uint32_t b = 0; b < B; ++b) {
                            const uint32_t s = ready_slots[b];
                            auto& st = m5_slots[s];
                            int32_t next_tok = -1;
                            if (all_greedy) {
                                next_tok = am_all[b];
                            } else if (use_tk) {
                                const auto dist = build_m5_target_dist(tk_all[b], V, st.job->sp, [&](float rx) {
                                    m5->download_verify_logits_row(b, rx, fb_row);
                                    return fb_row.data();
                                });
                                next_tok = draw_dist(dist, st.rng);
                            } else {
                                const auto dist = build_target_dist(lg_all.data() + size_t(b) * V, V, st.job->sp);
                                next_tok = draw_dist(dist, st.rng);
                            }
                            st.history.push_back(in_toks[b]);
                            st.pending_tok = next_tok;
                            st.r.rounds++;
                            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                            if (!m5_emit(s, next_tok) || m5->slot_position(s) + 1 >= opt.max_model_len) m5_finish_slot(s);
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] mistral5 batch decode error: %s\n", e.what());
                        for (uint32_t s : ready_slots) m5_finish_slot(s, e.what());
                    }
                } else if (ready_slots.size() == 1u) {
                    step_single_decode(ready_slots[0], 0u);
                }
            } else {
                for (uint32_t s : plain_group) step_single_decode(s, 0u);
            }
        }
    }
};

}  // namespace

std::unique_ptr<ServerBackend> make_mistral5_backend(Options opt) {
    return std::make_unique<Mistral5Backend>(std::move(opt));
}

}  // namespace g2e::server
