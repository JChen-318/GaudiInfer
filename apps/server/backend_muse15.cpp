// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B (+ DFlash2-b16) OpenAI-compatible HTTP server backend.
// 100% isolated module: zero cross-model includes.
#include "common.hpp"

#include "g2e/muse15.hpp"
#include "g2e/muse15_dflash2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace g2e::server {
namespace {

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string esc_text(const std::string& v) {
    std::string s = replace_all(v, "<|", "< |");
    s = replace_all(s, "<image>", "< image>");
    s = replace_all(s, "<video>", "< video>");
    return s;
}

std::string esc_header(const std::string& v) {
    std::string s = esc_text(v);
    s = replace_all(s, "\r", " ");
    s = replace_all(s, "\n", " ");
    return s;
}

std::string esc_attr(const std::string& v) {
    std::string s = esc_header(v);
    s = replace_all(s, "&", "&amp;");
    s = replace_all(s, "\"", "&quot;");
    s = replace_all(s, "'", "&#39;");
    s = replace_all(s, "<", "&lt;");
    s = replace_all(s, ">", "&gt;");
    return s;
}

std::string render_content(const ojson& content) {
    if (content.is_string()) return esc_text(content.get<std::string>());
    if (!content.is_array()) return "";
    std::string out;
    for (const auto& part : content) {
        const std::string pt = part.value("type", "");
        if (pt == "image" || pt == "input_image" || pt == "image_url") out += "<|patch|>";
        else if (pt == "video" || pt == "input_video" || pt == "video_url") out += "<|video|>";
        else if (pt == "text" || pt == "input_text" || pt == "output_text")
            out += esc_text(part.value("text", ""));
    }
    return out;
}

std::string render_atem(const ojson& tc) {
    const auto& fn = tc.contains("function") ? tc["function"] : tc;
    const std::string name = fn.value("name", "");
    ojson args = ojson::object();
    if (fn.contains("arguments")) {
        if (fn["arguments"].is_object()) args = fn["arguments"];
        else if (fn["arguments"].is_string()) {
            auto p = ojson::parse(fn["arguments"].get<std::string>(), nullptr, false);
            if (!p.is_discarded() && p.is_object()) args = p;
        }
    }
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(name) + "\">\n";
    for (const auto& [k, v] : args.items()) {
        out += "<atem:parameter name=\"" + esc_attr(k) + "\">";
        if (v.is_boolean()) out += v.get<bool>() ? "true" : "false";
        else if (v.is_null()) out += "null";
        else if (v.is_object() || v.is_array()) out += esc_text(v.dump());
        else if (v.is_string()) out += esc_text(v.get<std::string>());
        else out += esc_text(v.dump());
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

std::string fn_line(const std::string& name, const ojson& fn, bool deferred) {
    std::string desc = fn.contains("description") && fn["description"].is_string()
                           ? fn["description"].get<std::string>()
                           : "";
    if (deferred) {
        desc = (desc.empty() ? "" : (desc + " ")) + "[deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + esc_text(ojson(name).dump()) +
               ", \"description\": " + esc_text(ojson(desc).dump()) + ", \"defer_loading\": true}";
    }
    ojson p = (fn.contains("parameters") && fn["parameters"].is_object()) ? fn["parameters"] : ojson::object();
    std::string p_str;
    if (p.empty()) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else {
        if (!p.contains("additionalProperties")) p["additionalProperties"] = false;
        p_str = p.dump();
    }
    return "\n{\"name\": " + esc_text(ojson(name).dump()) +
           ", \"description\": " + esc_text(ojson(desc).dump()) +
           ", \"parameters\": " + esc_text(p_str) + "}";
}

std::string render_tool_defs(const ojson& tools) {
    std::string out =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n";
    std::string meta, fns;
    bool loose = false;
    for (const auto& tool : tools) {
        if (tool.is_object() && tool.value("type", "") == "namespace") {
            const bool ns_def = tool.value("defer_loading", false);
            std::string ns_desc = tool.value("description", "");
            if (ns_def) ns_desc = (ns_desc.empty() ? "" : (ns_desc + " ")) + "[deferred: use tool_search to discover functions]";
            const std::string ns_name = tool.value("name", "");
            meta += "\n{\"name\": " + esc_text(ojson(ns_name).dump()) +
                    ", \"description\": " + esc_text(ojson(ns_desc).dump()) +
                    (ns_def ? ", \"has_deferred_functions\": true}" : "}");
            const ojson members = (tool.contains("tools") && tool["tools"].is_array()) ? tool["tools"] : ojson::array();
            bool has_t = false, has_f = false;
            for (const auto& m : members) {
                const auto& mfn = m.contains("function") ? m["function"] : m;
                if (mfn.contains("defer_loading") && mfn["defer_loading"].is_boolean()) {
                    if (mfn["defer_loading"].get<bool>()) has_t = true;
                    else has_f = true;
                } else {
                    has_t = true;
                }
            }
            for (const auto& m : members) {
                const auto& mfn = m.contains("function") ? m["function"] : m;
                const bool eager = has_t && has_f && mfn.contains("defer_loading") &&
                                   mfn["defer_loading"].is_boolean() && !mfn["defer_loading"].get<bool>();
                if (!ns_def || eager) {
                    const bool def = ns_def ? !eager : mfn.value("defer_loading", false);
                    fns += fn_line(ns_name + "." + mfn.value("name", ""), mfn, def);
                }
            }
        } else {
            const auto& fn = tool.contains("function") ? tool["function"] : tool;
            if (!loose) { meta += "\n{\"name\": \"\", \"description\": \"\"}"; loose = true; }
            fns += fn_line(fn.value("name", ""), fn, fn.value("defer_loading", false));
        }
    }
    out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
    out +=
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

std::string render_valid_recipients(const ojson& tools) {
    std::vector<std::string> rec = {"\"self\"", "\"commentary\""};
    std::string out = "Use the appropriate recipient for each message:\n\n"
                      "- \"self\": private reasoning and tool planning.\n"
                      "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (tools.is_array() && !tools.empty()) {
        std::set<std::string> names;
        std::string first;
        for (const auto& t : tools) {
            if (t.is_object() && t.value("type", "") == "namespace") {
                names.insert(t.value("name", "") + ".*");
            } else if (first.empty()) {
                const auto& fn = t.contains("function") ? t["function"] : t;
                first = fn.value("name", "");
                names.insert("[func_name] (e.g., " + first + ")");
            }
        }
        for (const auto& n : names) rec.push_back("\"" + esc_header(n) + "\"");
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    rec.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ";
    for (size_t i = 0; i < rec.size(); ++i) {
        if (i) out += ", ";
        out += rec[i];
    }
    out += ".";
    return out;
}

std::string today_utc() {
    std::time_t now = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&now, &tm);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
    return buf;
}

class Muse15Backend final : public ServerBackend {
public:
    explicit Muse15Backend(Options opt_in) : ServerBackend(std::move(opt_in)) {}

    void load() override { load_m15(); }
    bool is_muse15() const override { return true; }
    bool has_vision() const override { return false; }
    VisionImage preprocess_rgb(const uint8_t*, int, int) const override {
        throw HttpError(400, "Muse 1.5 vision encoder is not loaded");
    }
    int32_t image_token() const override { return 200018; }

    // Exact match to /mnt/sas/models/Muse-Glimmer-1.5-30B/chat_template.jinja
    std::string render_chat(const ojson& vars) const override {
        const auto& msgs = vars.at("messages");
        const bool add_gen = vars.value("add_generation_prompt", true);
        std::string effort = vars.value("reasoning_effort", std::string("xhigh"));
        int strength = 512;
        if (effort == "low") strength = 8;
        else if (effort == "medium") strength = 32;
        else if (effort == "high") strength = 256;

        std::string instructions;
        size_t start_idx = 0;
        if (msgs.is_array() && !msgs.empty()) {
            const std::string r0 = msgs[0].value("role", "");
            if (r0 == "system" || r0 == "developer") {
                instructions = render_content(msgs[0].value("content", ojson("")));
                instructions = replace_all(instructions, "Reasoning effort", "Reasoning strength");
                instructions = replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
                instructions = replace_all(instructions, "reasoning effort", "reasoning strength");
                instructions = replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
                start_idx = 1;
            }
        }
        const ojson tools = (vars.contains("tools") && vars["tools"].is_array()) ? vars["tools"] : ojson();
        std::vector<std::string> sys_parts = {
            "You are an open source large language model trained by Meta Superintelligence Labs",
            "Knowledge cutoff: 2026-02-28.",
            "Current date: " + today_utc() + "."
        };
        if (!instructions.empty()) sys_parts.push_back(instructions);
        if (!tools.empty()) sys_parts.push_back(render_tool_defs(tools));
        std::string lower_inst = instructions;
        std::transform(lower_inst.begin(), lower_inst.end(), lower_inst.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        if (lower_inst.find("reasoning strength:") == std::string::npos) {
            sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
        }
        sys_parts.push_back(render_valid_recipients(tools));

        std::string out = "<|begin_of_text|><|start|>system<|message|>";
        for (size_t i = 0; i < sys_parts.size(); ++i) {
            if (i) out += "\n\n";
            out += sys_parts[i];
        }
        out += "<|eot|>";

        const size_t n = msgs.size();
        for (size_t i = start_idx; i < n; ++i) {
            const auto& m = msgs[i];
            const std::string role = m.value("role", "");
            const std::string end_tok = (i + 1 < n && msgs[i + 1].value("role", "") == role) ? "<|eom|>" : "<|eot|>";
            if (role == "system" || role == "developer") {
                out += "<|start|>" + role + "<|message|>" + render_content(m.value("content", ojson(""))) + "<|eot|>";
            } else if (role == "user") {
                out += "<|start|>user<|message|>" + render_content(m.value("content", ojson(""))) + "<|eot|>";
            } else if (role == "tool") {
                std::string tname = m.value("name", "");
                if (tname.empty() && m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    const std::string tcid = m["tool_call_id"].get<std::string>();
                    // Search backwards from preceding messages only: a tool output at index i can only
                    // belong to an earlier assistant tool_call, never a future turn (prevents prefix
                    // invalidation if historical messages contain duplicate tool_call_ids like "call_1").
                    for (size_t j = i; j-- > 0 && tname.empty();) {
                        const auto& pm = msgs[j];
                        if (pm.contains("tool_calls") && pm["tool_calls"].is_array()) {
                            for (const auto& tc : pm["tool_calls"]) {
                                if (tc.value("id", "") == tcid && tc.contains("function")) {
                                    tname = tc["function"].value("name", "");
                                    if (!tname.empty()) break;
                                }
                            }
                        }
                    }
                    if (tname.empty()) tname = tcid;
                }
                out += "<|start|>tool " + esc_header(tname) + "<|message|><tool_output name=\"" + esc_attr(tname) + "\">\n";
                out += render_content(m.value("content", ojson(""))) + "\n</tool_output><|eot|>";
            } else if (role == "assistant") {
                std::string reasoning;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string())
                    reasoning = m["reasoning_content"].get<std::string>();
                else if (m.contains("reasoning") && m["reasoning"].is_string())
                    reasoning = m["reasoning"].get<std::string>();
                if (!reasoning.empty()) {
                    out += "<|start|>assistant to=self<|message|>" + esc_text(reasoning) + "<|eom|>";
                }
                const std::string body = m.contains("content") && !m["content"].is_null()
                                             ? render_content(m["content"])
                                             : "";
                if (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) {
                    if (!body.empty()) {
                        out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                    }
                    const auto& tcs = m["tool_calls"];
                    for (size_t k = 0; k < tcs.size(); ++k) {
                        const auto& fn = tcs[k].contains("function") ? tcs[k]["function"] : tcs[k];
                        out += "<|start|>assistant to=" + esc_header(fn.value("name", "")) + "<|message|>";
                        out += render_atem(tcs[k]);
                        out += (k + 1 == tcs.size()) ? end_tok : "<|eom|>";
                    }
                } else if (!body.empty() || reasoning.empty()) {
                    const std::string rec = m.value("recipient", "user");
                    const bool end_turn = (rec == "user");
                    out += "<|start|>assistant to=" + esc_header(rec) + "<|message|>" + body + (end_turn ? "<|eot|>" : "<|eom|>");
                }
            }
        }
        if (add_gen) out += "<|start|>assistant";
        return out;
    }

    void fill_stats(ojson& j) override {
        j["slots"] = {{"total", 1}, {"active", slots_active.load()},
                      {"decoding", slots_decoding.load(std::memory_order_relaxed)},
                      {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
                      {"queued", queued()},
                      {"kv_used_gib", double(kv_used.load()) / (1ull << 30)},
                      {"kv_budget_gib", double(kv_budget) / (1ull << 30)},
                      {"kv_evictions", kv_evictions.load()},
                      {"kv_budget_tokens", m15_kv_budget_tokens},
                      {"device_free_gib", double(device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)},
                      {"device_total_gib", double(device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)}};
        j["engine"] = "muse15-direct-fp8";
        j["drafter"] = (df2 && df2->ready() && use_spec) ? "dflash2-b16-fp8" : "none";
        j["prefix_cache"] = {{"host_gib", 0.0}, {"host_budget_gib", 0.0}, {"disk_gib", 0.0},
                             {"spare_pinned_gib", 0.0},
                             {"chunks", swa_ckpts_.size()}, {"snapshots", resident_tokens_.empty() ? 0 : 1},
                             {"hits", pc_hits_.load(std::memory_order_relaxed)},
                             {"misses", pc_misses_.load(std::memory_order_relaxed)},
                             {"restored_tokens", pc_restored_tokens_.load(std::memory_order_relaxed)}};
    }

    ojson prefix_budget_response(double) override {
        return {{"ok", true}, {"host_budget_gib", 0.0}, {"host_gib", 0.0},
                {"spare_pinned_gib", 0.0}, {"chunks", 0}, {"snapshots", 0}};
    }

    std::string banner_suffix() const override {
        if (df2 && df2->ready() && use_spec) {
            return df2->vc_enabled() ? ", Muse 1.5 30B FP8 + DFlash2-b16 + VeriCompact" : ", Muse 1.5 30B FP8 + DFlash2-b16";
        }
        return ", Muse 1.5 30B FP8";
    }

private:
    std::unique_ptr<Muse15> m15;
    std::unique_ptr<Muse15DFlash2> df2;
    std::unique_ptr<DeviceBuffer> taps_buf;
    bool use_spec = false;
    bool prefix_cache_enabled_ = true;
    uint64_t m15_kv_budget_tokens = 0;
    // In-HBM lossless hybrid SWA + Full-Attention LCP prefix reuse state:
    // - Global 13 layers & VC DF2 5 layers are linear [0, 262144) and NEVER overwritten.
    // - Local 39 SWA layers use a 4096-row circular ring (sw=2048); we keep up to max_swa_ckpts_
    //   fast D2D ring checkpoints (78 MiB each, ~0.1 ms copy) in HBM so rollbacks >2048 tokens
    //   (like vLLM Hybrid SWA KV manager) still restore the nearest checkpoint losslessly!
    struct SwaCkpt {
        uint32_t pos = 0;
        uint32_t ring_hi = 0;
        std::unique_ptr<DeviceBuffer> buf;
    };
    std::vector<int32_t> resident_tokens_;
    uint32_t resident_df2_pos_ = 0;
    uint32_t resident_ring_hi_ = 0;
    std::vector<SwaCkpt> swa_ckpts_;
    std::vector<std::unique_ptr<DeviceBuffer>> swa_pool_;
    size_t max_swa_ckpts_ = 48;
    uint64_t swa_ring_bytes_ = 0;
    std::atomic<uint64_t> pc_hits_{0}, pc_misses_{0}, pc_restored_tokens_{0};

    static uint32_t round_tb(uint32_t n) {
        for (uint32_t b : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
            if (n <= b) return b;
        }
        return 2048u;
    }

    void clear_resident_prefix() {
        resident_tokens_.clear();
        resident_df2_pos_ = 0;
        resident_ring_hi_ = 0;
        for (auto& ck : swa_ckpts_) {
            if (ck.buf) swa_pool_.push_back(std::move(ck.buf));
        }
        swa_ckpts_.clear();
    }

    void truncate_swa_ckpts(uint32_t max_pos) {
        while (!swa_ckpts_.empty() && swa_ckpts_.back().pos > max_pos) {
            if (swa_ckpts_.back().buf) swa_pool_.push_back(std::move(swa_ckpts_.back().buf));
            swa_ckpts_.pop_back();
        }
    }

    void save_swa_ckpt(uint32_t pos, uint32_t ring_hi) {
        if (!prefix_cache_enabled_ || max_swa_ckpts_ == 0 || swa_ring_bytes_ == 0 || pos < 2048u) return;
        if (!swa_ckpts_.empty() && swa_ckpts_.back().pos == pos) return;
        std::unique_ptr<DeviceBuffer> buf;
        if (!swa_pool_.empty()) {
            buf = std::move(swa_pool_.back());
            swa_pool_.pop_back();
        } else if (swa_ckpts_.size() < max_swa_ckpts_) {
            buf = std::make_unique<DeviceBuffer>(*dev, swa_ring_bytes_);
        } else {
            // Recycle the checkpoint with the smallest gap to its neighbors (keeps coverage uniform!)
            size_t victim = 1;
            uint32_t best_gap = UINT32_MAX;
            for (size_t i = 1; i + 1 < swa_ckpts_.size(); ++i) {
                const uint32_t gap = swa_ckpts_[i + 1].pos - swa_ckpts_[i - 1].pos;
                if (gap < best_gap) { best_gap = gap; victim = i; }
            }
            buf = std::move(swa_ckpts_[victim].buf);
            swa_ckpts_.erase(swa_ckpts_.begin() + long(victim));
        }
        m15->save_local_rings_dev(*buf);
        swa_ckpts_.push_back({pos, ring_hi, std::move(buf)});
    }

    std::string snippet_around(const std::vector<int32_t>& toks, size_t at) const {
        if (!tok || toks.empty()) return "";
        const size_t beg = (at > 4) ? (at - 4) : 0;
        const size_t end = std::min(toks.size(), at + 8);
        std::string s = tok->decode(std::span<const int32_t>(toks.data() + beg, end - beg), false);
        for (char& ch : s) if (ch == '\n' || ch == '\r') ch = ' ';
        if (s.size() > 96) s.resize(96);
        return s;
    }

    void load_m15() {
        opt.max_model_len = std::max<uint32_t>(4096u, (opt.max_model_len + 2047u) / 2048u * 2048u);
        opt.slots = 1;
        tok = std::make_unique<Tokenizer>(opt.model_dir + "/tokenizer.json");
        // Official Muse-Glimmer-1.5-30B generation_config.json defaults
        gen_defaults["temperature"] = 1.0;
        gen_defaults["top_p"] = 0.95;
        gen_defaults["top_k"] = 64;

        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const auto up = target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] muse15 target %.2f GiB in %.1f s\n", up.gib, up.seconds);

        // Preallocate up to max_model_len (capped at 262K: FP8 KV is only ~1.74 GiB) to avoid mid-stream reallocs.
        const uint32_t init_cap = std::min<uint32_t>(opt.max_model_len, 262144u);
        m15 = std::make_unique<Muse15>(*dev, *stream, *target, opt.max_model_len, 1u, init_cap);
        if (!m15->ready()) throw std::runtime_error("Muse15Direct failed to initialize");
        eos = m15->config().eos_token_ids;

        if (!opt.draft_pack.empty() && opt.spec_mode != "off") {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto dup = draft->upload(*dev, *stream);
            std::fprintf(stderr, "[g2e] muse15_df2 draft %.2f GiB in %.1f s\n", dup.gib, dup.seconds);
            const char* ob_env = std::getenv("G2E_M15_DF2_ONE_BASED");
            const bool one_based_taps = ob_env ? (std::atoi(ob_env) != 0) : false;
            df2 = std::make_unique<Muse15DFlash2>(*dev, *stream, m15->direct().runtime(), *draft,
                                                  m15->embed_addr(), m15->lm_head_addr(), one_based_taps, 1u);
            if (!df2->ready()) throw std::runtime_error("Muse15DFlash2 failed to initialize");
            m15->set_tap_layers(df2->tap_layers());
            if (df2->has_fp8_lm_head() && !(std::getenv("G2E_M15_BF16_LM") && std::atoi(std::getenv("G2E_M15_BF16_LM")) != 0)) {
                m15->direct().set_fp8_lm_head(df2->lm_f8_q_addr(), df2->lm_f8_s_addr());
                std::fprintf(stderr, "[g2e] muse15 target FP8 lm_head enabled (reusing df2 quantized head)\n");
            }
            use_spec = true;
            const char* vc_env = std::getenv("G2E_M15_VC");
            // VeriCompact default ON (A/B verified: +40..+180% long-context tok/s, flat short-context); G2E_M15_VC=0 disables.
            if (!vc_env || std::atoi(vc_env) != 0) {
                m15->direct().enable_vc_capture(true);
                if (m15->direct().vc_enabled()) {
                    df2->enable_vericompact(init_cap, m15->active_k_addrs(), m15->active_global_cap(),
                                            m15->direct().vc_q_addr(), m15->direct().vc_layers());
                }
            }
            // Taps staging buffer holds up to 2048 prefill chunk rows (5 * 6656 * 2 B = 65 KiB/row -> 133 MiB)
            taps_buf = std::make_unique<DeviceBuffer>(*dev, 2048ull * 5ull * m15->config().hidden * 2ull);
        }

        // Warmup common buckets so the first user request runs at full steady-state speed!
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> warm(2048, 100);
        warm[0] = m15->config().bos_token_id;
        for (uint32_t wl : {16u, 32u, 64u, 2048u}) {
            m15->reset();
            const uint64_t tdst = taps_buf ? taps_buf->address() : 0ull;
            (void)m15->direct().run_forward(std::span<const int32_t>(warm.data(), wl), 0,
                                            m15->active_k_addrs(), m15->active_v_addrs(),
                                            m15->active_global_cap(), false, true, nullptr, tdst);
        }
        int32_t one = warm[1];
        (void)m15->direct().run_forward(std::span<const int32_t>(&one, 1), 16u,
                                        m15->active_k_addrs(), m15->active_v_addrs(),
                                        m15->active_global_cap(), false, true);
        if (use_spec && df2) {
            df2->reset_slot(0);
            df2->ingest_context(taps_buf->address(), 1u, 0);
            df2->ingest_context(taps_buf->address(), 16u, 0);
            Muse15DFlash2::DraftOutput wd;
            df2->draft(one, 16u, wd);
            std::array<int32_t, 16> wb{};
            wb[0] = one;
            for (int k = 0; k < 15; ++k) wb[size_t(k + 1)] = wd.draft_tokens[size_t(k)];
            std::array<int32_t, 16> wam{};
            m15->direct().run_forward(wb, 16u, m15->active_k_addrs(), m15->active_v_addrs(),
                                      m15->active_global_cap(), false, true, nullptr,
                                      taps_buf->address(), 0, wam.data());
            df2->reset_slot(0);
        }
        m15->reset();
        const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
        std::fprintf(stderr, "[g2e] muse15 warmup done in %.1f s (spec=%s)\n", warm_s, use_spec ? "dflash2-b16" : "off");

        const char* pc_env = std::getenv("G2E_M15_PREFIX_CACHE");
        prefix_cache_enabled_ = (!pc_env || std::atoi(pc_env) != 0);
        swa_ring_bytes_ = m15->local_rings_bytes();
        if (const char* ck_env = std::getenv("G2E_M15_SWA_CKPTS"); ck_env && *ck_env) {
            max_swa_ckpts_ = size_t(std::clamp(std::atoi(ck_env), 0, 128));
        }
        if (prefix_cache_enabled_) {
            std::fprintf(stderr,
                         "[g2e] muse15 hybrid in-HBM LCP prefix reuse enabled (swa_ckpts=%zu x %.0f MiB = %.2f GiB max, G2E_M15_PREFIX_CACHE=0 disables)\n",
                         max_swa_ckpts_, double(swa_ring_bytes_) / double(1ull << 20),
                         double(max_swa_ckpts_ * swa_ring_bytes_) / double(1ull << 30));
        }
        const auto info = dev->info();
        device_free_bytes.store(info.free_bytes, std::memory_order_relaxed);
        device_total_bytes.store(info.total_bytes, std::memory_order_relaxed);
        const uint64_t kv_now = m15->kv_total();
        const uint64_t avail = info.free_bytes + kv_now > kMarginBytes ? info.free_bytes + kv_now - kMarginBytes : kv_now;
        kv_budget = opt.kv_gib > 0 ? uint64_t(opt.kv_gib * double(1ull << 30)) : avail;
        kv_used.store(kv_now, std::memory_order_relaxed);
        const uint64_t per_tok_b = 13ull * 2ull * 2ull * m15->config().head_dim * 2ull;  // 13 global layers, 2 KV heads, K+V BF16
        m15_kv_budget_tokens = per_tok_b ? kv_budget / per_tok_b : 0;

        sched_thread = std::thread([this] { m15_scheduler(); });
        sched_thread.detach();
    }

    bool is_stop_tok(int32_t tok_id, const SamplingParams& sp, GenerationResult& r) const {
        if (sp.ignore_eos) return false;
        for (int32_t e : eos) if (tok_id == e) { r.stop_token = tok_id; return true; }
        for (int32_t e : sp.stop_token_ids) if (tok_id == e) { r.stop_token = tok_id; return true; }
        return false;
    }

    bool emit_tok(const std::shared_ptr<Job>& job, int32_t tok_id, GenerationResult& r) {
        if (is_stop_tok(tok_id, job->sp, r)) {
            r.finish = "stop";
            return false;
        }
        r.tokens.push_back(tok_id);
        live_decode_tokens.fetch_add(1, std::memory_order_relaxed);
        bool cancelled = false;
        {
            std::lock_guard lk(job->mu);
            job->tokens.push_back(tok_id);
            cancelled = job->cancel;
        }
        job->cv.notify_one();
        if (cancelled) { r.finish = "abort"; return false; }
        if (r.tokens.size() >= job->sp.max_tokens) { r.finish = "length"; return false; }
        return true;
    }

    int32_t prefill_with_taps(const std::vector<int32_t>& prompt, bool greedy,
                              const SamplingParams& sp, std::mt19937_64& rng,
                              uint32_t& out_reused) {
        const uint32_t T = uint32_t(prompt.size());
        m15->ensure_capacity(T + sp.max_tokens + 64u);
        kv_used.store(m15->kv_total(), std::memory_order_relaxed);
        const uint32_t sw = m15->config().sliding_window;
        const uint32_t ring_cap = Muse15Direct::kLocalRingCap;
        const bool vc_on = (use_spec && df2 && df2->vc_enabled());
        if (vc_on) df2->set_vc_kv_ptrs(m15->active_k_addrs(), m15->active_global_cap());

        // Compute exact lossless LCP against resident HBM KV + local ring (+ HBM SWA checkpoints) + DF2/VC state.
        uint32_t lcp = 0;
        const char* reuse_src = "miss";
        if (prefix_cache_enabled_ && !resident_tokens_.empty() && T > 1u) {
            size_t max_lcp = std::min<size_t>(resident_tokens_.size(), size_t(T - 1u));
            if (use_spec && df2) max_lcp = std::min<size_t>(max_lcp, size_t(resident_df2_pos_));
            if (vc_on) max_lcp = std::min<size_t>(max_lcp, size_t(df2->vc_cap()));
            while (size_t(lcp) < max_lcp && resident_tokens_[size_t(lcp)] == prompt[size_t(lcp)]) ++lcp;
            const uint32_t raw_lcp = lcp;
            const uint32_t need_from = (lcp > sw) ? (lcp - sw) : 0u;
            const bool ring_ok = (resident_ring_hi_ <= need_from + ring_cap);
            const bool df2_ok = !use_spec || (df2 && (vc_on || lcp == resident_df2_pos_));
            if (lcp > 0u && ring_ok && df2_ok) {
                reuse_src = "live";
            } else if (raw_lcp >= 2048u && (!use_spec || (df2 && vc_on))) {
                // Local ring wrapped past raw_lcp: restore nearest in-HBM SWA checkpoint <= raw_lcp (~0.1 ms D2D copy!).
                int best_ck = -1;
                for (int i = int(swa_ckpts_.size()) - 1; i >= 0; --i) {
                    const auto& ck = swa_ckpts_[size_t(i)];
                    if (ck.pos <= raw_lcp) {
                        const uint32_t ck_need = (ck.pos > sw) ? (ck.pos - sw) : 0u;
                        if (ck.ring_hi <= ck_need + ring_cap) {
                            best_ck = i;
                            break;
                        }
                    }
                }
                if (best_ck >= 0) {
                    const auto& ck = swa_ckpts_[size_t(best_ck)];
                    m15->load_local_rings_dev(*ck.buf);
                    lcp = ck.pos;
                    resident_ring_hi_ = ck.ring_hi;
                    reuse_src = "swa_ckpt";
                } else {
                    lcp = 0;
                }
            } else {
                lcp = 0;
            }
            if (lcp == 0u || raw_lcp + 2048u < T) {
                std::fprintf(stderr,
                             "[muse15_pc] %s T=%u res=%zu df2=%u ring_hi=%u ckpts=%zu raw_lcp=%u used=%u ring_ok=%d vc=%d diff=(%d vs %d) prev=\"%s\" new=\"%s\"\n",
                             reuse_src, T, resident_tokens_.size(), resident_df2_pos_, resident_ring_hi_,
                             swa_ckpts_.size(), raw_lcp, lcp, int(ring_ok), int(vc_on),
                             (size_t(raw_lcp) < resident_tokens_.size()) ? resident_tokens_[size_t(raw_lcp)] : -1,
                             (size_t(raw_lcp) < prompt.size()) ? prompt[size_t(raw_lcp)] : -1,
                             snippet_around(resident_tokens_, raw_lcp).c_str(),
                             snippet_around(prompt, raw_lcp).c_str());
            }
        }
        out_reused = lcp;
        if (lcp > 0u) {
            pc_hits_.fetch_add(1, std::memory_order_relaxed);
            pc_restored_tokens_.fetch_add(lcp, std::memory_order_relaxed);
            m15->set_position(lcp);
            if (use_spec && df2) df2->rollback_slot(0, lcp);
            resident_tokens_.resize(lcp);
            resident_df2_pos_ = lcp;
            truncate_swa_ckpts(lcp);
        } else {
            pc_misses_.fetch_add(1, std::memory_order_relaxed);
            m15->reset();
            if (df2) df2->reset_slot(0);
            clear_resident_prefix();
        }

        const uint32_t head_n = T > 1u ? (T - 1u) : 0u;
        const uint32_t chunk = 2048u;
        const uint32_t keep_from = vc_on ? lcp : std::max<uint32_t>(lcp, (T > sw) ? (T - sw) : 0u);
        uint32_t off = lcp;
        while (off < head_n) {
            uint32_t n = std::min<uint32_t>(chunk, head_n - off);
            // If starting unaligned and there is enough remaining work to benefit from SDPA,
            // align up to the next 2048-token boundary so subsequent chunks hit sdpa_recomp_fwd_hf8.
            const uint32_t rem_to_align = (off % chunk) ? (chunk - (off % chunk)) : 0u;
            if (rem_to_align > 0u && head_n - off >= chunk + rem_to_align) {
                n = rem_to_align;
            }
            const uint64_t tdst = (use_spec && taps_buf && off + n > keep_from) ? taps_buf->address() : 0ull;
            m15->direct().run_forward(std::span<const int32_t>(prompt.data() + off, n), off,
                                      m15->active_k_addrs(), m15->active_v_addrs(),
                                      m15->active_global_cap(), false, false, nullptr, tdst);
            resident_ring_hi_ = std::max(resident_ring_hi_, off + round_tb(n));
            if (use_spec && df2 && tdst) {
                const uint32_t skip = (off < keep_from) ? (keep_from - off) : 0u;
                const uint64_t src = tdst + uint64_t(skip) * 5ull * m15->config().hidden * 2ull;
                df2->ingest_context(src, n - skip, off + skip);
                resident_df2_pos_ = off + n;
            }
            off += n;
            // Save a lightweight 78 MiB HBM SWA ring checkpoint every 4096 aligned tokens (vLLM Hybrid SWA)
            if ((off % 4096u) == 0u && off >= 4096u && off < head_n) {
                const uint32_t ck_need = (off > sw) ? (off - sw) : 0u;
                if (resident_ring_hi_ <= ck_need + ring_cap) {
                    save_swa_ckpt(off, resident_ring_hi_);
                }
            }
        }
        const uint32_t last_pos = head_n;
        const uint64_t tdst = (use_spec && taps_buf) ? taps_buf->address() : 0ull;
        int32_t first_tok = -1;
        if (greedy) {
            first_tok = m15->direct().run_forward(std::span<const int32_t>(prompt.data() + last_pos, 1), last_pos,
                                                  m15->active_k_addrs(), m15->active_v_addrs(),
                                                  m15->active_global_cap(), false, true, nullptr, tdst);
        } else if (m15->direct().has_fp8_lm_head() && sp.top_k >= 1 && sp.top_k <= 64) {
            Muse15Direct::Topk256Row tk{};
            std::vector<float> fb_row;
            m15->direct().run_forward_topk(std::span<const int32_t>(prompt.data() + last_pos, 1), last_pos,
                                           m15->active_k_addrs(), m15->active_v_addrs(),
                                           m15->active_global_cap(), &tk, tdst);
            const auto dist = build_target_dist_topk64(tk, m15->config().vocab, sp, [&](float xsc) -> const float* {
                fb_row.resize(m15->config().vocab);
                m15->direct().download_logits_row_rescaled(0u, xsc, fb_row.data());
                return fb_row.data();
            });
            first_tok = draw_dist(dist, rng);
        } else {
            std::vector<float> lg(m15->config().vocab);
            m15->direct().run_forward(std::span<const int32_t>(prompt.data() + last_pos, 1), last_pos,
                                      m15->active_k_addrs(), m15->active_v_addrs(),
                                      m15->active_global_cap(), true, false, lg.data(), tdst);
            const auto dist = build_target_dist(lg.data(), m15->config().vocab, sp);
            first_tok = draw_dist(dist, rng);
        }
        resident_ring_hi_ = std::max(resident_ring_hi_, last_pos + 1u);
        if (use_spec && df2 && taps_buf) {
            df2->ingest_context(taps_buf->address(), 1u, last_pos);
            resident_df2_pos_ = T;
        }
        resident_tokens_.assign(prompt.begin(), prompt.end());
        m15->set_position(T);
        // Save turn-boundary SWA checkpoint right after prefill so even >2048-token generations can roll back to T!
        if (T >= 2048u && (swa_ckpts_.empty() || T >= swa_ckpts_.back().pos + 512u)) {
            const uint32_t ck_need = (T > sw) ? (T - sw) : 0u;
            if (resident_ring_hi_ <= ck_need + ring_cap) {
                save_swa_ckpt(T, resident_ring_hi_);
            }
        }
        live_prefill_tokens.fetch_add(T - lcp, std::memory_order_relaxed);
        return first_tok;
    }

    void run_job(const std::shared_ptr<Job>& job) {
        using clk = std::chrono::steady_clock;
        GenerationResult r;
        r.prompt_tokens = uint32_t(job->prompt.size());
        const auto& sp = job->sp;
        std::mt19937_64 rng(sp.seed >= 0 ? uint64_t(sp.seed)
                                         : uint64_t(clk::now().time_since_epoch().count()));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const size_t V = m15->config().vocab;

        slots_active.store(1, std::memory_order_relaxed);
        slots_prefilling.store(1, std::memory_order_relaxed);
        const auto t0 = clk::now();
        std::string err;
        try {
            uint32_t reused = 0;
            int32_t anchor = prefill_with_taps(job->prompt, sp.greedy(), sp, rng, reused);
            r.reused_tokens = reused;
            const auto t1 = clk::now();
            r.prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            slots_prefilling.store(0, std::memory_order_relaxed);
            slots_decoding.store(1, std::memory_order_relaxed);

            bool cont = emit_tok(job, anchor, r);
            const bool use_topk_cert = m15->direct().has_fp8_lm_head() && !sp.greedy() && sp.top_k >= 1 && sp.top_k <= 64;
            std::vector<float> logits_all(use_spec && !sp.greedy() && !use_topk_cert ? (16ull * V) : 0ull);
            std::array<Muse15Direct::Topk256Row, 16> tk_all{};
            std::vector<float> lg1(use_topk_cert ? 0ull : V);
            std::vector<float> fb_row;

            int32_t vc_last_acc = 0;
            while (cont && m15->position() + 1u < opt.max_model_len) {
                const uint32_t pos = m15->position();
                if (use_spec && df2 && pos + 16u < opt.max_model_len) {
                    Muse15DFlash2::DraftOutput dout;
                    df2->draft(anchor, pos, dout, vc_last_acc);

                    std::array<int32_t, 16> blk{};
                    blk[0] = anchor;
                    for (int k = 0; k < 15; ++k) blk[size_t(k + 1)] = dout.draft_tokens[size_t(k)];

                    uint32_t acc = 0;
                    std::vector<int32_t> emitted;
                    emitted.reserve(16);

                    if (sp.greedy()) {
                        std::array<int32_t, 16> am{};
                        m15->direct().run_forward(blk, pos, m15->active_k_addrs(), m15->active_v_addrs(),
                                                  m15->active_global_cap(), false, true, nullptr,
                                                  taps_buf->address(), 0, am.data());
                        while (acc < 15u && am[acc] == blk[acc + 1u]) {
                            emitted.push_back(blk[acc + 1u]);
                            ++acc;
                        }
                        emitted.push_back(am[acc]);
                    } else {
                        // Exact lossless rejection sampling for deterministic DFlash2 proposal under target dist!
                        if (use_topk_cert) {
                            m15->direct().run_forward_topk(blk, pos, m15->active_k_addrs(), m15->active_v_addrs(),
                                                           m15->active_global_cap(), tk_all.data(), taps_buf->address());
                        } else {
                            m15->direct().run_forward(blk, pos, m15->active_k_addrs(), m15->active_v_addrs(),
                                                      m15->active_global_cap(), true, false, logits_all.data(),
                                                      taps_buf->address(), 0, nullptr, true);
                        }
                        for (uint32_t k = 0; k < 16u; ++k) {
                            const auto dist = use_topk_cert
                                ? build_target_dist_topk64(tk_all[k], V, sp, [&](float xsc) -> const float* {
                                      fb_row.resize(V);
                                      m15->direct().download_logits_row_rescaled(k, xsc, fb_row.data());
                                      return fb_row.data();
                                  })
                                : build_target_dist(logits_all.data() + size_t(k) * V, V, sp);
                            if (k == 15u) {
                                emitted.push_back(draw_dist(dist, rng));
                                break;
                            }
                            const int32_t dtok = blk[k + 1u];
                            double pd = 0.0;
                            for (const auto& [tid, pr] : dist) {
                                if (tid == dtok) { pd = pr; break; }
                            }
                            if (pd > 0.0 && u01(rng) < pd) {
                                emitted.push_back(dtok);
                                ++acc;
                            } else {
                                // Residual distribution: p(x) / (1 - pd) for x != dtok
                                std::vector<std::pair<int32_t, double>> res;
                                res.reserve(dist.size());
                                double sum = 0.0;
                                for (const auto& [tid, pr] : dist) {
                                    if (tid != dtok) { res.push_back({tid, pr}); sum += pr; }
                                }
                                if (sum > 0.0) {
                                    const double inv = 1.0 / sum;
                                    for (auto& kv : res) kv.second *= inv;
                                    emitted.push_back(draw_dist(res, rng));
                                } else {
                                    emitted.push_back(draw_dist(dist, rng));
                                }
                                break;
                            }
                        }
                    }

                    uint32_t step = uint32_t(emitted.size());
                    for (uint32_t i = 0; i < emitted.size(); ++i) {
                        const int32_t t = emitted[i];
                        anchor = t;
                        if (!emit_tok(job, t, r)) {
                            cont = false;
                            step = i + 1u;
                            break;
                        }
                    }
                    // blk[0..step-1] are now committed in target KV at [pos, pos+step);
                    // verify-16 wrote up to pos+16 into the circular local ring.
                    for (uint32_t i = 0; i < step; ++i) resident_tokens_.push_back(blk[i]);
                    resident_ring_hi_ = std::max(resident_ring_hi_, pos + 16u);
                    if (cont) {
                        df2->ingest_context(taps_buf->address(), step, pos);
                        resident_df2_pos_ = pos + step;
                    }
                    vc_last_acc = int32_t(acc);
                    m15->set_position(pos + step);
                    // Periodic decode SWA checkpoint every 2048 tokens for long outputs (when DF2 is caught up)
                    if (cont && pos + step >= 2048u && (swa_ckpts_.empty() || pos + step >= swa_ckpts_.back().pos + 2048u)) {
                        const uint32_t dpos = pos + step;
                        const uint32_t dneed = (dpos > m15->config().sliding_window) ? (dpos - m15->config().sliding_window) : 0u;
                        if (resident_ring_hi_ <= dneed + Muse15Direct::kLocalRingCap) {
                            save_swa_ckpt(dpos, resident_ring_hi_);
                        }
                    }
                    r.rounds++;
                    r.drafts_offered += 15u;
                    r.drafts_accepted += acc;
                    live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                } else {
                    int32_t next_tok = -1;
                    if (sp.greedy()) {
                        next_tok = m15->direct().run_forward(std::span<const int32_t>(&anchor, 1), pos,
                                                             m15->active_k_addrs(), m15->active_v_addrs(),
                                                             m15->active_global_cap(), false, true);
                    } else if (use_topk_cert) {
                        Muse15Direct::Topk256Row tk{};
                        m15->direct().run_forward_topk(std::span<const int32_t>(&anchor, 1), pos,
                                                       m15->active_k_addrs(), m15->active_v_addrs(),
                                                       m15->active_global_cap(), &tk);
                        const auto dist = build_target_dist_topk64(tk, V, sp, [&](float xsc) -> const float* {
                            fb_row.resize(V);
                            m15->direct().download_logits_row_rescaled(0u, xsc, fb_row.data());
                            return fb_row.data();
                        });
                        next_tok = draw_dist(dist, rng);
                    } else {
                        m15->direct().run_forward(std::span<const int32_t>(&anchor, 1), pos,
                                                  m15->active_k_addrs(), m15->active_v_addrs(),
                                                  m15->active_global_cap(), true, false, lg1.data());
                        const auto dist = build_target_dist(lg1.data(), V, sp);
                        next_tok = draw_dist(dist, rng);
                    }
                    resident_tokens_.push_back(anchor);
                    resident_ring_hi_ = std::max(resident_ring_hi_, pos + 1u);
                    m15->set_position(pos + 1u);
                    anchor = next_tok;
                    r.rounds++;
                    live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                    cont = emit_tok(job, next_tok, r);
                }
            }
            r.decode_ms = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
        } catch (const std::exception& e) {
            err = e.what();
            clear_resident_prefix();
            std::fprintf(stderr, "[g2e] muse15 request error: %s\n", err.c_str());
        }
        slots_prefilling.store(0, std::memory_order_relaxed);
        slots_decoding.store(0, std::memory_order_relaxed);
        slots_active.store(0, std::memory_order_relaxed);
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(r);
            job->error = std::move(err);
            job->done = true;
        }
        job->cv.notify_one();
    }

    void m15_scheduler() {
        while (true) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&] { return !queue.empty() || has_pending_prefix_budget(); });
                if (has_pending_prefix_budget()) {
                    std::lock_guard clk(cfg_mu);
                    prefix_budget_pending = false;
                    cfg_cv.notify_all();
                }
                if (!queue.empty()) { job = std::move(queue.front()); queue.pop_front(); }
            }
            if (job) run_job(job);
        }
    }
};

}  // namespace

std::unique_ptr<ServerBackend> make_muse15_backend(Options opt) {
    return std::make_unique<Muse15Backend>(std::move(opt));
}

}  // namespace g2e::server
