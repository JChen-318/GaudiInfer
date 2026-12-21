// SPDX-License-Identifier: Apache-2.0
#include "g2e/muse15_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace g2e {
namespace {

using ojson = nlohmann::ordered_json;

static constexpr const char* kEndTags[] = {"<|eom|>", "<|eot|>", "<|end_of_text|>"};
static constexpr const char* kMsgTag = "<|message|>";
static constexpr const char* kStartTag = "<|start|>";

std::string trim_ws(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

std::string unescape_xml(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            if (s.substr(i, 5) == "&amp;")       { out += '&'; i += 4; continue; }
            if (s.substr(i, 6) == "&quot;")      { out += '"'; i += 5; continue; }
            if (s.substr(i, 5) == "&#39;")       { out += '\''; i += 4; continue; }
            if (s.substr(i, 4) == "&lt;")        { out += '<'; i += 3; continue; }
            if (s.substr(i, 4) == "&gt;")        { out += '>'; i += 3; continue; }
        }
        out += s[i];
    }
    return out;
}

std::string find_attr(std::string_view tag, const char* attr_name) {
    const std::string key = std::string(attr_name) + "=\"";
    size_t p = tag.find(key);
    if (p != std::string_view::npos) {
        p += key.size();
        const size_t e = tag.find('"', p);
        if (e != std::string_view::npos) return unescape_xml(tag.substr(p, e - p));
    }
    const std::string key2 = std::string(attr_name) + "='";
    p = tag.find(key2);
    if (p != std::string_view::npos) {
        p += key2.size();
        const size_t e = tag.find('\'', p);
        if (e != std::string_view::npos) return unescape_xml(tag.substr(p, e - p));
    }
    return "";
}

std::unordered_map<std::string, std::string> lookup_param_types(const ojson& tools, const std::string& fn_name) {
    std::unordered_map<std::string, std::string> types;
    if (!tools.is_array()) return types;
    auto scan_fn = [&](const std::string& full_name, const ojson& fn) {
        if (full_name != fn_name) return;
        if (fn.contains("parameters") && fn["parameters"].is_object() &&
            fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
            for (const auto& [k, v] : fn["parameters"]["properties"].items()) {
                if (v.is_object() && v.contains("type") && v["type"].is_string()) {
                    types[k] = v["type"].get<std::string>();
                }
            }
        }
    };
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        if (t.value("type", "") == "namespace" && t.contains("tools") && t["tools"].is_array()) {
            const std::string ns = t.value("name", "");
            for (const auto& m : t["tools"]) {
                const auto& fn = m.contains("function") ? m["function"] : m;
                if (fn.is_object()) scan_fn(ns + "." + fn.value("name", ""), fn);
            }
        } else {
            const auto& fn = t.contains("function") ? t["function"] : t;
            if (fn.is_object()) scan_fn(fn.value("name", ""), fn);
        }
    }
    return types;
}

ojson coerce_param(const std::string& raw, const std::string& schema_type) {
    const std::string t = trim_ws(raw);
    if (schema_type == "string") return raw;
    if (schema_type == "boolean") {
        if (t == "true") return true;
        if (t == "false") return false;
    }
    if (schema_type == "null" && t == "null") return nullptr;
    if (schema_type == "integer" || schema_type == "number") {
        auto parsed = ojson::parse(t, nullptr, false);
        if (!parsed.is_discarded() && parsed.is_number()) return parsed;
    }
    if (schema_type == "array" || schema_type == "object") {
        auto parsed = ojson::parse(t, nullptr, false);
        if (!parsed.is_discarded()) return parsed;
    }
    if (schema_type.empty()) {
        if (t == "true") return true;
        if (t == "false") return false;
        if (t == "null") return nullptr;
        if (!t.empty() && (t.front() == '{' || t.front() == '[')) {
            auto parsed = ojson::parse(t, nullptr, false);
            if (!parsed.is_discarded()) return parsed;
        }
    }
    return raw;
}

size_t find_earliest_end(const std::string& s, size_t* tag_len) {
    size_t best = std::string::npos;
    size_t blen = 0;
    for (const char* tag : kEndTags) {
        const size_t p = s.find(tag);
        if (p != std::string::npos && p < best) {
            best = p;
            blen = std::strlen(tag);
        }
    }
    if (tag_len) *tag_len = blen;
    return best;
}

void strip_leading_start_assistant(std::string& s) {
    for (;;) {
        const size_t ws = s.find_first_not_of(" \t\r\n");
        if (ws == std::string::npos) return;
        if (s.compare(ws, std::strlen(kStartTag), kStartTag) == 0) {
            s.erase(0, ws + std::strlen(kStartTag));
            if (s.rfind("assistant", 0) == 0) s.erase(0, 9);
            continue;
        }
        if (s.rfind("assistant", 0) == 0 && s.size() > 9 && (s[9] == ' ' || s[9] == '\n' || s[9] == '\r')) {
            s.erase(0, 9);
            continue;
        }
        return;
    }
}

}  // namespace

Muse15Parser::Muse15Parser(bool parse_reasoning, ojson tools)
    : parse_reasoning_(parse_reasoning), tools_(std::move(tools)) {}

size_t Muse15Parser::partial_tag_len(const std::string& s, const char* const* tags, size_t n_tags) {
    size_t keep = 0;
    for (size_t i = 0; i < n_tags; ++i) {
        const size_t tl = std::strlen(tags[i]);
        const size_t mx = std::min(s.size(), tl > 0 ? tl - 1 : 0);
        for (size_t k = mx; k > keep; --k) {
            if (s.compare(s.size() - k, k, tags[i], k) == 0) {
                keep = k;
                break;
            }
        }
    }
    return keep;
}

void Muse15Parser::route_recipient(const std::string& raw_hdr) {
    std::string h = trim_ws(raw_hdr);
    if (h.rfind("assistant", 0) == 0) h = trim_ws(std::string_view(h).substr(9));
    if (h.rfind("to=", 0) == 0) h = trim_ws(std::string_view(h).substr(3));
    recipient_ = h;
    if (h == "self") {
        state_ = parse_reasoning_ ? State::Reasoning : State::Content;
    } else if (h == "user" || h == "commentary" || h.empty()) {
        state_ = State::Content;
    } else {
        state_ = State::ToolBody;
        tool_buf_.clear();
    }
}

void Muse15Parser::flush_tool_body(ParserDelta& d) {
    const std::string body = std::move(tool_buf_);
    tool_buf_.clear();
    const std::string inv_open = "<atem:invoke";
    const std::string inv_close = "</atem:invoke>";
    size_t pos = 0;
    bool emitted = false;
    while (true) {
        const size_t s = body.find(inv_open, pos);
        if (s == std::string::npos) break;
        const size_t gt = body.find('>', s + inv_open.size());
        if (gt == std::string::npos) break;
        const std::string fn_name_raw = find_attr(std::string_view(body).substr(s, gt - s + 1), "name");
        const std::string fn_name = fn_name_raw.empty() ? recipient_ : fn_name_raw;
        const size_t e = body.find(inv_close, gt + 1);
        const size_t inner_end = (e == std::string::npos) ? body.size() : e;
        const std::string inner = body.substr(gt + 1, inner_end - (gt + 1));

        const auto types = lookup_param_types(tools_, fn_name);
        ojson args = ojson::object();
        size_t ppos = 0;
        const std::string p_open = "<atem:parameter";
        const std::string p_close = "</atem:parameter>";
        while (true) {
            const size_t ps = inner.find(p_open, ppos);
            if (ps == std::string::npos) break;
            const size_t pgt = inner.find('>', ps + p_open.size());
            if (pgt == std::string::npos) break;
            const std::string pname = find_attr(std::string_view(inner).substr(ps, pgt - ps + 1), "name");
            const size_t pe = inner.find(p_close, pgt + 1);
            const size_t val_end = (pe == std::string::npos) ? inner.size() : pe;
            const std::string pval = inner.substr(pgt + 1, val_end - (pgt + 1));
            if (!pname.empty()) {
                const auto it = types.find(pname);
                args[pname] = coerce_param(pval, it != types.end() ? it->second : "");
            }
            ppos = (pe == std::string::npos) ? inner.size() : (pe + p_close.size());
        }
        ToolCallOut tc;
        ++calls_;
        tc.id = random_id("call_");
        tc.name = fn_name;
        tc.arguments = args.dump();
        d.tool_calls.push_back(std::move(tc));
        emitted = true;
        pos = (e == std::string::npos) ? body.size() : (e + inv_close.size());
    }
    if (!emitted) {
        const std::string t = trim_ws(body);
        if (!t.empty()) d.content += body;
    }
}

ParserDelta Muse15Parser::feed(const std::string& text, bool final) {
    ParserDelta d;
    buf_ += text;

    while (!buf_.empty()) {
        if (state_ == State::Header) {
            strip_leading_start_assistant(buf_);
            if (buf_.empty()) break;
            const size_t mp = buf_.find(kMsgTag);
            size_t elen = 0;
            const size_t ep = find_earliest_end(buf_, &elen);
            if (ep != std::string::npos && (mp == std::string::npos || ep < mp)) {
                buf_.erase(0, ep + elen);
                continue;
            }
            if (mp != std::string::npos) {
                const std::string hdr = buf_.substr(0, mp);
                buf_.erase(0, mp + std::strlen(kMsgTag));
                route_recipient(hdr);
                continue;
            }
            // Fallback: if output does not start with "to=" and doesn't look like a partial header, treat as plain content.
            const std::string ws_trim = trim_ws(buf_);
            const bool could_be_hdr =
                ws_trim.empty() ||
                std::string("<|start|>").rfind(ws_trim, 0) == 0 ||
                std::string("assistant").rfind(ws_trim, 0) == 0 ||
                std::string("to=").rfind(ws_trim, 0) == 0 ||
                ws_trim.rfind("to=", 0) == 0 ||
                ws_trim.rfind("<|", 0) == 0;
            if (!could_be_hdr || final) {
                if (final) {
                    if (ws_trim.rfind("to=", 0) != 0) d.content += buf_;
                    buf_.clear();
                } else {
                    state_ = State::Content;
                }
                continue;
            }
            break;
        }

        // In Reasoning / Content / ToolBody: look for earliest <|eom|> / <|eot|> / <|end_of_text|> / <|start|>
        size_t elen = 0;
        size_t ep = find_earliest_end(buf_, &elen);
        const size_t sp = buf_.find(kStartTag);
        bool hit_start = false;
        if (sp != std::string::npos && (ep == std::string::npos || sp < ep)) {
            ep = sp;
            elen = std::strlen(kStartTag);
            hit_start = true;
        }
        if (ep != std::string::npos) {
            const std::string chunk = buf_.substr(0, ep);
            buf_.erase(0, ep + elen);
            if (state_ == State::Reasoning) d.reasoning += chunk;
            else if (state_ == State::Content) d.content += chunk;
            else tool_buf_ += chunk;

            if (state_ == State::ToolBody) flush_tool_body(d);
            if (hit_start && buf_.rfind("assistant", 0) == 0) buf_.erase(0, 9);
            state_ = State::Header;
            continue;
        }

        static constexpr const char* kStops[] = {"<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"};
        const size_t keep = final ? 0 : partial_tag_len(buf_, kStops, 4);
        const size_t emit_n = buf_.size() - keep;
        if (emit_n > 0) {
            const std::string chunk = buf_.substr(0, emit_n);
            buf_.erase(0, emit_n);
            if (state_ == State::Reasoning) d.reasoning += chunk;
            else if (state_ == State::Content) d.content += chunk;
            else tool_buf_ += chunk;
        }
        if (final && state_ == State::ToolBody && !tool_buf_.empty()) {
            flush_tool_body(d);
            state_ = State::Header;
        }
        break;
    }

    if (final && state_ == State::ToolBody && !tool_buf_.empty()) {
        flush_tool_body(d);
        state_ = State::Header;
    }
    return d;
}

}  // namespace g2e
