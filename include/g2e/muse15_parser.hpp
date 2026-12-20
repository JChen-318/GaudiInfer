// SPDX-License-Identifier: Apache-2.0
// Streaming parser for Muse-Glimmer-1.5 native assistant turn format:
//   to=self<|message|>...<|eom|>           -> ParserDelta::reasoning
//   to=commentary<|message|>...<|eom|>     -> ParserDelta::content
//   to=user<|message|>...<|eot|>           -> ParserDelta::content
//   to=<func_name><|message|><atem:function_calls>
//     <atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>
//   </atem:function_calls><|eom|>/<|eot|>  -> ParserDelta::tool_calls
#pragma once

#include "g2e/qwen3_parser.hpp"  // ParserDelta, ToolCallOut

#include <string>

namespace g2e {

class Muse15Parser {
public:
    explicit Muse15Parser(bool parse_reasoning = true, nlohmann::ordered_json tools = nullptr);
    ParserDelta feed(const std::string& text, bool final);
    int tool_calls_seen() const { return calls_; }

private:
    enum class State { Header, Reasoning, Content, ToolBody };

    void route_recipient(const std::string& raw_hdr);
    void flush_tool_body(ParserDelta& d);
    static size_t partial_tag_len(const std::string& s, const char* const* tags, size_t n_tags);

    bool parse_reasoning_ = true;
    nlohmann::ordered_json tools_;
    State state_ = State::Header;
    std::string buf_, recipient_, tool_buf_;
    int calls_ = 0;
};

}  // namespace g2e
