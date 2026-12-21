// Standalone CPU verification binary for Muse-Glimmer-1.5-30B:
//   - Jinja extensions used by chat_template.jinja (test_is_sameas, array unique)
//   - ChatTemplate rendering of chat_template.jinja (full cases; exact cross-check done by the harness
//     via `--render-template <vars.json>` against Python jinja2)
//   - Tokenizer structural special-token visibility
//   - MuseParser non-stream / 1-byte / random-chunk / every-two-chunk-split streaming invariance
//
// CLI:
//   muse_parser_test [--self-test]
//   muse_parser_test --render-template <vars.json> [--template <chat_template.jinja>]
//   muse_parser_test --parse-case <case.json>
//   muse_parser_test --tokenize <text> [--tokenizer <tokenizer.json>]
//   muse_parser_test --tokenize-test [--tokenizer <tokenizer.json>]

#include "g2e/muse_parser.hpp"
#include "g2e/tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string default_models_dir() {
    if (const char* env = std::getenv("G2E_MODELS_DIR"); env && *env) return std::string(env);
    if (const char* home = std::getenv("HOME"); home && *home) return std::string(home) + "/models";
    return "models";
}

std::string default_muse_model_dir() {
    if (const char* env = std::getenv("G2E_M15_MODEL_DIR"); env && *env) return std::string(env);
    return default_models_dir() + "/Muse-Glimmer-1.5-30B";
}

int g_checks = 0;

void check(bool cond, const std::string& what) {
    ++g_checks;
    if (!cond) throw std::runtime_error("CHECK FAILED: " + what);
}

void check_str_eq(const std::string& got, const std::string& want, const std::string& what) {
    ++g_checks;
    if (got != want) {
        std::string g = got;
        std::string w = want;
        if (g.size() > 300) g = g.substr(0, 300) + "...";
        if (w.size() > 300) w = w.substr(0, 300) + "...";
        throw std::runtime_error("CHECK FAILED: " + what + "\n  got:  [" + g + "]\n  want: [" + w + "]");
    }
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool contains(const std::string& s, const std::string& needle) {
    return s.find(needle) != std::string::npos;
}

size_t count_occurrences(const std::string& s, const std::string& needle) {
    size_t n = 0;
    for (size_t p = s.find(needle); p != std::string::npos; p = s.find(needle, p + needle.size())) ++n;
    return n;
}

std::string json_dump(const std::vector<int32_t>& ids) {
    nlohmann::ordered_json j = nlohmann::ordered_json::array();
    for (int32_t id : ids) j.push_back(id);
    return j.dump();
}

// ---------------------------------------------------------------------------------------------------------
// parser helpers
// ---------------------------------------------------------------------------------------------------------

struct Parsed {
    std::string reasoning, content;
    std::vector<g2e::ToolCallOut> tool_calls;
    int seen = 0;
};

void append_delta(Parsed& p, const g2e::ParserDelta& d) {
    p.reasoning += d.reasoning;
    p.content += d.content;
    for (const auto& c : d.tool_calls) p.tool_calls.push_back(c);
}

Parsed parse_oneshot(const std::string& text, bool parse_reasoning, const nlohmann::ordered_json& tools) {
    g2e::MuseParser parser(parse_reasoning, tools);
    Parsed p;
    append_delta(p, parser.feed(text, true));
    p.seen = parser.tool_calls_seen();
    return p;
}

Parsed parse_chunks(const std::vector<std::string>& chunks, bool parse_reasoning,
                    const nlohmann::ordered_json& tools, bool final_on_last) {
    g2e::MuseParser parser(parse_reasoning, tools);
    Parsed p;
    for (size_t i = 0; i < chunks.size(); ++i) {
        const bool final = final_on_last && i + 1 == chunks.size();
        append_delta(p, parser.feed(chunks[i], final));
    }
    if (!final_on_last || chunks.empty()) append_delta(p, parser.feed("", true));
    p.seen = parser.tool_calls_seen();
    return p;
}

std::string tool_sig(const g2e::ToolCallOut& c) {
    return c.name + "\x1f" + c.arguments;
}

void check_same(const Parsed& got, const Parsed& want, const std::string& label) {
    check_str_eq(got.reasoning, want.reasoning, label + ": reasoning");
    check_str_eq(got.content, want.content, label + ": content");
    check(got.seen == want.seen, label + ": tool_calls_seen");
    check(got.tool_calls.size() == want.tool_calls.size(), label + ": tool_calls count");
    for (size_t i = 0; i < got.tool_calls.size(); ++i) {
        check(starts_with(got.tool_calls[i].id, "call_"), label + ": tool call id prefix");
        check(tool_sig(got.tool_calls[i]) == tool_sig(want.tool_calls[i]), label + ": tool call " + std::to_string(i));
    }
}

std::vector<std::string> split_bytewise(const std::string& text) {
    std::vector<std::string> chunks;
    chunks.reserve(text.size());
    for (char c : text) chunks.emplace_back(1, c);
    return chunks;
}

std::vector<std::string> split_random(const std::string& text, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::string> chunks;
    size_t i = 0;
    while (i < text.size()) {
        const size_t n = std::min<size_t>(1 + (rng() % 13), text.size() - i);
        chunks.push_back(text.substr(i, n));
        i += n;
    }
    return chunks;
}

// Checks non-stream, 1-byte streaming (both empty-final and final-on-last), random-chunk streaming and every
// possible two-chunk split produce identical (reasoning, content, tool_calls).
Parsed check_streaming(const std::string& name, const std::string& text, bool parse_reasoning = true,
                       const nlohmann::ordered_json& tools = nullptr) {
    const Parsed want = parse_oneshot(text, parse_reasoning, tools);
    check(want.seen == static_cast<int>(want.tool_calls.size()), name + ": seen count (non-stream)");

    const auto one = split_bytewise(text);
    check_same(parse_oneshot(text, parse_reasoning, tools), want, name + " (repeat oneshot)");
    check_same(parse_chunks(one, parse_reasoning, tools, false), want, name + " (1-byte, final empty)");
    check_same(parse_chunks(one, parse_reasoning, tools, true), want, name + " (1-byte, final last)");

    const auto rnd = split_random(text, 1234567u + static_cast<uint32_t>(text.size()));
    check_same(parse_chunks(rnd, parse_reasoning, tools, false), want, name + " (random, final empty)");
    check_same(parse_chunks(rnd, parse_reasoning, tools, true), want, name + " (random, final last)");

    for (size_t split = 0; split <= text.size(); ++split) {
        std::vector<std::string> two = {text.substr(0, split), text.substr(split)};
        check_same(parse_chunks(two, parse_reasoning, tools, true), want,
                   name + " (split " + std::to_string(split) + ", final last)");
        check_same(parse_chunks(two, parse_reasoning, tools, false), want,
                   name + " (split " + std::to_string(split) + ", final empty)");
    }
    return want;
}

std::string make_param(const std::string& escaped_key, const std::string& value) {
    return "<atem:parameter name=\"" + escaped_key + "\">" + value + "</atem:parameter>\n";
}

std::string make_invoke(const std::string& escaped_name,
                        const std::vector<std::pair<std::string, std::string>>& params) {
    std::string s = "<atem:invoke name=\"" + escaped_name + "\">\n";
    for (const auto& [k, v] : params) s += make_param(k, v);
    s += "</atem:invoke>\n";
    return s;
}

void test_parser() {
    // ---- basic reasoning + final answer, with and without the leading <|start|>assistant ----
    const std::string basic =
        " to=self<|message|>Think 1+1<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 2.<|eot|>";
    {
        const Parsed p = check_streaming("basic", basic);
        check_str_eq(p.reasoning, "Think 1+1", "basic reasoning");
        check_str_eq(p.content, "The answer is 2.", "basic content");
        check(p.tool_calls.empty(), "basic no tool calls");
        check(p.seen == 0, "basic seen 0");
    }
    {
        const std::string with_start =
            "<|start|>assistant to=self<|message|>R<|eom|>"
            "<|start|>assistant to=user<|message|>C<|eot|>";
        const Parsed p = check_streaming("leading start", with_start);
        check_str_eq(p.reasoning, "R", "leading start reasoning");
        check_str_eq(p.content, "C", "leading start content");
    }
    {
        const Parsed p = parse_oneshot(basic, false, nullptr);
        check_str_eq(p.reasoning, "", "reasoning dropped when parse_reasoning=false");
        check_str_eq(p.content, "The answer is 2.", "content kept when parse_reasoning=false");
        check(p.tool_calls.empty(), "no tools");
        // streaming invariance also for drop mode
        check_same(parse_chunks(split_bytewise(basic), false, nullptr, true), p, "drop reasoning 1-byte");
        check_same(parse_chunks(split_random(basic, 991), false, nullptr, false), p, "drop reasoning random");
    }
    {
        const std::string c =
            " to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=commentary<|message|>working <|eom|>"
            "<|start|>assistant to=user<|message|>done<|eot|>";
        const Parsed p = check_streaming("commentary", c);
        check_str_eq(p.reasoning, "plan", "commentary reasoning");
        check_str_eq(p.content, "working done", "commentary content");
        check(p.tool_calls.empty(), "commentary no tools");
    }
    {
        // user may also close on <|eom|> or <|end_of_text|>, and literal '<' at end stays text
        const std::string u =
            " to=user<|message|>a <<|eom|><|start|>assistant to=user<|message|>b<|end_of_text|>";
        const Parsed p = check_streaming("user close variants", u);
        check_str_eq(p.reasoning, "", "user variants reasoning");
        check_str_eq(p.content, "a <b", "user variants content");
    }

    // ---- plain-text fallback in Header state (no to=...<|message|> prefix) ----
    {
        const Parsed p = check_streaming("plain fallback", "Just plain answer.<|eot|>");
        check_str_eq(p.content, "Just plain answer.", "plain fallback strips eot");
        check_str_eq(p.reasoning, "", "plain fallback reasoning");
        check(p.tool_calls.empty() && p.seen == 0, "plain fallback no tools");
    }
    {
        const Parsed p = check_streaming("plain fallback end_of_text", "Answer<|end_of_text|>");
        check_str_eq(p.content, "Answer", "plain fallback strips end_of_text");
    }
    {
        const Parsed p = check_streaming("plain fallback markers midtext", "Hello<|eot|>World");
        check_str_eq(p.content, "HelloWorld", "plain fallback strips mid text eot");
    }
    {
        const Parsed p = check_streaming("plain fallback partial marker", "Hello <|eo");
        check_str_eq(p.content, "Hello <|eo", "plain fallback keeps partial marker at EOF");
    }
    {
        const Parsed p = check_streaming("plain fallback control only", "<|end_of_text|>");
        check_str_eq(p.content, "", "plain fallback control only");
    }

    // ---- tool schema for typed string vs lax JSON ----
    nlohmann::ordered_json tools = nlohmann::ordered_json::array();
    {
        nlohmann::ordered_json fn;
        fn["name"] = "get_weather";
        fn["parameters"]["type"] = "object";
        nlohmann::ordered_json props = nlohmann::ordered_json::object();
        props["city"]["type"] = "string";
        props["units"]["type"] = "string";
        props["days"]["type"] = "integer";
        props["flag"]["type"] = "boolean";
        props["items"]["type"] = "array";
        props["meta"]["type"] = "object";
        props["multiline"]["type"] = "string";
        props["numstr"]["type"] = "string";
        fn["parameters"]["properties"] = props;
        nlohmann::ordered_json tool;
        tool["type"] = "function";
        tool["function"] = fn;
        tools.push_back(tool);
    }

    // ---- parallel tool calls in consecutive channels (to=<fn1> ... <|eom|> <|start|>assistant to=<fn2>...) ----
    {
        const std::string call1 =
            "<atem:function_calls>\n" +
            make_invoke("get_weather", {{"city", "Paris"}, {"days", "3"}}) +
            "</atem:function_calls>";
        const std::string call2 =
            "<atem:function_calls>\n" +
            make_invoke("calculate", {{"expression", "2+2"}}) +
            "</atem:function_calls>";
        const std::string text =
            " to=self<|message|>need two<|eom|>"
            "<|start|>assistant to=get_weather<|message|>" + call1 + "<|eom|>"
            "<|start|>assistant to=calculate<|message|>" + call2 + "<|eot|>";
        const Parsed p = check_streaming("parallel tools", text, true, tools);
        check_str_eq(p.reasoning, "need two", "parallel reasoning");
        check_str_eq(p.content, "", "parallel content");
        check(p.tool_calls.size() == 2, "parallel call count");
        check(p.seen == 2, "parallel seen");
        check_str_eq(p.tool_calls[0].name, "get_weather", "parallel name 0");
        check_str_eq(p.tool_calls[1].name, "calculate", "parallel name 1");
        auto a0 = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        auto a1 = nlohmann::ordered_json::parse(p.tool_calls[1].arguments);
        check(a0["city"] == "Paris" && a0["days"] == 3, "parallel args 0");
        check(a1["expression"] == "2+2", "parallel args 1");
    }

    // ---- multiple <atem:invoke> inside one tool block ----
    {
        const std::string body =
            "<atem:function_calls>\n" +
            make_invoke("get_weather", {{"city", "Paris"}}) +
            make_invoke("get_weather", {{"city", "London"}}) +
            "</atem:function_calls>";
        const std::string text = " to=multi<|message|>" + body + "<|eom|>";
        const Parsed p = check_streaming("multi invoke", text, true, tools);
        check(p.tool_calls.size() == 2, "multi invoke count");
        check(p.seen == 2, "multi invoke seen");
        check_str_eq(p.tool_calls[0].name, "get_weather", "multi invoke name 0");
        check_str_eq(p.tool_calls[1].name, "get_weather", "multi invoke name 1");
        auto a0 = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        auto a1 = nlohmann::ordered_json::parse(p.tool_calls[1].arguments);
        check(a0["city"] == "Paris" && a1["city"] == "London", "multi invoke args");
    }

    // ---- scalars / JSON / multiline / preserved spaces / string schema vs lax JSON ----
    {
        const std::vector<std::pair<std::string, std::string>> params = {
            {"city", "  Paris, France  "},
            {"days", "7"},
            {"units", "  celsius  "},
            {"flag", "false"},
            {"items", "[1, \"two\", {\"three\": true}]"},
            {"meta", "{\"a\": 1, \"b\": [null, 2.5]}"},
            {"auto_num", "42"},
            {"auto_bool", "true"},
            {"auto_null", "null"},
            {"auto_arr", "[1,2,3]"},
            {"auto_obj", "{\"x\":\"y\"}"},
            {"auto_str", "  plain words with spaces  "},
            {"auto_quoted", "\"quoted text\""},
            {"auto_bad", "{not-json"},
            {"literal_spaces", " 42 "},
            {"multiline", "line1\n  line2\nline3"},
            {"numstr", "007"},
        };
        const std::string body = "<atem:function_calls>\n" + make_invoke("get_weather", params) + "</atem:function_calls>";
        const std::string text = " to=get_weather<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("typed params", text, true, tools);
        check(p.tool_calls.size() == 1, "typed params call count");
        auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j.is_object(), "typed params object");
        check(j["city"] == "  Paris, France  ", "string schema preserves city spaces");
        check(j["units"] == "  celsius  ", "string schema preserves units spaces");
        check(j["days"].is_number_integer() && j["days"] == 7, "integer parsed");
        check(j["flag"].is_boolean() && j["flag"] == false, "boolean parsed");
        check(j["items"] == nlohmann::ordered_json::parse("[1, \"two\", {\"three\": true}]"), "array parsed");
        check(j["meta"] == nlohmann::ordered_json::parse("{\"a\": 1, \"b\": [null, 2.5]}"), "object parsed");
        check(j["auto_num"].is_number_integer() && j["auto_num"] == 42, "auto int");
        check(j["auto_bool"].is_boolean() && j["auto_bool"] == true, "auto bool");
        check(j["auto_null"].is_null(), "auto null");
        check(j["auto_arr"] == nlohmann::ordered_json::parse("[1,2,3]"), "auto array");
        check(j["auto_obj"] == nlohmann::ordered_json::parse("{\"x\":\"y\"}"), "auto object");
        check(j["auto_str"].is_string() && j["auto_str"] == "  plain words with spaces  ", "fallback preserves spaces");
        check(j["auto_quoted"].is_string() && j["auto_quoted"] == "quoted text", "json string parsed");
        check(j["auto_bad"].is_string() && j["auto_bad"] == "{not-json", "bad json falls back to raw");
        check(j["literal_spaces"].is_number_integer() && j["literal_spaces"] == 42, "json whitespace number");
        check(j["multiline"].is_string() && j["multiline"] == "line1\n  line2\nline3", "multiline preserved");
        check(j["numstr"].is_string() && j["numstr"] == "007", "string schema keeps 007");
        // exact ordered-json dump (order and values)
        nlohmann::ordered_json expected = nlohmann::ordered_json::object();
        expected["city"] = "  Paris, France  ";
        expected["days"] = 7;
        expected["units"] = "  celsius  ";
        expected["flag"] = false;
        expected["items"] = nlohmann::ordered_json::parse("[1, \"two\", {\"three\": true}]");
        expected["meta"] = nlohmann::ordered_json::parse("{\"a\": 1, \"b\": [null, 2.5]}");
        expected["auto_num"] = 42;
        expected["auto_bool"] = true;
        expected["auto_null"] = nullptr;
        expected["auto_arr"] = nlohmann::ordered_json::parse("[1,2,3]");
        expected["auto_obj"] = nlohmann::ordered_json::parse("{\"x\":\"y\"}");
        expected["auto_str"] = "  plain words with spaces  ";
        expected["auto_quoted"] = "quoted text";
        expected["auto_bad"] = "{not-json";
        expected["literal_spaces"] = 42;
        expected["multiline"] = "line1\n  line2\nline3";
        expected["numstr"] = "007";
        check_str_eq(p.tool_calls[0].arguments, expected.dump(), "typed params exact ordered arguments");
    }

    // ---- XML entities in attributes, namespace-qualified schema lookup ----
    {
        const std::string body =
            "<atem:function_calls>\n"
            "<atem:invoke name=\"ent&amp;name&quot;q&#39;s&lt;t&gt;g\">\n"
            "<atem:parameter name=\"a&amp;b&quot;c&#39;d&lt;e&gt;f\">v</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>";
        const std::string text = " to=fn&x<|message|>" + body + "<|eom|>";
        const Parsed p = check_streaming("xml entities", text);
        check(p.tool_calls.size() == 1, "xml entities call count");
        check_str_eq(p.tool_calls[0].name, "ent&name\"q's<t>g", "xml entity unescape name");
        auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j.contains("a&b\"c'd<e>f"), "xml entity unescape parameter key");
        check(j["a&b\"c'd<e>f"] == "v", "xml entities value");
    }
    {
        // namespace tool schema: {"type":"namespace","name":"ns","tools":[{"type":"function","function":{...}}]}
        nlohmann::ordered_json ns_tools = nlohmann::ordered_json::array();
        nlohmann::ordered_json ns;
        ns["type"] = "namespace";
        ns["name"] = "ns";
        nlohmann::ordered_json member;
        member["type"] = "function";
        member["function"]["name"] = "fn";
        member["function"]["parameters"]["type"] = "object";
        member["function"]["parameters"]["properties"]["code"]["type"] = "string";
        ns["tools"] = nlohmann::ordered_json::array();
        ns["tools"].push_back(member);
        ns_tools.push_back(ns);
        const std::string body =
            "<atem:function_calls>\n" + make_invoke("ns.fn", {{"code", "00123"}}) + "</atem:function_calls>";
        const std::string text = " to=ns.fn<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("namespace schema", text, true, ns_tools);
        check(p.tool_calls.size() == 1, "namespace schema call count");
        auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j["code"].is_string() && j["code"] == "00123", "namespace schema string param");
    }

    // ---- anti-false-positive: literal atem invoke inside self / commentary / user stays plain text ----
    {
        const std::string evil =
            "<atem:function_calls><atem:invoke name=\"evil\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke></atem:function_calls>";
        const std::string text =
            " to=self<|message|>I might type " + evil + " here<|eom|>"
            "<|start|>assistant to=commentary<|message|>note <atem:invoke name=\"mid\"></atem:invoke><|eom|>"
            "<|start|>assistant to=user<|message|>final with " + evil + "<|eot|>";
        const Parsed p = check_streaming("anti false positive", text);
        check_str_eq(p.reasoning, "I might type " + evil + " here", "AFP reasoning keeps literal atem");
        check_str_eq(p.content, "note <atem:invoke name=\"mid\"></atem:invoke>final with " + evil,
                     "AFP content keeps literal atem");
        check(p.tool_calls.empty(), "AFP no tool calls");
        check(p.seen == 0, "AFP seen zero");
    }

    // ---- tool channel at EOF without close marker (final=true) ----
    {
        const std::string body =
            "<atem:function_calls>\n" + make_invoke("calc", {{"x", "1"}}) + "</atem:function_calls>";
        const std::string text = " to=calc<|message|>" + body;
        const Parsed p = check_streaming("tool EOF", text);
        check(p.tool_calls.size() == 1 && p.seen == 1, "tool EOF parsed at final");
        check_str_eq(p.tool_calls[0].name, "calc", "tool EOF name");
        auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j["x"] == 1, "tool EOF arg");
    }

    // ---- receiver string without ATEM invokes -> no calls ----
    {
        const Parsed p = check_streaming("tool body no invoke", " to=calc<|message|>plain body<|eom|>");
        check(p.tool_calls.empty() && p.seen == 0, "tool body no invoke yields no calls");
        check_str_eq(p.content, "", "tool body no invoke content");
    }

    // ---- (a) CR/LF in recipient: rejected identically single-shot vs streaming ----
    {
        const std::string text_lf =
            " to=foo\nbar<|message|><atem:invoke name=\"f\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke><|eom|>";
        const Parsed p = check_streaming("recipient LF rejected", text_lf);
        check(p.tool_calls.empty() && p.seen == 0, "recipient LF yields no tool calls");
        check_str_eq(p.reasoning, "", "recipient LF reasoning");
        check_str_eq(p.content,
                     " to=foo\nbar<|message|><atem:invoke name=\"f\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke>",
                     "recipient LF content");
    }
    {
        const std::string text_cr = " to=foo\rbar<|message|>hello<|eom|>";
        const Parsed p = check_streaming("recipient CR rejected", text_cr);
        check(p.tool_calls.empty() && p.seen == 0, "recipient CR yields no tool calls");
        check_str_eq(p.content, " to=foo\rbar<|message|>hello", "recipient CR content");
    }
    {
        const std::string text_trail = " to=foo\r<|message|>hello<|eom|>";
        const Parsed p = check_streaming("recipient trailing CR rejected", text_trail);
        check(p.tool_calls.empty() && p.seen == 0, "recipient trailing CR no tool calls");
        check_str_eq(p.content, " to=foo\r<|message|>hello", "recipient trailing CR content");
    }

    // ---- (b) invalid UTF-8 in parameter values never throws during JSON serialization ----
    {
        nlohmann::ordered_json utf_tools = nlohmann::ordered_json::array();
        nlohmann::ordered_json fn = nlohmann::ordered_json::object();
        fn["name"] = "f";
        fn["parameters"]["type"] = "object";
        fn["parameters"]["properties"]["s"]["type"] = "string";
        nlohmann::ordered_json tool = nlohmann::ordered_json::object();
        tool["type"] = "function";
        tool["function"] = fn;
        utf_tools.push_back(tool);

        const std::string bad = std::string("bad") + "\xFF\xFE" + "end";
        const std::string body =
            "<atem:function_calls>\n" + make_invoke("f", {{"s", bad}}) + "</atem:function_calls>";
        const std::string text = " to=f<|message|>" + body + "<|eom|>";
        for (const auto& tools_case : {utf_tools, nlohmann::ordered_json(nullptr)}) {
            const Parsed p = check_streaming(
                tools_case.is_null() ? "invalid UTF-8 safety auto" : "invalid UTF-8 safety string schema",
                text, true, tools_case);
            check(p.tool_calls.size() == 1 && p.seen == 1, "invalid UTF-8 call count");
            const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
            check(j.is_object() && j["s"].is_string(), "invalid UTF-8 produces valid JSON");
            const std::string s = j["s"].get<std::string>();
            check(contains(s, "bad") && contains(s, "end"), "invalid UTF-8 bytes kept around");
            check(s.find("\xEF\xBF\xBD") != std::string::npos, "invalid UTF-8 replaced with U+FFFD");
        }
    }

    // ---- (c) quote-aware attribute extraction ----
    {
        const std::string body =
            "<atem:function_calls>\n"
            "<atem:invoke desc=\"x name='wrong'\" name=\"real\">\n"
            "<atem:parameter desc=\"name='fake'\" name=\"k\">v</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>";
        const std::string text = " to=fallback<|message|>" + body + "<|eom|>";
        const Parsed p = check_streaming("quote-aware attrs double", text);
        check(p.tool_calls.size() == 1, "quote-aware attrs one call");
        check_str_eq(p.tool_calls[0].name, "real", "quote-aware invoke name");
        const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j.size() == 1 && j["k"] == "v", "quote-aware parameter key/value");
    }
    {
        const std::string body =
            "<atem:function_calls>\n"
            "<atem:invoke desc='x name=\"wrong2\"' name='real2'>\n"
            "<atem:parameter desc='name=\"fake2\"' name='k2'>v2</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>";
        const std::string text = " to=fallback2<|message|>" + body + "<|eom|>";
        const Parsed p = check_streaming("quote-aware attrs single", text);
        check(p.tool_calls.size() == 1, "quote-aware single one call");
        check_str_eq(p.tool_calls[0].name, "real2", "quote-aware single invoke name");
        const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j.size() == 1 && j["k2"] == "v2", "quote-aware single parameter key/value");
    }

    // ---- (d) tag-name boundary checks ----
    {
        const std::string body =
            "<atem:function_calls>\n"
            "<atem:invoke_other name=\"decoy\"><atem:parameter_x name=\"bad\">9</atem:parameter_x></atem:invoke_other>\n"
            "<atem:invoke name=\"f\">\n"
            "<atem:parameter_x name=\"decoy_key\">9</atem:parameter_x>\n"
            "<atem:parameter name=\"k\">v</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>";
        const std::string text = " to=f<|message|>" + body + "<|eom|>";
        const Parsed p = check_streaming("tag boundary checks", text);
        check(p.tool_calls.size() == 1 && p.seen == 1, "tag boundary one real call");
        check_str_eq(p.tool_calls[0].name, "f", "tag boundary call name");
        const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j.size() == 1 && j["k"] == "v", "tag boundary keeps only real parameter");
    }

    // ---- (e) tool schema lookup precision and nullable union type ----
    {
        nlohmann::ordered_json tlist = nlohmann::ordered_json::array();
        nlohmann::ordered_json ns = nlohmann::ordered_json::object();
        ns["type"] = "namespace";
        ns["name"] = "ns";
        ns["tools"] = nlohmann::ordered_json::array();
        nlohmann::ordered_json ns_member = nlohmann::ordered_json::object();
        ns_member["type"] = "function";
        ns_member["function"]["name"] = "run";
        ns_member["function"]["parameters"]["type"] = "object";
        ns_member["function"]["parameters"]["properties"]["p"]["type"] = "string";
        ns["tools"].push_back(ns_member);
        tlist.push_back(ns);
        nlohmann::ordered_json global = nlohmann::ordered_json::object();
        global["type"] = "function";
        global["function"]["name"] = "run";
        global["function"]["parameters"]["type"] = "object";
        global["function"]["parameters"]["properties"]["p"]["type"] = "integer";
        tlist.push_back(global);

        const std::string body_global =
            "<atem:function_calls>\n" + make_invoke("run", {{"p", "42"}}) + "</atem:function_calls>";
        const Parsed pg = check_streaming("tools global preference", " to=run<|message|>" + body_global + "<|eom|>",
                                          true, tlist);
        check(pg.tool_calls.size() == 1, "tools global preference call");
        const auto jg = nlohmann::ordered_json::parse(pg.tool_calls[0].arguments);
        check(jg["p"].is_number_integer() && jg["p"] == 42, "global exact run schema wins over ns.run");

        const std::string body_ns =
            "<atem:function_calls>\n" + make_invoke("ns.run", {{"p", "42"}}) + "</atem:function_calls>";
        const Parsed pn = check_streaming("tools qualified ns lookup", " to=ns.run<|message|>" + body_ns + "<|eom|>",
                                          true, tlist);
        check(pn.tool_calls.size() == 1, "tools qualified ns call");
        const auto jn = nlohmann::ordered_json::parse(pn.tool_calls[0].arguments);
        check(jn["p"].is_string() && jn["p"] == "42", "qualified ns.run schema used");

        nlohmann::ordered_json null_tools = nlohmann::ordered_json::array();
        nlohmann::ordered_json nf = nlohmann::ordered_json::object();
        nf["type"] = "function";
        nf["function"]["name"] = "nul";
        nf["function"]["parameters"]["type"] = "object";
        nf["function"]["parameters"]["properties"]["p"]["type"] =
            nlohmann::ordered_json::array({"string", "null"});
        nf["function"]["parameters"]["properties"]["q"]["type"] = "string";
        null_tools.push_back(nf);
        const std::string body_null =
            "<atem:function_calls>\n" + make_invoke("nul", {{"p", "null"}, {"q", "null"}}) + "</atem:function_calls>";
        const Parsed pnull = check_streaming("nullable union schema", " to=nul<|message|>" + body_null + "<|eom|>",
                                             true, null_tools);
        check(pnull.tool_calls.size() == 1, "nullable union call");
        const auto jnull = nlohmann::ordered_json::parse(pnull.tool_calls[0].arguments);
        check(jnull["p"].is_null(), "string|null schema allows JSON null");
        check(jnull["q"].is_string() && jnull["q"] == "null", "plain string schema keeps literal null string");

        const std::string body_str =
            "<atem:function_calls>\n" + make_invoke("nul", {{"p", "hello"}}) + "</atem:function_calls>";
        const Parsed pstr = check_streaming("nullable union string value", " to=nul<|message|>" + body_str + "<|eom|>",
                                            true, null_tools);
        check(pstr.tool_calls.size() == 1, "nullable union string call");
        const auto jstr = nlohmann::ordered_json::parse(pstr.tool_calls[0].arguments);
        check(jstr["p"].is_string() && jstr["p"] == "hello", "string|null schema keeps string");
    }

    // ---- (f) trailing whitespace at EOF after a channel is dropped ----
    {
        const std::string text = " to=user<|message|>Hello<|eot|>\n  \t";
        const Parsed p = check_streaming("trailing whitespace after channel", text);
        check_str_eq(p.content, "Hello", "trailing whitespace dropped from content");
        check_str_eq(p.reasoning, "", "trailing whitespace reasoning");
    }
    {
        const std::string text = " to=self<|message|>R<|eom|>\n";
        const Parsed p = check_streaming("trailing newline after reasoning", text);
        check_str_eq(p.reasoning, "R", "trailing newline reasoning kept");
        check_str_eq(p.content, "", "trailing newline not leaked into content");
    }
}

void test_parser_alignment() {
    auto make_flat_tool = [](const std::string& name, const std::string& prop, const std::string& type) {
        nlohmann::ordered_json t = nlohmann::ordered_json::object();
        t["type"] = "function";
        t["function"]["name"] = name;
        t["function"]["parameters"]["type"] = "object";
        t["function"]["parameters"]["properties"][prop]["type"] = type;
        return t;
    };

    // ---- (a) optional constrain=<ident> header suffix ----
    {
        const Parsed p = check_streaming("constrain user json",
                                         " to=user constrain=json<|message|>{\"ok\":1}<|eot|>");
        check_str_eq(p.reasoning, "", "constrain user reasoning");
        check_str_eq(p.content, "{\"ok\":1}", "constrain user content");
        check(p.tool_calls.empty() && p.seen == 0, "constrain user no tool calls");
    }
    {
        const std::string text =
            " to=self constrain=json<|message|>think<|eom|>"
            "<|start|>assistant to=commentary constrain=json<|message|>upd<|eom|>"
            "<|start|>assistant to=user constrain=json<|message|>ans<|eot|>";
        const Parsed p = check_streaming("constrain self commentary user", text);
        check_str_eq(p.reasoning, "think", "constrain self reasoning");
        check_str_eq(p.content, "updans", "constrain commentary/user content");
        check(p.tool_calls.empty() && p.seen == 0, "constrain self/commentary/user no tools");
    }
    {
        nlohmann::ordered_json ctools = nlohmann::ordered_json::array();
        ctools.push_back(make_flat_tool("get_weather", "city", "string"));
        ctools[0]["function"]["parameters"]["properties"]["zip"]["type"] = "string";
        const std::string body =
            "<atem:function_calls>\n" +
            make_invoke("get_weather", {{"city", "007"}, {"zip", "12345"}}) +
            "</atem:function_calls>";
        const std::string text = " to=get_weather constrain=json<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("constrain tool header", text, true, ctools);
        check(p.tool_calls.size() == 1 && p.seen == 1, "constrain tool call count");
        check_str_eq(p.tool_calls[0].name, "get_weather", "constrain tool name");
        const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j["city"].is_string() && j["city"] == "007", "constrain tool string city");
        check(j["zip"].is_string() && j["zip"] == "12345", "constrain tool string zip");
        check_str_eq(p.content, "", "constrain tool content");
        check_str_eq(p.reasoning, "", "constrain tool reasoning");
    }
    {
        // Recipient-route tool call (invoke without a name attribute) verifies constrain is stripped
        // before the recipient becomes the tool name.
        nlohmann::ordered_json ctools = nlohmann::ordered_json::array();
        ctools.push_back(make_flat_tool("get_weather", "city", "string"));
        const std::string body =
            "<atem:function_calls>\n<atem:invoke>\n"
            "<atem:parameter name=\"city\">007</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls>";
        const std::string text = " to=get_weather constrain=json<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("constrain tool recipient name", text, true, ctools);
        check(p.tool_calls.size() == 1 && p.seen == 1, "constrain tool recipient call count");
        check_str_eq(p.tool_calls[0].name, "get_weather", "constrain stripped from tool recipient");
        const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j["city"].is_string() && j["city"] == "007", "constrain tool recipient string city");
    }
    {
        const std::string text = " to=user constrain=<|message|>hello<|eot|>";
        const Parsed p = check_streaming("constrain empty ident rejected", text);
        check_str_eq(p.content, " to=user constrain=<|message|>hello",
                     "constrain empty ident falls back to content");
        check_str_eq(p.reasoning, "", "constrain empty ident reasoning");
        check(p.tool_calls.empty() && p.seen == 0, "constrain empty ident no tools");
    }
    {
        const std::string text = " to=user constrain=js!on<|message|>hello<|eot|>";
        const Parsed p = check_streaming("constrain non-ident char rejected", text);
        check_str_eq(p.content, " to=user constrain=js!on<|message|>hello",
                     "constrain non-ident falls back to content");
        check(p.tool_calls.empty() && p.seen == 0, "constrain non-ident no tools");
    }
    {
        const std::string text = " to=user constrain=json extra<|message|>hello<|eot|>";
        const Parsed p = check_streaming("constrain space rejected", text);
        check_str_eq(p.content, " to=user constrain=json extra<|message|>hello",
                     "constrain space falls back to content");
        check(p.tool_calls.empty() && p.seen == 0, "constrain space no tools");
    }
    {
        const std::string text = " to=user constrain<|message|>hello<|eot|>";
        const Parsed p = check_streaming("constrain missing equals rejected", text);
        check_str_eq(p.content, " to=user constrain<|message|>hello",
                     "constrain missing equals falls back to content");
        check(p.tool_calls.empty() && p.seen == 0, "constrain missing equals no tools");
    }
    {
        nlohmann::ordered_json ctools = nlohmann::ordered_json::array();
        ctools.push_back(make_flat_tool("get_weather", "city", "string"));
        const std::string body =
            "<atem:function_calls>\n" + make_invoke("get_weather", {{"city", "Paris"}}) +
            "</atem:function_calls>";
        const std::string text = " to=get_weather constrain=bad.on<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("constrain tool malformed rejected", text, true, ctools);
        check_str_eq(p.content,
                     " to=get_weather constrain=bad.on<|message|>" + body,
                     "constrain tool malformed literal content");
        check(p.tool_calls.empty() && p.seen == 0, "constrain tool malformed no tools");
    }

    // ---- (b) mid-body <|start|> stays literal in prose ----
    {
        const std::string q = "<|start|>assistant to=user<|message|>";
        const std::string text =
            " to=self<|message|>reason " + q + " tail<|eom|>"
            "<|start|>assistant to=commentary<|message|>comm " + q + " tail<|eom|>"
            "<|start|>assistant to=user<|message|>user " + q + " tail<|eot|>";
        const Parsed p = check_streaming("mid-body start literal", text);
        check_str_eq(p.reasoning, "reason " + q + " tail", "mid-body start reasoning");
        check_str_eq(p.content, "comm " + q + " tailuser " + q + " tail",
                     "mid-body start content");
        check(p.tool_calls.empty() && p.seen == 0, "mid-body start no tools");
    }

    // ---- (b) Markdown fences quote all controls; real close markers after fence transition ----
    {
        const std::string text =
            " to=user<|message|>Before\n"
            "```\n"
            "<|start|>assistant to=user<|message|>quoted\n"
            "<|eom|>\n"
            "<|eot|>\n"
            "```\n"
            "After<|eot|>";
        const Parsed p = check_streaming("backtick fence quotes markers", text);
        check_str_eq(p.content,
                     "Before\n```\n<|start|>assistant to=user<|message|>quoted\n<|eom|>\n<|eot|>\n```\nAfter",
                     "backtick fence literal content");
        check(p.tool_calls.empty() && p.seen == 0, "backtick fence no tools");
    }
    {
        const std::string text =
            " to=self<|message|>````\n"
            "```inner\n"
            "<|start|>assistant to=user<|message|>quoted\n"
            "<|eom|>\n"
            "```\n"
            "<|eot|>\n"
            "````\n"
            "done<|eom|>";
        const Parsed p = check_streaming("four backtick fence quotes markers", text);
        check_str_eq(p.reasoning,
                     "````\n```inner\n<|start|>assistant to=user<|message|>quoted\n<|eom|>\n```\n<|eot|>\n````\ndone",
                     "four backtick fence literal reasoning");
        check(p.tool_calls.empty() && p.seen == 0, "four backtick fence no tools");
    }
    {
        const std::string text =
            " to=commentary<|message|>~~~python\n"
            "<|eom|><|eot|><|start|>assistant to=user<|message|>\n"
            "~~~\n"
            "visible<|eot|>";
        const Parsed p = check_streaming("tilde fence quotes markers", text);
        check_str_eq(p.content,
                     "~~~python\n<|eom|><|eot|><|start|>assistant to=user<|message|>\n~~~\nvisible",
                     "tilde fence literal content");
        check(p.tool_calls.empty() && p.seen == 0, "tilde fence no tools");
    }
    {
        const std::string text =
            " to=user<|message|>```\n"
            "quoted <|eot|> <|eom|>\n"
            "```<|eot|>";
        const Parsed p = check_streaming("closing fence same line eot", text);
        check_str_eq(p.content, "```\nquoted <|eot|> <|eom|>\n```",
                     "closing fence same line eot content");
        check(p.tool_calls.empty() && p.seen == 0, "closing fence same line eot no tools");
    }
    {
        const std::string text =
            " to=self<|message|>~~~\n"
            "<|start|>assistant to=user<|message|>quoted\n"
            "~~~<|eom|>"
            "<|start|>assistant to=user<|message|>real<|eot|>";
        const Parsed p = check_streaming("closing tilde fence same line eom", text);
        check_str_eq(p.reasoning,
                     "~~~\n<|start|>assistant to=user<|message|>quoted\n~~~",
                     "closing tilde fence same line eom reasoning");
        check_str_eq(p.content, "real", "closing tilde fence same line eom content");
        check(p.tool_calls.empty() && p.seen == 0, "closing tilde fence same line eom no tools");
    }
    {
        const std::string text =
            " to=user<|message|>   ```\n"
            "<|eot|>\n"
            "   ```   <|eom|>";
        const Parsed p = check_streaming("three-space indented fence", text);
        check_str_eq(p.content, "   ```\n<|eot|>\n   ```   ",
                     "three-space indented fence content");
        check(p.tool_calls.empty() && p.seen == 0, "three-space indented fence no tools");
    }
    {
        const Parsed p = check_streaming("four-space indent is not fence",
                                         " to=user<|message|>    ```<|eot|>");
        check_str_eq(p.content, "    ```", "four-space indent content");
        check(p.tool_calls.empty() && p.seen == 0, "four-space indent no tools");
    }
    {
        const std::string text = " to=user<|message|>```a`b\n<|eot|>";
        const Parsed p = check_streaming("backtick info with backtick not fence", text);
        check_str_eq(p.content, "```a`b\n", "backtick info with backtick content");
        check(p.tool_calls.empty() && p.seen == 0, "backtick info with backtick no tools");
    }
    {
        const Parsed p = check_streaming("inline backticks not fence",
                                         " to=user<|message|>inline `code` done<|eot|>");
        check_str_eq(p.content, "inline `code` done", "inline backticks content");
        check(p.tool_calls.empty() && p.seen == 0, "inline backticks no tools");
    }

    // ---- (c) unambiguous name.name -> name ATEM fallback ----
    {
        nlohmann::ordered_json ftools = nlohmann::ordered_json::array();
        ftools.push_back(make_flat_tool("get_weather", "city", "string"));
        ftools[0]["function"]["parameters"]["properties"]["zip"]["type"] = "string";
        ftools[0]["function"]["parameters"]["properties"]["days"]["type"] = "integer";
        const std::string body =
            "<atem:function_calls>\n" +
            make_invoke("get_weather.get_weather", {{"city", "007"}, {"zip", "12345"}, {"days", "3"}}) +
            "</atem:function_calls>";
        const std::string text = " to=get_weather.get_weather<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("atem name.name fallback flat", text, true, ftools);
        check(p.tool_calls.size() == 1 && p.seen == 1, "atem fallback call count");
        check_str_eq(p.tool_calls[0].name, "get_weather", "atem fallback resolved flat name");
        const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j["city"].is_string() && j["city"] == "007", "atem fallback string schema city");
        check(j["zip"].is_string() && j["zip"] == "12345", "atem fallback string schema zip");
        check(j["days"].is_number_integer() && j["days"] == 3, "atem fallback integer schema days");
    }
    {
        // Direct declaration foo.foo (namespace foo member foo) must stay unchanged even with flat foo present.
        nlohmann::ordered_json ntools = nlohmann::ordered_json::array();
        ntools.push_back(make_flat_tool("foo", "other", "integer"));
        nlohmann::ordered_json ns = nlohmann::ordered_json::object();
        ns["type"] = "namespace";
        ns["name"] = "foo";
        ns["tools"] = nlohmann::ordered_json::array();
        nlohmann::ordered_json member = nlohmann::ordered_json::object();
        member["type"] = "function";
        member["function"]["name"] = "foo";
        member["function"]["parameters"]["type"] = "object";
        member["function"]["parameters"]["properties"]["code"]["type"] = "string";
        ns["tools"].push_back(member);
        ntools.push_back(ns);
        const std::string body =
            "<atem:function_calls>\n" + make_invoke("foo.foo", {{"code", "007"}}) +
            "</atem:function_calls>";
        const std::string text = " to=foo.foo<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("atem direct namespace foo.foo kept", text, true, ntools);
        check(p.tool_calls.size() == 1 && p.seen == 1, "atem direct namespace call count");
        check_str_eq(p.tool_calls[0].name, "foo.foo", "atem direct namespace name kept");
        const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j["code"].is_string() && j["code"] == "007", "atem direct namespace schema used");
    }
    {
        const std::string body =
            "<atem:function_calls>\n" + make_invoke("foo.foo", {{"x", "1"}}) +
            "</atem:function_calls>";
        const std::string text = " to=foo.foo<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("atem name.name unchanged without tools", text, true, nullptr);
        check(p.tool_calls.size() == 1 && p.seen == 1, "atem no tools call count");
        check_str_eq(p.tool_calls[0].name, "foo.foo", "atem no tools name unchanged");
        const auto j = nlohmann::ordered_json::parse(p.tool_calls[0].arguments);
        check(j["x"].is_number_integer() && j["x"] == 1, "atem no tools arg parsed");
    }
    {
        const std::string body =
            "<atem:function_calls>\n" + make_invoke("foo.foo", {{"x", "1"}}) +
            "</atem:function_calls>";
        const std::string text = " to=foo.foo<|message|>" + body + "<|eot|>";
        const Parsed p = check_streaming("atem name.name unchanged empty tools", text, true,
                                         nlohmann::ordered_json::array());
        check(p.tool_calls.size() == 1 && p.seen == 1, "atem empty tools call count");
        check_str_eq(p.tool_calls[0].name, "foo.foo", "atem empty tools name unchanged");
    }
}

// ---------------------------------------------------------------------------------------------------------
// Jinja / ChatTemplate tests
// ---------------------------------------------------------------------------------------------------------

std::string render_inline(const std::string& source, const nlohmann::ordered_json& vars) {
    g2e::ChatTemplate tpl(source);
    return tpl.render(vars);
}

void test_jinja_helpers() {
    const nlohmann::ordered_json empty = nlohmann::ordered_json::object();
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"{{ false is sameas false }}", "True"},
        {"{{ true is sameas(true) }}", "True"},
        {"{{ false is sameas(false) }}", "True"},
        {"{{ false is not sameas(false) }}", "False"},
        {"{{ 0 is sameas(false) }}", "False"},
        {"{{ none is sameas(false) }}", "False"},
        {"{{ none is sameas(none) }}", "True"},
        {"{{ missing is sameas(false) }}", "False"},
        {"{{ missing is sameas(missing2) }}", "True"},
        {"{{ 1 is sameas(1) }}", "True"},
        {"{{ 1 is sameas(2) }}", "False"},
        {"{{ \"abc\" is sameas(\"abc\") }}", "True"},
        {"{{ \"abc\" is sameas(\"abd\") }}", "False"},
        {"{{ \"1\" is sameas(1) }}", "False"},
        {"{{ [1,2,1,3,2] | unique | join(',') }}", "1,2,3"},
        {"{{ [3,1,3,2,1] | unique | join(',') }}", "3,1,2"},
        {"{{ ['A','a','b','B','A'] | unique | join(',') }}", "A,b"},
        {"{{ ['A','a','b','B','A'] | unique(case_sensitive=true) | join(',') }}", "A,a,b,B"},
        {"{{ ['b','A','a'] | unique(case_sensitive=true) | sort(case_sensitive=true) | join(',') }}", "A,a,b"},
        {"{{ [1, 1.0, 2] | unique | join(',') }}", "1,2"},
        {"{{ [{'k':'x','v':1},{'k':'X','v':2},{'k':'y','v':3}] | unique(attribute='k') | map(attribute='v') | join(',') }}", "1,3"},
        {"{{ [{'k':'x','v':1},{'k':'X','v':2},{'k':'y','v':3}] | unique(case_sensitive=true, attribute='k') | map(attribute='v') | join(',') }}", "1,2,3"},
        {"{{ [[1,'a'],[1,'b'],[2,'c']] | unique(attribute=0) | map(attribute=1) | join(',') }}", "a,c"},
        {"{{ ['x','X','y'] | unique(true) | join(',') }}", "x,X,y"},
        // binary test syntax parsed from tokens, never raw string rewrite
        {"{{ 'literal: is sameas false' }}", "literal: is sameas false"},
        {"{{ \"literal: is sameas false\" }}", "literal: is sameas false"},
        {"{% set false_var = false %}{{ false is sameas false_var }}", "True"},
        {"{% set false_var = false %}{{ true is sameas false_var }}", "False"},
        {"{% set x = 3 %}{{ x is eq 3 }}", "True"},
        {"{% set x = 3 %}{{ x is not eq 3 }}", "False"},
        {"{% set x = 1 %}{{ x is not sameas true }}", "True"},
        {"{% set x = true %}{{ x is sameas true }}", "True"},
        {"{% set x = none %}{{ x is sameas none }}", "True"},
        {"{{ false is  not  sameas  false }}", "False"},
        {"{{ true is  not  sameas  false }}", "True"},
        {"{% set x = 3 %}{{ x   is   eq   3 }}", "True"},
        {"{{ 6 is divisibleby 3 }}", "True"},
        {"{{ 7 is divisibleby 3 }}", "False"},
        {"{{ 3 is in [1, 2, 3] }}", "True"},
        {"{{ 4 is not in [1, 2, 3] }}", "True"},
        // HF transformers tojson defaults: ensure_ascii=False, sort_keys=False, no HTML escaping
        {"{{ {'b': 1, 'a': 2} | tojson }}", "{\"b\": 1, \"a\": 2}"},
        {"{{ {'b': 1, 'a': 2} | tojson(sort_keys=true) }}", "{\"a\": 2, \"b\": 1}"},
        {"{{ {'a': '<&>'} | tojson }}", "{\"a\": \"<&>\"}"},
        {"{{ {'a': '<&>'} | tojson(ensure_ascii=true) }}", "{\"a\": \"<&>\"}"},
        {"{{ '한글' | tojson }}", "\"한글\""},
        {"{{ '한글' | tojson(ensure_ascii=true) }}", "\"\\ud55c\\uae00\""},
    };
    for (const auto& [tmpl, want] : cases) {
        check_str_eq(render_inline(tmpl, empty), want, "inline jinja: " + tmpl);
    }
}

nlohmann::ordered_json make_basic_vars() {
    nlohmann::ordered_json vars = nlohmann::ordered_json::object();
    nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
    nlohmann::ordered_json user;
    user["role"] = "user";
    user["content"] = "What is the capital of France?";
    msgs.push_back(user);
    vars["messages"] = msgs;
    vars["bos_token"] = "<|begin_of_text|>";
    vars["add_generation_prompt"] = true;
    vars["current_date"] = "2026-12-20";
    return vars;
}

nlohmann::ordered_json make_fn_tool(const std::string& name, const std::string& desc,
                                    const nlohmann::ordered_json& props, bool has_additional_props = false) {
    nlohmann::ordered_json t = nlohmann::ordered_json::object();
    t["type"] = "function";
    nlohmann::ordered_json fn = nlohmann::ordered_json::object();
    fn["name"] = name;
    fn["description"] = desc;
    nlohmann::ordered_json params = nlohmann::ordered_json::object();
    params["type"] = "object";
    params["properties"] = props;
    if (has_additional_props) params["additionalProperties"] = true;
    fn["parameters"] = params;
    t["function"] = fn;
    return t;
}

nlohmann::ordered_json make_fn_member(const std::string& name, const std::string& desc,
                                      const std::string& defer_mode /* "true" | "false" | "omit" */) {
    nlohmann::ordered_json t = nlohmann::ordered_json::object();
    t["type"] = "function";
    nlohmann::ordered_json fn = nlohmann::ordered_json::object();
    fn["name"] = name;
    fn["description"] = desc;
    fn["parameters"]["type"] = "object";
    fn["parameters"]["properties"]["x"]["type"] = "string";
    if (defer_mode == "true") fn["defer_loading"] = true;
    else if (defer_mode == "false") fn["defer_loading"] = false;
    t["function"] = fn;
    return t;
}

void test_chat_template(const std::string& template_path) {
    if (!std::ifstream(template_path).good()) {
        std::cout << "[skip] Muse chat_template.jinja not found at " << template_path << "\n";
        return;
    }
    const std::string src = read_file(template_path);

    // (a) plain QA chat with bos_token and default reasoning effort (xhigh -> 512)
    {
        const std::string out = render_inline(src, make_basic_vars());
        check(starts_with(out, "<|begin_of_text|><|start|>system<|message|>"
                               "You are an open source large language model trained by Meta Superintelligence Labs"),
              "template basic starts with system header");
        check(contains(out, "Knowledge cutoff: 2026-02-28."), "template basic cutoff");
        check(contains(out, "Current date: 2026-12-20."), "template basic current date");
        check(contains(out, "Reasoning strength: 512."), "template basic default reasoning xhigh");
        check(contains(out, "Use the appropriate recipient for each message:"), "template basic recipients intro");
        check(contains(out, "\"self\": private reasoning and tool planning."), "template basic self recipient");
        check(contains(out, "\"commentary\": user-visible intermediate updates"), "template basic commentary recipient");
        check(contains(out, "\"user\": messages that end the assistant turn"), "template basic user recipient");
        check(contains(out, "<|start|>user<|message|>What is the capital of France?<|eot|>"
                            "<|start|>assistant"),
              "template basic user turn + generation prompt");
        check(ends_with(out, "<|start|>assistant"), "template basic ends with generation prompt");
    }

    // (b) all 4 reasoning_effort levels + default
    {
        const std::vector<std::pair<std::string, std::string>> efforts = {
            {"low", "8"}, {"medium", "32"}, {"high", "256"}, {"xhigh", "512"}};
        for (const auto& [level, strength] : efforts) {
            nlohmann::ordered_json vars = make_basic_vars();
            vars["reasoning_effort"] = level;
            const std::string out = render_inline(src, vars);
            check(contains(out, "Reasoning strength: " + strength + "."), "template effort " + level);
        }
        const std::string def = render_inline(src, make_basic_vars());
        check(contains(def, "Reasoning strength: 512."), "template default effort xhigh");
        // system instruction rewrites and suppression
        nlohmann::ordered_json vars = make_basic_vars();
        nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
        nlohmann::ordered_json sys;
        sys["role"] = "system";
        sys["content"] = "Reasoning effort and REASONING EFFORT and reasoning effort";
        msgs.push_back(sys);
        nlohmann::ordered_json user;
        user["role"] = "user";
        user["content"] = "hi";
        msgs.push_back(user);
        vars["messages"] = msgs;
        const std::string out = render_inline(src, vars);
        check(contains(out, "Reasoning strength and REASONING STRENGTH and reasoning strength"),
              "template system reasoning effort rewrite");
        check(contains(out, "Reasoning strength: 512."), "template default strength still added");

        nlohmann::ordered_json vars2 = make_basic_vars();
        nlohmann::ordered_json msgs2 = nlohmann::ordered_json::array();
        nlohmann::ordered_json sys2;
        sys2["role"] = "system";
        sys2["content"] = "Reasoning strength: custom.";
        msgs2.push_back(sys2);
        nlohmann::ordered_json user2;
        user2["role"] = "user";
        user2["content"] = "hi";
        msgs2.push_back(user2);
        vars2["messages"] = msgs2;
        const std::string out2 = render_inline(src, vars2);
        check(contains(out2, "Reasoning strength: custom."), "template system strength kept");
        check(!contains(out2, "Reasoning strength: 512."), "template default strength suppressed");
    }

    // (c) tools: regular, namespace, deferred namespace with mixed defer_loading, deferred_render_mode, unique/sort
    {
        nlohmann::ordered_json tools = nlohmann::ordered_json::array();
        nlohmann::ordered_json props = nlohmann::ordered_json::object();
        props["city"]["type"] = "string";
        tools.push_back(make_fn_tool("get_weather", "Get weather", props));
        tools.push_back(make_fn_tool("ping", "Ping", nlohmann::ordered_json::object()));

        nlohmann::ordered_json math_ns = nlohmann::ordered_json::object();
        math_ns["type"] = "namespace";
        math_ns["name"] = "math";
        math_ns["description"] = "Math helpers";
        math_ns["defer_loading"] = false;
        math_ns["tools"] = nlohmann::ordered_json::array();
        math_ns["tools"].push_back(make_fn_member("add", "Add", "false"));
        math_ns["tools"].push_back(make_fn_member("mul", "Mul", "true"));
        math_ns["tools"].push_back(make_fn_member("div", "Div", "omit"));
        tools.push_back(math_ns);

        nlohmann::ordered_json nsdef = nlohmann::ordered_json::object();
        nsdef["type"] = "namespace";
        nsdef["name"] = "nsdef";
        nsdef["description"] = "Deferred helpers";
        nsdef["defer_loading"] = true;
        nsdef["tools"] = nlohmann::ordered_json::array();
        nsdef["tools"].push_back(make_fn_member("alpha", "Alpha", "true"));
        nsdef["tools"].push_back(make_fn_member("beta", "Beta", "false"));
        nsdef["tools"].push_back(make_fn_member("gamma", "Gamma", "omit"));
        tools.push_back(nsdef);

        for (const char* ns_name : {"dup", "dup", "Git", "git"}) {
            nlohmann::ordered_json ns = nlohmann::ordered_json::object();
            ns["type"] = "namespace";
            ns["name"] = ns_name;
            ns["description"] = "";
            ns["defer_loading"] = false;
            ns["tools"] = nlohmann::ordered_json::array();
            tools.push_back(ns);
        }

        nlohmann::ordered_json vars = make_basic_vars();
        vars["tools"] = tools;
        const std::string out = render_inline(src, vars);
        check(contains(out, "\"name\": \"get_weather\""), "template tools get_weather");
        check(contains(out, "\"additionalProperties\": false"), "template tools adds additionalProperties false");
        check(contains(out, "\"name\": \"ping\""), "template tools ping");
        check(contains(out, "\"properties\": {}"), "template tools empty properties");
        check(contains(out, "\"name\": \"math\""), "template tools math namespace");
        check(contains(out, "\"name\": \"math.add\""), "template tools math.add");
        check(contains(out, "\"name\": \"math.mul\""), "template tools math.mul");
        check(contains(out, "\"name\": \"math.div\""), "template tools math.div");
        check(contains(out, "\"name\": \"nsdef.beta\""), "template deferred ns eager beta rendered");
        check(!contains(out, "\"name\": \"nsdef.alpha\""), "template deferred ns non-eager alpha omitted");
        check(!contains(out, "\"name\": \"nsdef.gamma\""), "template deferred ns non-eager gamma omitted");
        check(contains(out, "[deferred: use tool_search to discover functions]"),
              "template deferred ns description suffix");
        check(contains(out, "deferred: use tool_search to load full schema"),
              "template fn_line deferred description tag");
        check(count_occurrences(out, "\"dup.*\"") == 1, "template unique case-sensitive dedups dup.*");
        const size_t p_git = out.find("\"Git.*\"");
        const size_t p_dup = out.find("\"dup.*\"");
        const size_t p_git_l = out.find("\"git.*\"");
        const size_t p_math = out.find("\"math.*\"");
        const size_t p_nsdef = out.find("\"nsdef.*\"");
        check(p_git != std::string::npos && p_dup != std::string::npos && p_git_l != std::string::npos &&
              p_math != std::string::npos && p_nsdef != std::string::npos,
              "template recipients all present");
        check(p_git < p_dup && p_dup < p_git_l && p_git_l < p_math && p_math < p_nsdef,
              "template recipients sorted case-sensitively");
        check(contains(out, "\"nsdef.*\", \"user\"."), "template recipients end with user");

        // deferred_render_mode tool_name_only renders all members of deferred namespaces
        vars["deferred_render_mode"] = "tool_name_only";
        const std::string out2 = render_inline(src, vars);
        check(contains(out2, "\"name\": \"nsdef.alpha\""), "template tool_name_only alpha");
        check(contains(out2, "\"name\": \"nsdef.beta\""), "template tool_name_only beta");
        check(contains(out2, "\"name\": \"nsdef.gamma\""), "template tool_name_only gamma");
        check(contains(out2, "[deferred: use tool_search to load descriptions and schemas]"),
              "template tool_name_only ns description");
    }

    // (d) multi-turn: assistant reasoning_content + tool_calls + role=tool lookup by tool_call_id
    {
        nlohmann::ordered_json vars = make_basic_vars();
        nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
        nlohmann::ordered_json user;
        user["role"] = "user";
        user["content"] = "Weather in Paris?";
        msgs.push_back(user);

        nlohmann::ordered_json asst = nlohmann::ordered_json::object();
        asst["role"] = "assistant";
        asst["reasoning_content"] = "I should call get_weather.";
        asst["content"] = "";
        nlohmann::ordered_json tcs = nlohmann::ordered_json::array();
        nlohmann::ordered_json tc1 = nlohmann::ordered_json::object();
        tc1["id"] = "call_aaa";
        tc1["type"] = "function";
        tc1["function"]["name"] = "get_weather";
        tc1["function"]["arguments"] = nlohmann::ordered_json::object();
        tc1["function"]["arguments"]["city"] = "Paris";
        tc1["function"]["arguments"]["days"] = 3;
        tc1["function"]["arguments"]["note"] = "a&b\"c'd<e";
        tcs.push_back(tc1);
        nlohmann::ordered_json tc2 = nlohmann::ordered_json::object();
        tc2["id"] = "call_bbb";
        tc2["type"] = "function";
        tc2["function"]["name"] = "calc&x";
        tc2["function"]["arguments"] = nlohmann::ordered_json::object();
        tc2["function"]["arguments"]["k&<>"] = "v";
        tc2["function"]["arguments"]["b"] = true;
        tc2["function"]["arguments"]["n"] = nullptr;
        tc2["function"]["arguments"]["arr"] = nlohmann::ordered_json::parse("[1,2]");
        tcs.push_back(tc2);
        asst["tool_calls"] = tcs;
        msgs.push_back(asst);

        nlohmann::ordered_json tool_msg = nlohmann::ordered_json::object();
        tool_msg["role"] = "tool";
        tool_msg["tool_call_id"] = "call_bbb";
        tool_msg["content"] = "Sunny";
        msgs.push_back(tool_msg);

        nlohmann::ordered_json tool_msg2 = nlohmann::ordered_json::object();
        tool_msg2["role"] = "tool";
        tool_msg2["name"] = "explicit_name";
        tool_msg2["content"] = "OK";
        msgs.push_back(tool_msg2);

        vars["messages"] = msgs;
        const std::string out = render_inline(src, vars);
        check(contains(out, "<|start|>assistant to=self<|message|>I should call get_weather.<|eom|>"),
              "template assistant reasoning channel");
        check(contains(out, "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
                            "<atem:invoke name=\"get_weather\">"),
              "template assistant tool call opening");
        check(contains(out, "<atem:parameter name=\"city\">Paris</atem:parameter>"),
              "template render_atem string arg");
        check(contains(out, "<atem:parameter name=\"days\">3</atem:parameter>"),
              "template render_atem int arg");
        check(contains(out, "<atem:parameter name=\"note\">a&b\"c'd<e</atem:parameter>"),
              "template render_atem special string value");
        check(contains(out, "<|start|>assistant to=calc&x<|message|>"),
              "template tool call recipient header");
        check(contains(out, "<atem:parameter name=\"k&amp;&lt;&gt;\">v</atem:parameter>"),
              "template render_atem escaped attr key");
        check(contains(out, "<atem:parameter name=\"b\">true</atem:parameter>"),
              "template render_atem bool arg");
        check(contains(out, "<atem:parameter name=\"n\">null</atem:parameter>"),
              "template render_atem null arg");
        check(contains(out, "<atem:parameter name=\"arr\">[1, 2]</atem:parameter>"),
              "template render_atem array arg");
        check(contains(out, "<|start|>tool calc&x<|message|><tool_output name=\"calc&amp;x\">\nSunny\n</tool_output><|eot|>"),
              "template role tool lookup by tool_call_id");
        check(contains(out, "<|start|>tool explicit_name<|message|><tool_output name=\"explicit_name\">\nOK\n</tool_output><|eot|>"),
              "template role tool explicit name");
    }

    // (e) response_format json_schema
    {
        nlohmann::ordered_json vars = make_basic_vars();
        nlohmann::ordered_json rf = nlohmann::ordered_json::object();
        rf["type"] = "json_schema";
        rf["json_schema"]["schema"] = nlohmann::ordered_json::parse(
            "{\"type\":\"object\",\"properties\":{\"answer\":{\"type\":\"string\"}}}");
        vars["response_format"] = rf;
        const std::string out = render_inline(src, vars);
        check(contains(out, "In your final response to the user's latest message the output must adhere to the following json schema: "
                            "{\"type\": \"object\", \"properties\": {\"answer\": {\"type\": \"string\"}}}"),
              "template response_format schema line");
    }
}

void test_other_model_templates() {
    // Explicit regression checks for Qwen3.8-27B-FP8 and Inkling-2-Mini templates:
    // original HF tojson defaults (ensure_ascii=false, sort_keys=false, no HTML escaping).
    {
        const std::string path = default_models_dir() + "/Qwen3.8-27B-FP8/chat_template.jinja";
        if (std::ifstream(path).good()) {
            const std::string src = read_file(path);
            nlohmann::ordered_json vars = nlohmann::ordered_json::object();
            vars["add_generation_prompt"] = true;
            vars["messages"] = nlohmann::ordered_json::array();
            nlohmann::ordered_json user = nlohmann::ordered_json::object();
            user["role"] = "user";
            user["content"] = "한글 질문 <>&'";
            vars["messages"].push_back(user);

            nlohmann::ordered_json tools = nlohmann::ordered_json::array();
            nlohmann::ordered_json tool = nlohmann::ordered_json::object();
            tool["type"] = "function";
            nlohmann::ordered_json fn = nlohmann::ordered_json::object();
            fn["description"] = "검색 도구 <>&'";
            fn["name"] = "검색_search";
            nlohmann::ordered_json params = nlohmann::ordered_json::object();
            params["type"] = "object";
            nlohmann::ordered_json props = nlohmann::ordered_json::object();
            props["z_key"] = nlohmann::ordered_json::object();
            props["z_key"]["type"] = "string";
            props["z_key"]["description"] = "마지막 <>&'";
            props["a_key"] = nlohmann::ordered_json::object();
            props["a_key"]["type"] = "integer";
            params["properties"] = props;
            fn["parameters"] = params;
            tool["function"] = fn;
            tools.push_back(tool);
            vars["tools"] = tools;

            const std::string out = render_inline(src, vars);
            check(contains(out, "한글 질문 <>&'"), "qwen3.8 raw Korean/special content");
            check(contains(out, "검색 도구 <>&'"), "qwen3.8 raw Korean/special tool description");
            check(contains(out, "마지막 <>&'"), "qwen3.8 raw Korean/special schema description");
            check(!contains(out, "\\u003c") && !contains(out, "\\u003e") &&
                  !contains(out, "\\u0026") && !contains(out, "\\u0027"),
                  "qwen3.8 no HTML unicode escaping in tojson");
            check(!contains(out, "\\ud55c") && !contains(out, "\\uae00"),
                  "qwen3.8 no ASCII escaping of Korean");
            check(contains(out, "\"type\": \"function\", \"function\": {"),
                  "qwen3.8 tool key order type then function");
            const size_t p_desc = out.find("\"description\": \"검색 도구");
            const size_t p_name = out.find("\"name\": \"검색_search\"");
            check(p_desc != std::string::npos && p_name != std::string::npos && p_desc < p_name,
                  "qwen3.8 function key order description then name");
            const size_t p_z = out.find("\"z_key\"");
            const size_t p_a = out.find("\"a_key\"");
            check(p_z != std::string::npos && p_a != std::string::npos && p_z < p_a,
                  "qwen3.8 schema key order z_key then a_key");
        }
    }
    {
        const std::string path = default_models_dir() + "/Inkling-2-Mini/chat_template.jinja";
        if (std::ifstream(path).good()) {
            const std::string src = read_file(path);
            nlohmann::ordered_json vars = nlohmann::ordered_json::object();
            vars["messages"] = nlohmann::ordered_json::array();

            nlohmann::ordered_json user = nlohmann::ordered_json::object();
            user["role"] = "user";
            user["content"] = "안녕 <>&'";
            vars["messages"].push_back(user);

            nlohmann::ordered_json assistant = nlohmann::ordered_json::object();
            assistant["role"] = "assistant";
            assistant["content"] = "결과 <>&'";
            nlohmann::ordered_json tcs = nlohmann::ordered_json::array();
            nlohmann::ordered_json tc = nlohmann::ordered_json::object();
            tc["type"] = "function";
            tc["function"]["name"] = "검색";
            nlohmann::ordered_json args = nlohmann::ordered_json::object();
            args["z_key"] = "한글 <>&'";
            args["a_key"] = 42;
            nlohmann::ordered_json obj = nlohmann::ordered_json::object();
            obj["b"] = 1;
            obj["a"] = 2;
            args["obj"] = obj;
            tc["function"]["arguments"] = args;
            tcs.push_back(tc);
            assistant["tool_calls"] = tcs;
            vars["messages"].push_back(assistant);

            nlohmann::ordered_json tools = nlohmann::ordered_json::array();
            nlohmann::ordered_json tool = nlohmann::ordered_json::object();
            tool["type"] = "function";
            tool["function"]["name"] = "검색";
            tool["function"]["description"] = "설명 <>&'";
            tool["function"]["parameters"]["type"] = "object";
            nlohmann::ordered_json props = nlohmann::ordered_json::object();
            props["z_key"]["type"] = "string";
            props["a_key"]["type"] = "integer";
            tool["function"]["parameters"]["properties"] = props;
            tools.push_back(tool);
            vars["tools"] = tools;

            const std::string out = render_inline(src, vars);
            check(contains(out, "안녕 <>&'"), "inkling2 raw Korean/special user content");
            check(contains(out, "결과 <>&'"), "inkling2 raw Korean/special assistant content");
            check(contains(out, "설명 <>&'"), "inkling2 raw Korean/special tool description");
            check(contains(out, "한글 <>&'"), "inkling2 raw Korean/special tool argument");
            check(!contains(out, "\\u003c") && !contains(out, "\\u003e") &&
                  !contains(out, "\\u0026") && !contains(out, "\\u0027"),
                  "inkling2 no HTML unicode escaping in tojson");
            check(!contains(out, "\\ud55c") && !contains(out, "\\uae00"),
                  "inkling2 no ASCII escaping of Korean");
            // sort_keys=true remains honored where requested (tool specs)
            const size_t spec_z = out.find("\"z_key\":{\"type\":\"string\"}");
            const size_t spec_a = out.find("\"a_key\":{\"type\":\"integer\"}");
            check(spec_a != std::string::npos && spec_z != std::string::npos && spec_a < spec_z,
                  "inkling2 explicit sort_keys=true sorts spec properties");
            // default tojson on argument values preserves insertion order
            check(contains(out, "\"obj\":{\"b\":1,\"a\":2}"), "inkling2 default tojson preserves value key order");
            check(!contains(out, "\"obj\":{\"a\":2,\"b\":1}"), "inkling2 default tojson does not sort value keys");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Tokenizer tests
// ---------------------------------------------------------------------------------------------------------

void test_tokenizer(const std::string& tokenizer_path) {
    g2e::Tokenizer tok(tokenizer_path);
    const std::vector<int32_t> got = tok.encode("<|begin_of_text|>The capital of France is", true);
    const std::vector<int32_t> want = {200000, 954, 7963, 323, 11698, 373};
    check(got == want, "tokenizer encode expected [200000, 954, 7963, 323, 11698, 373], got " + json_dump(got));

    check(tok.token_id("<|begin_of_text|>") == 200000, "token_id begin_of_text");
    check(tok.token_id("<|end_of_text|>") == 200001, "token_id end_of_text");
    check(tok.token_id("<|eom|>") == 200007, "token_id eom");
    check(tok.token_id("<|eot|>") == 200008, "token_id eot");
    check(tok.token_id("<|finetune_right_pad|>") == 200018, "token_id pad");
    check(tok.token_id("<|start|>") == 200022, "token_id start");
    check(tok.token_id("<|message|>") == 200023, "token_id message");

    check(!tok.is_special(200022), "<|start|> must be visible when skip_special_tokens=true");
    check(!tok.is_special(200023), "<|message|> must be visible when skip_special_tokens=true");
    check(!tok.is_special(200007), "<|eom|> must be visible when skip_special_tokens=true");
    check(tok.is_special(200000), "<|begin_of_text|> remains special");
    check(tok.is_special(200001), "<|end_of_text|> remains special");
    check(tok.is_special(200008), "<|eot|> remains special");
    check(tok.is_special(200018), "<|finetune_right_pad|> remains special");
    check(!tok.is_special(954), "normal vocab id is not special");

    check(tok.encode("<|start|>", true) == std::vector<int32_t>{200022}, "encode <|start|>");
    check(tok.encode("<|message|>", true) == std::vector<int32_t>{200023}, "encode <|message|>");
    check(tok.encode("<|eom|>", true) == std::vector<int32_t>{200007}, "encode <|eom|>");
    check(tok.encode("<|eot|>", true) == std::vector<int32_t>{200008}, "encode <|eot|>");

    const std::string probe =
        "<|begin_of_text|>A<|start|>B<|message|>C<|eom|>D<|end_of_text|>E<|eot|>F<|finetune_right_pad|>G";
    const auto pids = tok.encode(probe, true);
    check_str_eq(tok.decode(pids, false), probe, "decode keep special roundtrip");
    check_str_eq(tok.decode(pids, true), "A<|start|>B<|message|>C<|eom|>DEFG",
                 "decode skip_special keeps start/message/eom and strips begin/end/eot/pad");
}

void run_all_tests(const std::string& tokenizer_path, const std::string& template_path) {
    test_jinja_helpers();
    test_chat_template(template_path);
    test_other_model_templates();
    if (std::ifstream(tokenizer_path).good()) {
        test_tokenizer(tokenizer_path);
    } else {
        std::cout << "[skip] Muse tokenizer.json not found at " << tokenizer_path << "\n";
    }
    test_parser();
    test_parser_alignment();
    std::cout << "ALL TESTS PASSED (" << g_checks << " checks)\n";
}

// ---------------------------------------------------------------------------------------------------------
// CLI helpers
// ---------------------------------------------------------------------------------------------------------

nlohmann::ordered_json read_json_file(const std::string& path) {
    const std::string content = read_file(path);
    auto j = nlohmann::ordered_json::parse(content, nullptr, false);
    if (j.is_discarded()) throw std::runtime_error("invalid JSON in " + path);
    return j;
}

std::string render_template_cli(const std::string& vars_path, const std::string& template_path) {
    const std::string src = read_file(template_path);
    const nlohmann::ordered_json vars = read_json_file(vars_path);
    if (!vars.is_object()) throw std::runtime_error("template vars must be a JSON object");
    g2e::ChatTemplate tpl(src);
    return tpl.render(vars);
}

int parse_case_cli(const std::string& case_path) {
    const nlohmann::ordered_json j = read_json_file(case_path);
    if (!j.is_object()) throw std::runtime_error("parse case must be a JSON object");
    const bool parse_reasoning = j.value("parse_reasoning", true);
    nlohmann::ordered_json tools = nullptr;
    if (j.contains("tools")) tools = j["tools"];

    g2e::MuseParser parser(parse_reasoning, tools);
    Parsed agg;
    if (j.contains("chunks") && j["chunks"].is_array()) {
        const bool final_on_last = j.value("final_on_last", false);
        const auto& chunks = j["chunks"];
        for (size_t i = 0; i < chunks.size(); ++i) {
            const bool final = final_on_last && i + 1 == chunks.size();
            append_delta(agg, parser.feed(chunks[i].get<std::string>(), final));
        }
        if (!final_on_last || chunks.empty()) append_delta(agg, parser.feed("", true));
    } else {
        const std::string text = j.value("text", std::string());
        const std::string mode = j.value("mode", std::string("oneshot"));
        if (mode == "byte") {
            for (char c : text) append_delta(agg, parser.feed(std::string(1, c), false));
            append_delta(agg, parser.feed("", true));
        } else if (mode == "random") {
            const uint32_t seed = j.value("seed", 12345u);
            for (const auto& chunk : split_random(text, seed)) append_delta(agg, parser.feed(chunk, false));
            append_delta(agg, parser.feed("", true));
        } else {
            const bool final = j.value("final", true);
            append_delta(agg, parser.feed(text, final));
            if (!final) append_delta(agg, parser.feed("", true));
        }
    }
    agg.seen = parser.tool_calls_seen();
    nlohmann::ordered_json out = nlohmann::ordered_json::object();
    out["reasoning"] = agg.reasoning;
    out["content"] = agg.content;
    out["tool_calls"] = nlohmann::ordered_json::array();
    for (const auto& tc : agg.tool_calls) {
        nlohmann::ordered_json c = nlohmann::ordered_json::object();
        c["id"] = tc.id;
        c["name"] = tc.name;
        c["arguments"] = tc.arguments;
        out["tool_calls"].push_back(c);
    }
    out["tool_calls_seen"] = agg.seen;
    std::cout << out.dump() << "\n";
    return 0;
}

int print_help() {
    std::cout <<
        "Usage:\n"
        "  muse_parser_test [--self-test]\n"
        "  muse_parser_test --render-template <vars.json> [--template <chat_template.jinja>]\n"
        "  muse_parser_test --parse-case <case.json>\n"
        "  muse_parser_test --tokenize <text> [--tokenizer <tokenizer.json>]\n"
        "  muse_parser_test --tokenize-test [--tokenizer <tokenizer.json>]\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode;
        std::string arg;
        const std::string model_dir = default_muse_model_dir();
        std::string template_path = model_dir + "/chat_template.jinja";
        std::string tokenizer_path = model_dir + "/tokenizer.json";
        std::vector<std::string> positional;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--help" || a == "-h") return print_help();
            if (a == "--template" && i + 1 < argc) { template_path = argv[++i]; continue; }
            if (a == "--tokenizer" && i + 1 < argc) { tokenizer_path = argv[++i]; continue; }
            if ((a == "--render-template" || a == "--parse-case" || a == "--tokenize") && i + 1 < argc) {
                mode = a;
                arg = argv[++i];
                continue;
            }
            if (a == "--tokenize-test" || a == "--self-test" || a == "--tests" || a == "--parser-test") {
                mode = a;
                continue;
            }
            positional.push_back(a);
        }
        if (!positional.empty() && mode.empty()) {
            std::cerr << "unexpected argument: " << positional[0] << "\n";
            return 2;
        }
        if (mode.empty() || mode == "--self-test" || mode == "--tests" || mode == "--parser-test") {
            run_all_tests(tokenizer_path, template_path);
            return 0;
        }
        if (mode == "--render-template") {
            const std::string rendered = render_template_cli(arg, template_path);
            std::cout << rendered;
            return 0;
        }
        if (mode == "--parse-case") {
            return parse_case_cli(arg);
        }
        if (mode == "--tokenize") {
            g2e::Tokenizer tok(tokenizer_path);
            const auto ids = tok.encode(arg, true);
            std::cout << json_dump(ids) << "\n";
            return 0;
        }
        if (mode == "--tokenize-test") {
            test_tokenizer(tokenizer_path);
            nlohmann::ordered_json out = nlohmann::ordered_json::object();
            out["ok"] = true;
            out["encode"] = nlohmann::ordered_json::array();
            g2e::Tokenizer tok(tokenizer_path);
            out["encode"] = tok.encode("<|begin_of_text|>The capital of France is", true);
            out["is_special"] = nlohmann::ordered_json::object();
            out["is_special"]["<|start|>"] = tok.is_special(200022);
            out["is_special"]["<|message|>"] = tok.is_special(200023);
            out["is_special"]["<|eom|>"] = tok.is_special(200007);
            out["is_special"]["<|eot|>"] = tok.is_special(200008);
            out["is_special"]["<|begin_of_text|>"] = tok.is_special(200000);
            out["is_special"]["<|end_of_text|>"] = tok.is_special(200001);
            out["is_special"]["<|finetune_right_pad|>"] = tok.is_special(200018);
            std::cout << out.dump() << "\n";
            return 0;
        }
        std::cerr << "unknown arguments\n";
        return print_help() ? 2 : 2;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
