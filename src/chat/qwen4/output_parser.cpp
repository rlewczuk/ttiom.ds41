// SPDX-License-Identifier: Apache-2.0

#include "ttiom/chat/output_parser.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "chat/python_json.hpp"
#include "chat/qwen4/format.hpp"
#include "chat/qwen4/schema_type.hpp"

// The parser is a state machine over the flagged-token stream (007-QWEN4-35B/QWEN-CHAT-FORMAT/PARSER spec § Tokens
// and blocks): reasoning until </think>, content until <tool_call>, then the blocks, each matched alone as
// qwen4_detector.py's _CALL_RE and _ARG_RE match it. Every marker of the output is a special token, so content needs
// no hold-back; inside a block the markup (<function=, <parameter=) is plain text, scanned as it arrives.
namespace ttiom::chat::qwen4 {
namespace {

constexpr std::string_view k_think_end = "</think>";
constexpr std::string_view k_open = "<tool_call>";
constexpr std::string_view k_close = "</tool_call>";
constexpr std::string_view k_im_end = "<|im_end|>";
constexpr std::string_view k_endoftext = "<|endoftext|>";

constexpr std::string_view k_head = "\n<function=";
constexpr std::string_view k_head_cr = "\r\n<function=";
constexpr std::string_view k_param = "<parameter=";
constexpr std::string_view k_value_end = "\n</parameter>";
constexpr std::string_view k_value_end_cr = "\r\n</parameter>";
constexpr std::string_view k_body_end = "</function>\n";
constexpr std::size_t k_max_name = 1024;  // a NAME or KEY without its `>\r?\n` within this many bytes is not one

enum class Flag : std::uint8_t { none, think_end, open, close, end, other };
// head: from <tool_call> to `>\r?\n` after NAME; body: between parameters; key: after `<parameter=`; value: after
// `KEY>\n`; skip: the rest of a block found malformed at its head; between: outside a block, after the first.
enum class State : std::uint8_t { reasoning, content, between, head, body, key, value, skip };
enum class Disposition : std::uint8_t { returned, not_allowed, dropped };

bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}
bool is_prefix(std::string_view t, std::string_view p) { return t.size() <= p.size() && starts_with(p, t); }

std::string escape(std::string_view s) {  // the JSON string body, as Python's json.dumps(ensure_ascii=False)
    std::string q = chat::detail::to_json(ordered_json(std::string(s)));
    return q.substr(1, q.size() - 2);
}
std::string quote(std::string_view s) { return chat::detail::to_json(ordered_json(std::string(s))); }

// The code point of the UTF-8 sequence s[i..] of exactly n bytes, or -1 (enough for the spaces below).
long code_point(std::string_view s, std::size_t i, std::size_t n) {
    const auto b = [&](std::size_t k) { return static_cast<unsigned char>(s[i + k]); };
    if (n == 1 && b(0) < 0x80) {
        return b(0);
    }
    if (n == 2 && b(0) >= 0xC2 && b(0) <= 0xDF && (b(1) & 0xC0) == 0x80) {
        return ((b(0) & 0x1FL) << 6) | (b(1) & 0x3F);
    }
    if (n == 3 && (b(0) & 0xF0) == 0xE0 && (b(1) & 0xC0) == 0x80 && (b(2) & 0xC0) == 0x80) {
        return ((b(0) & 0x0FL) << 12) | ((b(1) & 0x3FL) << 6) | (b(2) & 0x3F);
    }
    return -1;
}
std::size_t utf8_len(unsigned char c) { return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; }

// Python's str.isspace.
bool py_space(long c) {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Python's str.strip().
std::string_view py_strip(std::string_view s) {
    while (!s.empty()) {
        const std::size_t n = utf8_len(static_cast<unsigned char>(s.front()));
        if (n > s.size() || !py_space(code_point(s, 0, n))) {
            break;
        }
        s.remove_prefix(n);
    }
    while (!s.empty()) {
        std::size_t j = s.size() - 1;
        while (j > 0 && s.size() - j < 4 && (static_cast<unsigned char>(s[j]) & 0xC0) == 0x80) {
            --j;
        }
        if (!py_space(code_point(s, j, s.size() - j))) {
            break;
        }
        s.remove_suffix(s.size() - j);
    }
    return s;
}

// The machine of one Request.
struct Machine {
    ParserOptions opt;
    ParseSummary sum;
    std::vector<OutputEvent>* out = nullptr;
    std::size_t out_start = 0;  // the first event of the current push or finish (merging stops there)
    State state = State::content;
    bool ended = false;  // an end id came: later tokens are ignored

    // The current block.
    std::string raw;        // as generated, while its call may be refused (tool_not_allowed gives it as content)
    bool keep_raw = false;  //
    std::string head;       // head: its text so far, from after <tool_call>
    bool cr = false;        // a raw `\r` held: the body is read with `\r\n` as `\n`
    std::string tail;       // the last bytes of the (normalised) body, for the `</function>\n` at its end
    bool line_start = true;
    std::string opener;  // body: a prefix of `<parameter=` begun at a line start
    std::string key;     // key: its text so far
    std::string value;   // value: its text not sent yet

    // The current call.
    Disposition disposition = Disposition::returned;
    std::string name;
    const ordered_json* properties = nullptr;  // its tool's parameters.properties, when an object
    int index = -1;
    std::string args;
    bool any_param = false;  // "{" or ", " before the next parameter, "}" or "{}" at the close
    bool call_open = false;  // CallStart sent, CallDone not yet
    bool forced_start = false;

    // The current parameter.
    std::optional<std::string> kind;  // schema_type of its schema
    bool value_string = false;        // kind "string": streamed
    std::string value_prefix;         // `{"k": ` or `, "k": `
    bool value_sent = false;

    explicit Machine(ParserOptions o) : opt(std::move(o)) {
        switch (opt.start.kind) {
            case Start::Kind::reasoning: state = State::reasoning; break;
            case Start::Kind::content: state = State::content; break;
            case Start::Kind::calls:  // the prompt ends with `<tool_call>\n`
                open_block();
                head = "\n";
                raw.clear();
                break;
            case Start::Kind::invoke:  // the prompt ends with `<tool_call>\n<function=NAME>\n`
                open_block();
                state = State::body;
                name = opt.start.tool;
                forced_start = true;
                break;
        }
    }

    // --- output -------------------------------------------------------------------------------------------------

    void emit(OutputEvent e) {
        auto& v = *out;
        if (v.size() > out_start) {
            auto& last = v.back();
            if (auto* a = std::get_if<ContentDelta>(&e); a && std::holds_alternative<ContentDelta>(last)) {
                std::get<ContentDelta>(last).text += a->text;
                return;
            }
            if (auto* a = std::get_if<ReasoningDelta>(&e); a && std::holds_alternative<ReasoningDelta>(last)) {
                std::get<ReasoningDelta>(last).text += a->text;
                return;
            }
            if (auto* a = std::get_if<ArgsDelta>(&e)) {
                if (auto* b = std::get_if<ArgsDelta>(&last); b && b->index == a->index) {
                    b->text += a->text;
                    return;
                }
            }
        }
        v.push_back(std::move(e));
    }
    void content(std::string_view t) {
        if (!t.empty()) {
            emit(ContentDelta{std::string(t)});
        }
    }
    void reasoning(std::string_view t) {
        if (!t.empty()) {
            emit(ReasoningDelta{std::string(t)});
        }
    }
    void warn(std::string code, std::string detail) { emit(Warning{std::move(code), std::move(detail)}); }
    void send_args(std::string_view t) {
        if (t.empty() || disposition != Disposition::returned) {
            return;
        }
        args += t;
        emit(ArgsDelta{index, std::string(t)});
    }

    void begin(std::vector<OutputEvent>& o) {
        out = &o;
        out_start = o.size();
        if (forced_start) {
            forced_start = false;
            start_call(name, /*check=*/false);
        }
    }

    bool in_block() const {
        return state == State::head || state == State::body || state == State::key || state == State::value ||
               state == State::skip;
    }

    // --- token input ----------------------------------------------------------------------------------------------

    void push(const protocol::TokenEvent& tok) {
        if (ended) {
            return;
        }
        const std::string_view t = tok.text;
        Flag flag = Flag::none;
        std::string_view special;
        if (tok.special) {
            flag = Flag::other;
            for (const auto& [s, f] :
                 {std::pair{k_think_end, Flag::think_end},
                  std::pair{k_close, Flag::close},
                  std::pair{k_open, Flag::open},
                  std::pair{k_im_end, Flag::end},
                  std::pair{k_endoftext, Flag::end}}) {
                if (ends_with(t, s)) {
                    flag = f;
                    special = s;
                    break;
                }
            }
        }
        if (state == State::reasoning && flag != Flag::think_end) {
            ++sum.reasoning_tokens;
        }
        if (flag == Flag::none || flag == Flag::other) {  // any other special is text of the current state
            text(t);
            return;
        }
        text(t.substr(0, t.size() - special.size()));
        switch (flag) {
            case Flag::end: ended = true; return;
            case Flag::think_end:
                if (state == State::reasoning) {
                    state = State::content;
                } else {
                    text(special);
                }
                return;
            case Flag::open:
                if (state == State::reasoning) {
                    text(special);
                    return;
                }
                if (in_block() && state != State::skip) {
                    malformed("<tool_call> inside a block");
                }
                open_block();
                return;
            case Flag::close:
                if (in_block()) {
                    close_block();
                } else {
                    text(special);
                }
                return;
            default: return;
        }
    }

    // Text of the current state.
    void text(std::string_view s) {
        if (s.empty()) {
            return;
        }
        switch (state) {
            case State::reasoning: reasoning(s); return;
            case State::content: content(s); return;
            case State::between:
            case State::skip: return;  // dropped
            default: break;
        }
        if (keep_raw) {
            raw += s;
        }
        if (state == State::head) {
            head_text(s);
        } else {
            body_raw(s);
        }
        if (state == State::value && value_string) {
            send_value(value.size() - held(value));
        }
    }

    // --- blocks ---------------------------------------------------------------------------------------------------

    void open_block() {
        state = State::head;
        raw = k_open;
        keep_raw = true;
        head.clear();
        cr = false;
        tail.clear();
        line_start = true;
        opener.clear();
        key.clear();
        value.clear();
        disposition = Disposition::returned;
        properties = nullptr;
    }

    // `\r?\n<function=NAME>\r?\n` (_CALL_RE): NAME runs to the first `>\r?\n`, stripped.
    void head_text(std::string_view s) {
        head += s;
        std::size_t at = 0;
        if (starts_with(head, k_head)) {
            at = k_head.size();
        } else if (starts_with(head, k_head_cr)) {
            at = k_head_cr.size();
        } else {
            if (!is_prefix(head, k_head) && !is_prefix(head, k_head_cr)) {
                bad_head("not <function=NAME>");
            }
            return;
        }
        const std::string_view area = std::string_view(head).substr(at);
        for (std::size_t p = area.find('>'); p != std::string_view::npos; p = area.find('>', p + 1)) {
            const std::size_t n = area.compare(p + 1, 1, "\n") == 0 ? 2 : area.compare(p + 1, 2, "\r\n") == 0 ? 3 : 0;
            if (n == 0) {
                continue;
            }
            if (p > k_max_name) {
                break;
            }
            const std::string found(py_strip(area.substr(0, p)));
            if (found.empty()) {
                bad_head("an empty function name");
                return;
            }
            const std::string rest(area.substr(p + n));
            head.clear();
            state = State::body;
            start_call(found, /*check=*/true);
            body_raw(rest);
            return;
        }
        if (area.size() >= k_max_name + 3) {
            bad_head("a function name without >\\n within 1024 bytes");
        }
    }

    void bad_head(const std::string& reason) {
        malformed(reason);
        state = State::skip;
    }

    // Body text as generated: `\r\n` read as `\n` (_decode_call), a trailing `\r` held until the next byte.
    void body_raw(std::string_view s) {
        for (const char c : s) {
            if (cr) {
                cr = false;
                if (c == '\n') {
                    body_char('\n');
                    continue;
                }
                body_char('\r');
            }
            if (c == '\r') {
                cr = true;
            } else {
                body_char(c);
            }
        }
    }

    void body_char(char c) {
        tail += c;
        if (tail.size() > k_body_end.size()) {
            tail.erase(0, 1);
        }
        scan(c);
    }

    // One body byte through _ARG_RE: `(?:^|\n)<parameter=KEY>\n VALUE \n</parameter>`, other text ignored.
    void scan(char c) {
        switch (state) {
            case State::body:
                if (!opener.empty()) {
                    opener += c;
                    if (opener == k_param) {
                        opener.clear();
                        key.clear();
                        state = State::key;
                    } else if (!is_prefix(opener, k_param)) {
                        opener.clear();
                        line_start = c == '\n';
                    }
                    return;
                }
                if (line_start && c == '<') {
                    opener = "<";
                    line_start = false;
                    return;
                }
                line_start = c == '\n';
                return;
            case State::key: {
                key += c;
                const std::size_t n = ends_with(key, ">\n") ? 2 : ends_with(key, ">\r\n") ? 3 : 0;
                if (n > 0 && key.size() - n <= k_max_name) {
                    key.resize(key.size() - n);
                    start_value();
                } else if (n > 0 || key.size() >= k_max_name + 3) {
                    drop_key();
                }
                return;
            }
            case State::value:
                value += c;
                if (ends_with(value, k_value_end)) {
                    value.resize(value.size() - k_value_end.size());
                    if (!value.empty() && value.back() == '\r') {  // `\r?\n</parameter>`
                        value.pop_back();
                    }
                    end_value();
                }
                return;
            default: return;
        }
    }

    // An opener without its `>\n`: its text after `<parameter=` is ignored body text, scanned again.
    void drop_key() {
        const std::string text = std::exchange(key, {});
        state = State::body;
        line_start = false;
        for (const char c : text) {
            scan(c);
        }
    }

    // `</tool_call>` in a block: the block is complete when BODY ends in `</function>\r?\n` with no value open.
    void close_block() {
        if (keep_raw) {
            raw += k_close;
        }
        if (state == State::head) {
            malformed("not <function=NAME>");
        } else if (state != State::skip) {
            if (cr) {
                cr = false;
                body_char('\r');
            }
            if (state == State::key) {
                drop_key();
            }
            if (state == State::value) {
                malformed("</tool_call> inside a parameter value");
            } else if (!ends_with(tail, k_body_end)) {
                malformed("a body that does not end in </function>");
            } else {
                end_call();
            }
        }
        state = State::between;
        raw.clear();
        keep_raw = false;
    }

    // --- calls ----------------------------------------------------------------------------------------------------

    const ordered_json* find_properties(const std::string& n) const {
        for (const auto& t : opt.tools) {
            if (t.name != n) {
                continue;
            }
            if (!t.parameters.is_object()) {
                return nullptr;
            }
            const auto p = t.parameters.find("properties");
            return p != t.parameters.end() && p->is_object() ? &*p : nullptr;
        }
        return nullptr;
    }

    void start_call(const std::string& n, bool check) {
        name = n;
        any_param = false;
        args.clear();
        properties = find_properties(n);
        if (check && opt.allowed_tools && !opt.allowed_tools->count(n)) {
            disposition = Disposition::not_allowed;
            return;
        }
        keep_raw = false;
        raw.clear();
        if (check && opt.single_call && index >= 0) {  // a call was returned already
            disposition = Disposition::dropped;
            warn("extra_tool_call_dropped", n);
            return;
        }
        disposition = Disposition::returned;
        ++index;
        call_open = true;
        emit(CallStart{index, n, ""});
    }

    void end_call() {
        if (disposition == Disposition::returned) {
            send_args(any_param ? "}" : "{}");
            emit(CallDone{index, args, true});
            call_open = false;
            ++sum.complete_calls;
        } else if (disposition == Disposition::not_allowed) {
            content(raw);
            warn("tool_not_allowed", name);
        }
    }

    void start_value() {
        value_prefix = (any_param ? ", " : "{") + quote(key) + ": ";
        any_param = true;
        kind.reset();
        if (properties) {
            if (const auto s = properties->find(key); s != properties->end()) {
                kind = schema_type(*s);
            }
        }
        value_string = kind == "string";
        value_sent = false;
        value.clear();
        key.clear();
        state = State::value;
    }

    // The length of the value's tail that could begin its `\r?\n</parameter>`.
    static std::size_t held(std::string_view v) {
        for (std::size_t n = std::min(v.size(), k_value_end_cr.size() - 1); n > 0; --n) {
            if (ends_with(v, k_value_end_cr.substr(0, n)) || ends_with(v, k_value_end.substr(0, n))) {
                return n;
            }
        }
        return 0;
    }

    // A string value's first n unsent bytes.
    void send_value(std::size_t n) {
        if (n == 0) {
            return;
        }
        send_args((value_sent ? "" : value_prefix + "\"") + escape(std::string_view(value).substr(0, n)));
        value_sent = true;
        value.erase(0, n);
    }

    void end_value() {
        if (value_string) {
            send_value(value.size());
            send_args(value_sent ? std::string("\"") : value_prefix + "\"\"");
        } else {
            send_args(value_prefix + decode_value(kind, value));
        }
        value.clear();
        state = State::body;
        line_start = false;
    }

    // --- malformed ------------------------------------------------------------------------------------------------

    void malformed(const std::string& reason, bool warning = true) {
        if (call_open) {
            emit(CallDone{index, args, false});
            call_open = false;
        }
        sum.malformed = true;
        if (warning) {
            warn("tool_call_malformed", reason);
        }
    }

    void finish(bool length) {
        if (state == State::value && value_string) {
            if (cr) {
                cr = false;
                value += '\r';
            }
            send_value(value.size());
        }
        if (in_block() && state != State::skip) {
            malformed("the output ended inside a block", !length);
        }
        state = State::between;
    }
};

class Parser final : public OutputParser {
public:
    explicit Parser(ParserOptions o) : m_(std::move(o)) {}

    void push(const protocol::TokenEvent& tok, std::vector<OutputEvent>& out) override {
        m_.begin(out);
        m_.push(tok);
    }
    void finish(bool length, std::vector<OutputEvent>& out) override {
        m_.begin(out);
        m_.finish(length);
    }
    const ParseSummary& summary() const override { return m_.sum; }

private:
    Machine m_;
};

}  // namespace

std::unique_ptr<OutputParser> make_parser(ParserOptions o) { return std::make_unique<Parser>(std::move(o)); }

}  // namespace ttiom::chat::qwen4
