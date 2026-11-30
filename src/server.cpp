#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
using sock_t = SOCKET;
constexpr sock_t kInvalidSock = INVALID_SOCKET;
inline void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
constexpr sock_t kInvalidSock = -1;
inline void close_sock(sock_t s) { close(s); }
#endif

#include "kata/server.h"
#include "kata/model.h"
#include "kata/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace kata {
namespace {

// ---------------------------------------------------------------------------
// Minimal JSON parser & serializer (zero external deps)
// ---------------------------------------------------------------------------
struct Json {
    enum class Type { Null, Bool, Num, Str, Arr, Obj } type = Type::Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<Json> a;
    std::map<std::string, Json> o;

    const Json * get(const std::string & k) const {
        if (type != Type::Obj) return nullptr;
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
    std::string str_or(const std::string & k, const std::string & def = "") const {
        const Json * v = get(k);
        return (v && v->type == Type::Str) ? v->s : def;
    }
    double num_or(const std::string & k, double def) const {
        const Json * v = get(k);
        return (v && v->type == Type::Num) ? v->n : def;
    }
    bool bool_or(const std::string & k, bool def) const {
        const Json * v = get(k);
        return (v && v->type == Type::Bool) ? v->b : def;
    }
};

struct JsonParser {
    const std::string & src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    }

    char peek() { skip_ws(); return pos < src.size() ? src[pos] : '\0'; }

    std::string parse_string() {
        if (src[pos] != '"') throw std::runtime_error("json: expected '\"'");
        ++pos;
        std::string out;
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= src.size()) throw std::runtime_error("json: unterminated escape");
                char e = src[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > src.size()) throw std::runtime_error("json: bad \\u");
                        unsigned int cp = std::strtoul(src.substr(pos, 4).c_str(), nullptr, 16);
                        pos += 4;
                        if (cp <= 0x7F) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp <= 0x7FF) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("json: unterminated string");
    }

    Json parse_value() {
        char c = peek();
        if (c == '"') {
            Json j; j.type = Json::Type::Str; j.s = parse_string(); return j;
        }
        if (c == '{') {
            ++pos;
            Json j; j.type = Json::Type::Obj;
            if (peek() == '}') { ++pos; return j; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                if (peek() != ':') throw std::runtime_error("json: expected ':'");
                ++pos;
                j.o.emplace(std::move(k), parse_value());
                char d = peek();
                if (d == '}') { ++pos; break; }
                if (d != ',') throw std::runtime_error("json: expected ',' or '}'");
                ++pos;
            }
            return j;
        }
        if (c == '[') {
            ++pos;
            Json j; j.type = Json::Type::Arr;
            if (peek() == ']') { ++pos; return j; }
            while (true) {
                j.a.push_back(parse_value());
                char d = peek();
                if (d == ']') { ++pos; break; }
                if (d != ',') throw std::runtime_error("json: expected ',' or ']'");
                ++pos;
            }
            return j;
        }
        if (src.compare(pos, 4, "true") == 0) { pos += 4; Json j; j.type = Json::Type::Bool; j.b = true; return j; }
        if (src.compare(pos, 5, "false") == 0) { pos += 5; Json j; j.type = Json::Type::Bool; j.b = false; return j; }
        if (src.compare(pos, 4, "null") == 0) { pos += 4; return Json{}; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            char * end = nullptr;
            double v = std::strtod(src.c_str() + pos, &end);
            if (end == src.c_str() + pos) throw std::runtime_error("json: bad number");
            pos = static_cast<size_t>(end - src.c_str());
            Json j; j.type = Json::Type::Num; j.n = v; return j;
        }
        throw std::runtime_error("json: unexpected character");
    }
};

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string json_serialize(const Json & j) {
    switch (j.type) {
        case Json::Type::Null: return "null";
        case Json::Type::Bool: return j.b ? "true" : "false";
        case Json::Type::Num: {
            std::ostringstream oss;
            oss << j.n;
            return oss.str();
        }
        case Json::Type::Str: return json_escape(j.s);
        case Json::Type::Arr: {
            std::string out = "[";
            for (size_t i = 0; i < j.a.size(); ++i) {
                if (i) out += ",";
                out += json_serialize(j.a[i]);
            }
            out += "]";
            return out;
        }
        case Json::Type::Obj: {
            std::string out = "{";
            bool first = true;
            for (const auto & [k, v] : j.o) {
                if (!first) out += ",";
                first = false;
                out += json_escape(k) + ":" + json_serialize(v);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

// ---------------------------------------------------------------------------
// Console formatting helpers
// ---------------------------------------------------------------------------
void init_console_vt() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    for (DWORD std_id : {STD_OUTPUT_HANDLE, STD_ERROR_HANDLE}) {
        HANDLE h = GetStdHandle(std_id);
        DWORD mode = 0;
        if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) {
            SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }
#endif
}

std::string make_ctx_bar(size_t used, size_t max_ctx, size_t width = 18) {
    const double frac = max_ctx ? std::min(1.0, static_cast<double>(used) / max_ctx) : 0.0;
    const size_t fill = static_cast<size_t>(frac * width + 0.5);
    std::string bar = "[";
    for (size_t i = 0; i < width; ++i) bar += (i < fill ? "#" : "-");
    bar += "]";
    return bar;
}

const char * kv_dtype_name(KvDtype d) {
    switch (d) {
        case KvDtype::Fp16: return "fp16";
        case KvDtype::Fp32: return "fp32";
        case KvDtype::Int8: return "int8";
        case KvDtype::Int4: return "int4";
    }
    return "fp16";
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------
bool send_all(sock_t s, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const int n = send(s, data + sent, static_cast<int>(len - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(sock_t s, const std::string & str) {
    return send_all(s, str.data(), str.size());
}

void send_http_json(sock_t s, int code, const std::string & status, const std::string & body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(s, oss.str());
}

void send_sse_headers(sock_t s) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n";
    send_str(s, hdr);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(sock_t s, HttpRequest & req) {
    std::string raw;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        const int n = recv(s, buf, sizeof buf, 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs = raw.substr(0, hdr_end);
                std::string lower = hdrs;
                for (char & c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                auto cl_pos = lower.find("content-length:");
                if (cl_pos != std::string::npos) {
                    content_len = std::strtoull(lower.c_str() + cl_pos + 15, nullptr, 10);
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) {
            break;
        }
    }

    const size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::istringstream rl(raw.substr(0, line_end));
    rl >> req.method >> req.path;
    auto q = req.path.find('?');
    if (q != std::string::npos) req.path.resize(q);
    req.body = raw.substr(hdr_end + 4, content_len);
    return true;
}

std::string take_complete_utf8(std::string & pending) {
    if (pending.empty()) return {};
    size_t valid_end = pending.size();
    for (size_t back = 1; back <= std::min<size_t>(3, pending.size()); ++back) {
        const unsigned char c = static_cast<unsigned char>(pending[pending.size() - back]);
        if ((c & 0x80) == 0) break;
        if ((c & 0xC0) == 0xC0) {
            size_t expected = 1;
            if ((c & 0xE0) == 0xC0) expected = 2;
            else if ((c & 0xF0) == 0xE0) expected = 3;
            else if ((c & 0xF8) == 0xF0) expected = 4;
            if (back < expected) valid_end = pending.size() - back;
            break;
        }
    }
    std::string ready = pending.substr(0, valid_end);
    pending.erase(0, valid_end);
    return ready;
}

std::string extract_message_content(const Json & msg) {
    const Json * c = msg.get("content");
    if (!c) return {};
    if (c->type == Json::Type::Str) return c->s;
    if (c->type == Json::Type::Arr) {
        std::string out;
        for (const auto & part : c->a) {
            if (part.type == Json::Type::Obj && part.str_or("type") == "text") {
                out += part.str_or("text");
            } else if (part.type == Json::Type::Str) {
                out += part.s;
            }
        }
        return out;
    }
    return {};
}

// ---------------------------------------------------------------------------
// LFM2 / OpenAI Tool Calling helpers
// ---------------------------------------------------------------------------
struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

std::string format_tools_system_block(const Json * jtools) {
    if (!jtools || jtools->type != Json::Type::Arr || jtools->a.empty()) return {};
    std::ostringstream oss;
    oss << "\n\nList of tools: <|tool_list_start|>[";
    bool first = true;
    for (const auto & t : jtools->a) {
        const Json * fn = t.get("function");
        if (!fn || fn->type != Json::Type::Obj) continue;
        if (!first) oss << ", ";
        first = false;
        std::string tjson = "{\"name\":" + json_escape(fn->str_or("name")) +
                            ",\"description\":" + json_escape(fn->str_or("description"));
        if (const Json * params = fn->get("parameters")) {
            tjson += ",\"parameters\":" + json_serialize(*params);
        }
        tjson += "}";
        oss << tjson;
    }
    oss << "]<|tool_list_end|>\n"
        << "When calling a tool, output ONLY the call in Pythonic bracket syntax, e.g. "
        << "[tool_name(arg1=\"value1\", arg2=123)] or wrapped in <|tool_call_start|>...<|tool_call_end|>.";
    return oss.str();
}

// Parse Pythonic kwargs `k1='v1', k2="v2", k3=123, k4=true` into a JSON object string.
std::string parse_python_kwargs_to_json(const std::string & args_str) {
    std::string out = "{";
    size_t i = 0;
    const size_t n = args_str.size();
    bool first = true;
    auto skip_ws = [&]() {
        while (i < n && (std::isspace(static_cast<unsigned char>(args_str[i])) || args_str[i] == ',')) ++i;
    };

    while (i < n) {
        skip_ws();
        if (i >= n) break;
        size_t kstart = i;
        while (i < n && (std::isalnum(static_cast<unsigned char>(args_str[i])) || args_str[i] == '_')) ++i;
        if (i == kstart) break;
        std::string key = args_str.substr(kstart, i - kstart);
        while (i < n && std::isspace(static_cast<unsigned char>(args_str[i]))) ++i;
        if (i >= n || args_str[i] != '=') break;
        ++i;
        while (i < n && std::isspace(static_cast<unsigned char>(args_str[i]))) ++i;
        if (i >= n) break;

        std::string val_json;
        if (args_str[i] == '\'' || args_str[i] == '"') {
            const char q = args_str[i++];
            std::string sval;
            while (i < n && args_str[i] != q) {
                if (args_str[i] == '\\' && i + 1 < n) {
                    char e = args_str[i + 1];
                    if (e == 'n') sval.push_back('\n');
                    else if (e == 'r') sval.push_back('\r');
                    else if (e == 't') sval.push_back('\t');
                    else sval.push_back(e);
                    i += 2;
                } else {
                    sval.push_back(args_str[i++]);
                }
            }
            if (i < n && args_str[i] == q) ++i;
            val_json = json_escape(sval);
        } else {
            size_t vstart = i;
            int depth = 0;
            while (i < n) {
                char c = args_str[i];
                if (c == '[' || c == '{' || c == '(') ++depth;
                else if (c == ']' || c == '}' || c == ')') --depth;
                else if (c == ',' && depth == 0) break;
                ++i;
            }
            std::string raw = args_str.substr(vstart, i - vstart);
            while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) raw.pop_back();
            if (raw == "True" || raw == "true") val_json = "true";
            else if (raw == "False" || raw == "false") val_json = "false";
            else if (raw == "None" || raw == "null") val_json = "null";
            else if (!raw.empty() && (raw[0] == '{' || raw[0] == '[' || raw[0] == '-' ||
                                      std::isdigit(static_cast<unsigned char>(raw[0])))) {
                val_json = raw;
            } else {
                val_json = json_escape(raw);
            }
        }
        if (!first) out += ",";
        first = false;
        out += json_escape(key) + ":" + val_json;
    }
    out += "}";
    return out;
}

// Extract `[tool_name(...)]` or `<|tool_call_start|>[tool_name(...)]<|tool_call_end|>`
// matching any name in `known_tools`. Returns cleaned text + parsed tool calls.
std::string extract_tool_calls(const std::string & text,
                               const std::unordered_set<std::string> & known_tools,
                               std::vector<ParsedToolCall> & out_calls) {
    if (known_tools.empty()) return text;
    std::string cleaned;
    size_t i = 0;
    const size_t n = text.size();

    while (i < n) {
        if (text.compare(i, 19, "<|tool_call_start|>") == 0) {
            i += 19;
            continue;
        }
        if (text.compare(i, 17, "<|tool_call_end|>") == 0) {
            i += 17;
            continue;
        }
        if (text[i] == '[') {
            // Try `[func_name(...)]`
            size_t j = i + 1;
            while (j < n && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_')) ++j;
            const std::string fname = text.substr(i + 1, j - (i + 1));
            if (!fname.empty() && known_tools.count(fname) && j < n && text[j] == '(') {
                // Find matching `)` respecting quotes
                size_t p = j + 1;
                int paren_depth = 1;
                char in_q = 0;
                while (p < n && paren_depth > 0) {
                    char c = text[p];
                    if (in_q) {
                        if (c == '\\' && p + 1 < n) { p += 2; continue; }
                        if (c == in_q) in_q = 0;
                    } else {
                        if (c == '\'' || c == '"') in_q = c;
                        else if (c == '(') ++paren_depth;
                        else if (c == ')') --paren_depth;
                    }
                    ++p;
                }
                if (paren_depth == 0) {
                    size_t close_br = p;
                    while (close_br < n && std::isspace(static_cast<unsigned char>(text[close_br]))) ++close_br;
                    if (close_br < n && text[close_br] == ']') {
                        const std::string args_raw = text.substr(j + 1, p - 1 - (j + 1));
                        out_calls.push_back({fname, parse_python_kwargs_to_json(args_raw)});
                        i = close_br + 1;
                        continue;
                    }
                }
            }
        }
        cleaned.push_back(text[i++]);
    }
    return cleaned;
}

} // namespace

int run_openai_server(Model & model, const Tokenizer & tok, const ServerConfig & cfg) {
    init_console_vt();

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "server: WSAStartup failed\n");
        return 1;
    }
#endif

    sock_t listen_fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_fd == kInvalidSock) {
        std::fprintf(stderr, "server: socket() failed\n");
        return 1;
    }

    int yes = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&yes), sizeof yes);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    }

    if (bind(listen_fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) {
        std::fprintf(stderr, "server: bind(%s:%u) failed\n", cfg.host.c_str(), cfg.port);
        close_sock(listen_fd);
        return 1;
    }
    if (listen(listen_fd, 16) != 0) {
        std::fprintf(stderr, "server: listen() failed\n");
        close_sock(listen_fd);
        return 1;
    }

    const auto rc = resolve_config(cfg.exec_cfg);
    std::fprintf(stderr, "\n\033[1;36m"
        "====================================================================\n"
        "  kata OpenAI Server\n"
        "====================================================================\033[0m\n");
    std::fprintf(stderr, "  Model     : \033[1m%s\033[0m  (vocab=%zu, layers=%zu, embd=%zu)\n",
                 cfg.model_name.c_str(), model.n_vocab(), model.n_layer(), model.n_embd());
    std::fprintf(stderr, "  Placement : %s\n", model.placement_summary().c_str());
    std::fprintf(stderr, "  Context   : max=%zu  kv=%s  threads=%u  ubatch=%zu\n",
                 cfg.n_ctx, kv_dtype_name(rc.gpu_kv_dtype), rc.threads, rc.ubatch);
    std::fprintf(stderr, "  Sampling  : temp=%.2f  top_k=%d  top_p=%.2f  repeat=%.2f\n",
                 cfg.default_sampling.temp, cfg.default_sampling.top_k,
                 cfg.default_sampling.top_p, cfg.default_sampling.repeat_penalty);
    std::fprintf(stderr, "  Endpoint  : \033[1;32mhttp://%s:%u/v1\033[0m  (Ctrl+C to stop)\n\033[1;36m"
        "====================================================================\033[0m\n\n",
        cfg.host.c_str(), cfg.port);

    // Two-level KV + conv_state prefix cache:
    //   1) `full_tokens` + `full_conv_snap` (state after generation)
    //   2) `prompt_tokens` + `prompt_conv_snap` (state right after prompt prefill)
    ModelState st;
    std::vector<uint32_t> full_tokens, prompt_tokens_cache;
    std::vector<float> full_conv_snap, prompt_conv_snap;
    size_t req_seq = 0;

    while (true) {
        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof cli_addr;
        sock_t cli = accept(listen_fd, reinterpret_cast<sockaddr *>(&cli_addr), &cli_len);
        if (cli == kInvalidSock) continue;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char *>(&yes), sizeof yes);

        HttpRequest req;
        if (!read_http_request(cli, req)) {
            close_sock(cli);
            continue;
        }

        if (req.method == "OPTIONS") {
            send_http_json(cli, 200, "OK", "{}");
            close_sock(cli);
            continue;
        }
        if (req.method == "GET" && req.path == "/health") {
            send_http_json(cli, 200, "OK", "{\"status\":\"ok\"}");
            close_sock(cli);
            continue;
        }
        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":" +
                               json_escape(cfg.model_name) +
                               ",\"object\":\"model\",\"owned_by\":\"kata\"}]}";
            send_http_json(cli, 200, "OK", body);
            close_sock(cli);
            continue;
        }

        const bool is_chat = (req.path == "/v1/chat/completions" || req.path == "/chat/completions");
        const bool is_comp = (req.path == "/v1/completions" || req.path == "/completions");
        if (req.method != "POST" || (!is_chat && !is_comp)) {
            send_http_json(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
            close_sock(cli);
            continue;
        }

        Json jreq;
        try {
            JsonParser parser{req.body};
            jreq = parser.parse_value();
        } catch (const std::exception & e) {
            send_http_json(cli, 400, "Bad Request",
                           std::string("{\"error\":{\"message\":") + json_escape(e.what()) + "}}");
            close_sock(cli);
            continue;
        }

        const bool stream = jreq.bool_or("stream", false);
        SamplerConfig sc = cfg.default_sampling;
        sc.temp = static_cast<float>(jreq.num_or("temperature", sc.temp));
        sc.top_p = static_cast<float>(jreq.num_or("top_p", sc.top_p));
        sc.top_k = static_cast<int>(jreq.num_or("top_k", sc.top_k));
        sc.repeat_penalty = static_cast<float>(jreq.num_or("repeat_penalty", sc.repeat_penalty));
        if (const Json * js = jreq.get("seed"); js && js->type == Json::Type::Num) {
            sc.seed = static_cast<uint64_t>(js->n);
        }
        size_t max_tokens = static_cast<size_t>(
            jreq.num_or("max_tokens", jreq.num_or("max_completion_tokens", 1024)));

        std::vector<std::string> stop_seqs;
        if (const Json * jstop = jreq.get("stop")) {
            if (jstop->type == Json::Type::Str && !jstop->s.empty()) {
                stop_seqs.push_back(jstop->s);
            } else if (jstop->type == Json::Type::Arr) {
                for (const auto & s : jstop->a) {
                    if (s.type == Json::Type::Str && !s.s.empty()) stop_seqs.push_back(s.s);
                }
            }
        }
        size_t max_stop_len = 0;
        for (const auto & s : stop_seqs) max_stop_len = std::max(max_stop_len, s.size());

        std::unordered_set<std::string> known_tools;
        const Json * jtools = jreq.get("tools");
        if (jtools && jtools->type == Json::Type::Arr) {
            for (const auto & t : jtools->a) {
                if (const Json * fn = t.get("function")) {
                    std::string nm = fn->str_or("name");
                    if (!nm.empty()) known_tools.insert(nm);
                }
            }
        }
        const std::string tools_block = format_tools_system_block(jtools);

        std::string prompt_text;
        if (is_chat) {
            std::vector<ChatMessage> msgs;
            bool injected_tools = false;
            if (const Json * jmsgs = jreq.get("messages"); jmsgs && jmsgs->type == Json::Type::Arr) {
                for (const auto & m : jmsgs->a) {
                    std::string role = m.str_or("role", "user");
                    std::string content = extract_message_content(m);
                    if (role == "system" && !tools_block.empty() && !injected_tools) {
                        content += tools_block;
                        injected_tools = true;
                    } else if (role == "assistant") {
                        if (const Json * tc = m.get("tool_calls"); tc && tc->type == Json::Type::Arr && !tc->a.empty()) {
                            for (const auto & call : tc->a) {
                                const Json * fn = call.get("function");
                                if (!fn) continue;
                                content += "[" + fn->str_or("name") + "(" + fn->str_or("arguments") + ")]";
                            }
                        }
                    } else if (role == "tool") {
                        role = "user";
                        content = "<|tool_response_start|>" + content + "<|tool_response_end|>";
                    }
                    msgs.push_back({std::move(role), std::move(content)});
                }
            }
            if (!tools_block.empty() && !injected_tools) {
                msgs.insert(msgs.begin(), {"system", tools_block});
            }
            prompt_text = tok.format_chat(msgs, true);
        } else {
            prompt_text = jreq.str_or("prompt");
        }

        std::vector<uint32_t> prompt_toks = tok.encode(prompt_text, false, true);
        if (prompt_toks.empty()) {
            if (tok.bos_id() < tok.vocab_size()) prompt_toks.push_back(tok.bos_id());
            else prompt_toks.push_back(0);
        }

        if (prompt_toks.size() >= cfg.n_ctx) {
            send_http_json(cli, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Prompt exceeds n_ctx\"}}");
            close_sock(cli);
            continue;
        }
        max_tokens = std::min(max_tokens, cfg.n_ctx - prompt_toks.size());

        ++req_seq;
        size_t prefix_hit = 0;
        if (!full_tokens.empty() && full_tokens.size() < prompt_toks.size() &&
            std::equal(full_tokens.begin(), full_tokens.end(), prompt_toks.begin())) {
            prefix_hit = full_tokens.size();
            model.restore_conv_state(full_conv_snap);
            st.pos = prefix_hit;
        } else if (!prompt_tokens_cache.empty() && prompt_tokens_cache.size() < prompt_toks.size() &&
                   std::equal(prompt_tokens_cache.begin(), prompt_tokens_cache.end(), prompt_toks.begin())) {
            prefix_hit = prompt_tokens_cache.size();
            model.restore_conv_state(prompt_conv_snap);
            st.pos = prefix_hit;
        } else {
            model.reset();
            st = ModelState{};
        }

        const auto p0 = std::chrono::steady_clock::now();
        const size_t to_prefill = prompt_toks.size() - prefix_hit;
        std::fprintf(stderr, "\033[90m[REQ #%zu] prefilling %zu tok (cached=%zu/%zu)...\033[0m\n",
                     req_seq, to_prefill, prefix_hit, prompt_toks.size());
        std::fflush(stderr);
        const float * logits = model.prefill(prompt_toks.data() + prefix_hit, to_prefill, st);
        const double prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - p0).count();

        prompt_tokens_cache = prompt_toks;
        prompt_conv_snap = model.save_conv_state();
        full_tokens = prompt_toks;

        const std::string req_id = "chatcmpl-kata-" + std::to_string(req_seq);
        const long long created_ts = static_cast<long long>(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());

        if (stream) send_sse_headers(cli);

        Sampler smp(sc);
        std::vector<uint32_t> history = prompt_toks;
        std::string full_reasoning;
        std::string full_content;
        std::string pending_utf8;
        std::string pending_text;
        std::string finish_reason = "length";
        size_t n_gen = 0;
        bool client_alive = true;
        bool in_think = false;
        bool saw_first_token = false;

        auto emit_delta = [&](const std::string & content_piece,
                              const std::string & reason_piece,
                              const std::string & tool_calls_json,
                              const char * fin_reason) {
            if (!stream || !client_alive) return;
            std::ostringstream d;
            d << "data: {\"id\":" << json_escape(req_id)
              << ",\"object\":" << json_escape(is_chat ? "chat.completion.chunk" : "text_completion")
              << ",\"created\":" << created_ts
              << ",\"model\":" << json_escape(cfg.model_name)
              << ",\"choices\":[{\"index\":0,";
            if (is_chat) {
                d << "\"delta\":{";
                bool df = true;
                if (!reason_piece.empty()) {
                    d << "\"reasoning_content\":" << json_escape(reason_piece);
                    df = false;
                }
                if (!content_piece.empty()) {
                    if (!df) d << ",";
                    d << "\"content\":" << json_escape(content_piece);
                    df = false;
                }
                if (!tool_calls_json.empty()) {
                    if (!df) d << ",";
                    d << "\"tool_calls\":" << tool_calls_json;
                    df = false;
                }
                d << "}";
            } else {
                d << "\"text\":" << json_escape(content_piece);
            }
            d << ",\"finish_reason\":" << (fin_reason ? json_escape(fin_reason) : "null") << "}]}\n\n";
            if (!send_str(cli, d.str())) client_alive = false;
        };

        bool holding_tool_buf = false;
        std::string tool_stream_buf;
        auto flush_text = [&](std::string text, bool force_flush) {
            if (text.empty()) return;
            if (in_think) {
                full_reasoning += text;
                emit_delta("", text, "", nullptr);
                return;
            }
            full_content += text;
            if (known_tools.empty() || force_flush) {
                if (!tool_stream_buf.empty()) {
                    emit_delta(tool_stream_buf, "", "", nullptr);
                    tool_stream_buf.clear();
                    holding_tool_buf = false;
                }
                emit_delta(text, "", "", nullptr);
                return;
            }
            // Stream normal text immediately; only buffer if `[` or `<|tool_call_start|>` starts.
            if (!holding_tool_buf) {
                auto br = text.find('[');
                auto tc = text.find("<|tool_call_start|>");
                size_t cut = std::min(br, tc);
                if (cut == std::string::npos) {
                    emit_delta(text, "", "", nullptr);
                } else {
                    if (cut > 0) emit_delta(text.substr(0, cut), "", "", nullptr);
                    tool_stream_buf = text.substr(cut);
                    holding_tool_buf = true;
                }
            } else {
                tool_stream_buf += text;
            }
        };

        const size_t hold_tail = std::max<size_t>(max_stop_len, 10);
        const auto g0 = std::chrono::steady_clock::now();
        for (size_t step = 0; step < max_tokens && client_alive; ++step) {
            const uint32_t next_tok = (sc.temp == 0.0f && rc.gpu_argmax)
                ? st.gpu_argmax_token
                : smp.sample(logits, model.n_vocab(), history);

            if (tok.is_eog(next_tok)) {
                finish_reason = "stop";
                break;
            }

            history.push_back(next_tok);
            full_tokens.push_back(next_tok);
            ++n_gen;

            pending_utf8 += tok.decode_token(next_tok, true);
            std::string ready = take_complete_utf8(pending_utf8);
            if (!ready.empty()) {
                pending_text += ready;

                // Handle `<think>` / `</think>` transitions cleanly
                while (true) {
                    if (!saw_first_token && pending_text.size() >= 7 &&
                        pending_text.compare(0, 7, "<think>") == 0) {
                        saw_first_token = true;
                        in_think = true;
                        pending_text.erase(0, 7);
                        if (!pending_text.empty() && pending_text[0] == '\n') pending_text.erase(0, 1);
                        continue;
                    }
                    if (pending_text.size() >= 7) saw_first_token = true;

                    if (in_think) {
                        auto end_pos = pending_text.find("</think>");
                        if (end_pos != std::string::npos) {
                            if (end_pos > 0) flush_text(pending_text.substr(0, end_pos), true);
                            pending_text.erase(0, end_pos + 8);
                            in_think = false;
                            continue;
                        }
                    } else {
                        auto start_pos = pending_text.find("<think>");
                        if (start_pos != std::string::npos) {
                            if (start_pos > 0) flush_text(pending_text.substr(0, start_pos), true);
                            pending_text.erase(0, start_pos + 7);
                            in_think = true;
                            continue;
                        }
                    }
                    break;
                }

                // Check stop sequences
                bool stopped = false;
                for (const auto & sseq : stop_seqs) {
                    auto pos = pending_text.find(sseq);
                    if (pos != std::string::npos) {
                        if (pos > 0) flush_text(pending_text.substr(0, pos), true);
                        pending_text.clear();
                        finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;

                if (pending_text.size() > hold_tail) {
                    size_t flush_n = pending_text.size() - hold_tail;
                    // Never split a multi-byte UTF-8 character across SSE chunks.
                    while (flush_n > 0 &&
                           (static_cast<unsigned char>(pending_text[flush_n]) & 0xC0) == 0x80) {
                        --flush_n;
                    }
                    if (flush_n > 0) {
                        flush_text(pending_text.substr(0, flush_n), false);
                        pending_text.erase(0, flush_n);
                    }
                }
            }

            if (step + 1 < max_tokens && history.size() < cfg.n_ctx) {
                logits = model.forward(next_tok, st);
            }
        }

        if (!pending_text.empty()) {
            flush_text(pending_text, false);
            pending_text.clear();
        }
        full_conv_snap = model.save_conv_state();

        std::vector<ParsedToolCall> tool_calls;
        if (!known_tools.empty() && !full_content.empty()) {
            full_content = extract_tool_calls(full_content, known_tools, tool_calls);
        }

        const double gen_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - g0).count();

        if (!tool_calls.empty()) {
            finish_reason = "tool_calls";
        }

        if (stream) {
            if (client_alive) {
                if (holding_tool_buf && !tool_stream_buf.empty()) {
                    std::vector<ParsedToolCall> tmp_calls;
                    std::string rem = extract_tool_calls(tool_stream_buf, known_tools, tmp_calls);
                    if (!rem.empty()) emit_delta(rem, "", "", nullptr);
                }
                if (!tool_calls.empty()) {
                    std::ostringstream tc;
                    tc << "[";
                    for (size_t i = 0; i < tool_calls.size(); ++i) {
                        if (i) tc << ",";
                        tc << "{\"index\":" << i
                           << ",\"id\":" << json_escape("call_kata_" + std::to_string(req_seq) + "_" + std::to_string(i))
                           << ",\"type\":\"function\",\"function\":{\"name\":"
                           << json_escape(tool_calls[i].name)
                           << ",\"arguments\":" << json_escape(tool_calls[i].arguments_json) << "}}";
                    }
                    tc << "]";
                    emit_delta("", "", tc.str(), nullptr);
                }
                emit_delta("", "", "", finish_reason.c_str());
                send_str(cli, "data: [DONE]\n\n");
            }
        } else {
            std::ostringstream r;
            r << "{\"id\":" << json_escape(req_id)
              << ",\"object\":" << json_escape(is_chat ? "chat.completion" : "text_completion")
              << ",\"created\":" << created_ts
              << ",\"model\":" << json_escape(cfg.model_name)
              << ",\"choices\":[{\"index\":0,";
            if (is_chat) {
                r << "\"message\":{\"role\":\"assistant\",\"content\":" << json_escape(full_content);
                if (!full_reasoning.empty()) {
                    r << ",\"reasoning_content\":" << json_escape(full_reasoning);
                }
                if (!tool_calls.empty()) {
                    r << ",\"tool_calls\":[";
                    for (size_t i = 0; i < tool_calls.size(); ++i) {
                        if (i) r << ",";
                        r << "{\"id\":" << json_escape("call_kata_" + std::to_string(req_seq) + "_" + std::to_string(i))
                          << ",\"type\":\"function\",\"function\":{\"name\":"
                          << json_escape(tool_calls[i].name)
                          << ",\"arguments\":" << json_escape(tool_calls[i].arguments_json) << "}}";
                    }
                    r << "]";
                }
                r << "}";
            } else {
                r << "\"text\":" << json_escape(full_content);
            }
            r << ",\"finish_reason\":" << json_escape(finish_reason) << "}],"
              << "\"usage\":{\"prompt_tokens\":" << prompt_toks.size()
              << ",\"completion_tokens\":" << n_gen
              << ",\"total_tokens\":" << (prompt_toks.size() + n_gen) << "}}";
            send_http_json(cli, 200, "OK", r.str());
        }
        close_sock(cli);

        const size_t cur_ctx = history.size();
        const double ctx_pct = cfg.n_ctx ? 100.0 * cur_ctx / cfg.n_ctx : 0.0;
        const double pp_tps = prefill_ms > 0.0 ? 1000.0 * to_prefill / prefill_ms : 0.0;
        const double tg_tps = (n_gen > 0 && gen_ms > 0.0) ? 1000.0 * n_gen / gen_ms : 0.0;
        const double tg_ms_tok = n_gen > 0 ? gen_ms / n_gen : 0.0;

        std::fprintf(stderr,
            "\033[1;34m[REQ #%zu]\033[0m %s  stream=%s  stop=%s  tools=%zu\n"
            "  ctx    : \033[33m%s\033[0m %zu / %zu (%.1f%%)  prompt=%zu  cached=%zu\n"
            "  speed  : prefill \033[1;32m%.1f tok/s\033[0m (%.1f ms, %zu tok) | "
            "decode \033[1;32m%.2f tok/s\033[0m (%.2f ms/tok, %zu tok)\n"
            "  config : temp=%.2f top_k=%d top_p=%.2f repeat=%.2f kv=%s\n\n",
            req_seq, req.path.c_str(), stream ? "on" : "off", finish_reason.c_str(), tool_calls.size(),
            make_ctx_bar(cur_ctx, cfg.n_ctx).c_str(), cur_ctx, cfg.n_ctx, ctx_pct,
            prompt_toks.size(), prefix_hit,
            pp_tps, prefill_ms, to_prefill,
            tg_tps, tg_ms_tok, n_gen,
            sc.temp, sc.top_k, sc.top_p, sc.repeat_penalty, kv_dtype_name(rc.gpu_kv_dtype));
    }

    close_sock(listen_fd);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace kata
