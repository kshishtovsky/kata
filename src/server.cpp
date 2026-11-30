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

// Split off complete valid UTF-8 prefix; keep trailing partial bytes in `pending`.
std::string take_complete_utf8(std::string & pending) {
    if (pending.empty()) return {};
    size_t valid_end = pending.size();
    // Walk back up to 3 bytes to check for an incomplete multi-byte sequence at the tail.
    for (size_t back = 1; back <= std::min<size_t>(3, pending.size()); ++back) {
        const unsigned char c = static_cast<unsigned char>(pending[pending.size() - back]);
        if ((c & 0x80) == 0) break; // ASCII ends cleanly
        if ((c & 0xC0) == 0xC0) {
            size_t expected = 1;
            if ((c & 0xE0) == 0xC0) expected = 2;
            else if ((c & 0xF0) == 0xE0) expected = 3;
            else if ((c & 0xF8) == 0xF0) expected = 4;
            if (back < expected) {
                valid_end = pending.size() - back;
            }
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

    // Single active conversation KV/conv state for prefix-append caching.
    ModelState st;
    std::vector<uint32_t> cached_tokens;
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

        std::string prompt_text;
        if (is_chat) {
            std::vector<ChatMessage> msgs;
            if (const Json * jmsgs = jreq.get("messages"); jmsgs && jmsgs->type == Json::Type::Arr) {
                for (const auto & m : jmsgs->a) {
                    msgs.push_back({m.str_or("role", "user"), extract_message_content(m)});
                }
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
        // Prefix-append KV reuse: exact if cached_tokens is a strict prefix of prompt_toks.
        size_t prefix_hit = 0;
        if (!cached_tokens.empty() && cached_tokens.size() < prompt_toks.size() &&
            std::equal(cached_tokens.begin(), cached_tokens.end(), prompt_toks.begin())) {
            prefix_hit = cached_tokens.size();
        } else {
            st = ModelState{};
            cached_tokens.clear();
        }

        const auto p0 = std::chrono::steady_clock::now();
        const size_t to_prefill = prompt_toks.size() - prefix_hit;
        const float * logits = model.prefill(prompt_toks.data() + prefix_hit, to_prefill, st);
        const double prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - p0).count();
        cached_tokens = prompt_toks;

        const std::string req_id = "chatcmpl-kata-" + std::to_string(req_seq);
        const long long created_ts = static_cast<long long>(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());

        if (stream) send_sse_headers(cli);

        Sampler smp(sc);
        std::vector<uint32_t> history = prompt_toks;
        std::string full_text;
        std::string pending_utf8;
        std::string pending_stop;
        std::string finish_reason = "length";
        size_t n_gen = 0;
        bool client_alive = true;

        auto emit_chunk = [&](const std::string & piece, const char * fin_reason) {
            if (!stream || !client_alive) return;
            std::ostringstream d;
            d << "data: {\"id\":" << json_escape(req_id)
              << ",\"object\":" << json_escape(is_chat ? "chat.completion.chunk" : "text_completion")
              << ",\"created\":" << created_ts
              << ",\"model\":" << json_escape(cfg.model_name)
              << ",\"choices\":[{\"index\":0,";
            if (is_chat) {
                d << "\"delta\":" << (piece.empty() ? "{}" : ("{\"content\":" + json_escape(piece) + "}"));
            } else {
                d << "\"text\":" << json_escape(piece);
            }
            d << ",\"finish_reason\":" << (fin_reason ? json_escape(fin_reason) : "null") << "}]}\n\n";
            if (!send_str(cli, d.str())) client_alive = false;
        };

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
            cached_tokens.push_back(next_tok);
            ++n_gen;

            pending_utf8 += tok.decode_token(next_tok, true);
            std::string ready = take_complete_utf8(pending_utf8);
            if (!ready.empty()) {
                pending_stop += ready;
                bool stopped = false;
                for (const auto & sseq : stop_seqs) {
                    auto pos = pending_stop.find(sseq);
                    if (pos != std::string::npos) {
                        std::string head = pending_stop.substr(0, pos);
                        if (!head.empty()) {
                            full_text += head;
                            emit_chunk(head, nullptr);
                        }
                        pending_stop.clear();
                        finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;

                if (pending_stop.size() > max_stop_len) {
                    const size_t flush_n = pending_stop.size() - max_stop_len;
                    std::string out = pending_stop.substr(0, flush_n);
                    pending_stop.erase(0, flush_n);
                    full_text += out;
                    emit_chunk(out, nullptr);
                }
            }

            if (step + 1 < max_tokens && history.size() < cfg.n_ctx) {
                logits = model.forward(next_tok, st);
            }
        }

        if (!pending_stop.empty() && finish_reason != "stop") {
            full_text += pending_stop;
            emit_chunk(pending_stop, nullptr);
        }
        const double gen_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - g0).count();

        if (stream) {
            if (client_alive) {
                emit_chunk("", finish_reason.c_str());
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
                r << "\"message\":{\"role\":\"assistant\",\"content\":" << json_escape(full_text) << "}";
            } else {
                r << "\"text\":" << json_escape(full_text);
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
            "\033[1;34m[REQ #%zu]\033[0m %s  stream=%s  stop=%s\n"
            "  ctx    : \033[33m%s\033[0m %zu / %zu (%.1f%%)  prompt=%zu  cached=%zu\n"
            "  speed  : prefill \033[1;32m%.1f tok/s\033[0m (%.1f ms, %zu tok) | "
            "decode \033[1;32m%.2f tok/s\033[0m (%.2f ms/tok, %zu tok)\n"
            "  config : temp=%.2f top_k=%d top_p=%.2f repeat=%.2f kv=%s\n\n",
            req_seq, req.path.c_str(), stream ? "on" : "off", finish_reason.c_str(),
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
