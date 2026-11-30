#include "kata/tokenizer.h"
#include "kata/gguf.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace kata {
namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

bool is_word_byte(unsigned char c) {
    return is_ascii_letter(c) || (c >= 0x80);
}

// Split plain text into GPT-2 / Llama-style pre-tokens so BPE never merges across
// word/number/newline boundaries.
std::vector<std::string> pretokenize_gpt2(const std::string & s) {
    std::vector<std::string> chunks;
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '\r' || c == '\n') {
            size_t j = i;
            while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        // Optional single leading space before word/digit/punct
        if (c == ' ' && i + 1 < n && s[i + 1] != ' ' && s[i + 1] != '\r' && s[i + 1] != '\n') {
            const unsigned char next = static_cast<unsigned char>(s[i + 1]);
            size_t j = i + 1;
            if (is_word_byte(next)) {
                while (j < n && is_word_byte(static_cast<unsigned char>(s[j]))) ++j;
            } else if (is_ascii_digit(next)) {
                size_t cnt = 0;
                while (j < n && is_ascii_digit(static_cast<unsigned char>(s[j])) && cnt < 3) { ++j; ++cnt; }
            } else {
                while (j < n) {
                    const unsigned char u = static_cast<unsigned char>(s[j]);
                    if (u == ' ' || u == '\r' || u == '\n' || is_word_byte(u) || is_ascii_digit(u)) break;
                    ++j;
                }
            }
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (c == ' ' || c == '\t') {
            size_t j = i;
            while (j < n && (s[j] == ' ' || s[j] == '\t')) ++j;
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (is_word_byte(c)) {
            size_t j = i;
            while (j < n && is_word_byte(static_cast<unsigned char>(s[j]))) ++j;
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (is_ascii_digit(c)) {
            size_t j = i;
            size_t cnt = 0;
            while (j < n && is_ascii_digit(static_cast<unsigned char>(s[j])) && cnt < 3) { ++j; ++cnt; }
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        // Punctuation run
        size_t j = i + 1;
        while (j < n) {
            const unsigned char u = static_cast<unsigned char>(s[j]);
            if (u == ' ' || u == '\t' || u == '\r' || u == '\n' || is_word_byte(u) || is_ascii_digit(u)) break;
            ++j;
        }
        chunks.push_back(s.substr(i, j - i));
        i = j;
    }
    return chunks;
}

} // namespace

void Tokenizer::init_gpt2_tables() {
    byte_to_gpt2_.resize(256);
    gpt2_to_byte_.clear();
    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
        const std::string u = codepoint_to_utf8(cp);
        byte_to_gpt2_[b] = u;
        gpt2_to_byte_[u] = static_cast<uint8_t>(b);
    }
}

void Tokenizer::load(const GgufFile & gguf) {
    init_gpt2_tables();
    vocab_ = gguf.str_array("tokenizer.ggml.tokens");
    if (vocab_.empty()) throw std::runtime_error("tokenizer: empty vocab in GGUF");

    if (gguf.has_key("tokenizer.ggml.model")) model_type_ = gguf.str("tokenizer.ggml.model");
    if (gguf.has_key("tokenizer.chat_template")) chat_template_ = gguf.str("tokenizer.chat_template");
    if (gguf.has_key("tokenizer.ggml.bos_token_id")) bos_id_ = gguf.u32("tokenizer.ggml.bos_token_id");
    if (gguf.has_key("tokenizer.ggml.eos_token_id")) eos_id_ = gguf.u32("tokenizer.ggml.eos_token_id");
    if (gguf.has_key("tokenizer.ggml.token_type")) token_types_ = gguf.i32_array("tokenizer.ggml.token_type");

    style_ = (model_type_ == "llama") ? Style::SentencePiece : Style::Gpt2Bpe;

    piece_to_id_.clear();
    piece_to_id_.reserve(vocab_.size() * 2);
    special_tokens_.clear();
    eog_ids_.clear();

    for (uint32_t id = 0; id < vocab_.size(); ++id) {
        const std::string & tok = vocab_[id];
        piece_to_id_.emplace(tok, id);

        const int32_t ttype = (id < token_types_.size()) ? token_types_[id] : 1;
        const bool is_special_type = (ttype == 3 || ttype == 4);
        const bool looks_special = (tok.size() >= 5 && tok.front() == '<' && tok.back() == '>' &&
                                    (tok[1] == '|' || tok == "<s>" || tok == "</s>" || tok == "<unk>"));
        if (is_special_type || looks_special) {
            special_tokens_.emplace_back(tok, id);
        }
        if (id == eos_id_ || tok == "<|im_end|>" || tok == "<|endoftext|>" ||
            tok == "<|eot_id|>" || tok == "</s>") {
            eog_ids_.push_back(id);
        }
    }
    // Sort special tokens longest-first for greedy matching.
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    if (gguf.has_key("tokenizer.ggml.merges")) {
        const auto & merges = gguf.str_array("tokenizer.ggml.merges");
        merge_ranks_.reserve(merges.size() * 2);
        for (uint32_t rank = 0; rank < merges.size(); ++rank) {
            merge_ranks_.emplace(merges[rank], rank);
        }
        if (!merges.empty() && model_type_.empty()) style_ = Style::Gpt2Bpe;
    }
}

void Tokenizer::bpe_word(const std::string & word_utf8, std::vector<uint32_t> & out) const {
    if (word_utf8.empty()) return;
    if (auto it = piece_to_id_.find(word_utf8); it != piece_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    std::vector<std::string> syms;
    for (size_t i = 0; i < word_utf8.size();) {
        const size_t clen = std::min(utf8_char_len(static_cast<unsigned char>(word_utf8[i])),
                                     word_utf8.size() - i);
        syms.push_back(word_utf8.substr(i, clen));
        i += clen;
    }

    while (syms.size() > 1) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            const std::string key = syms[i] + " " + syms[i + 1];
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::numeric_limits<size_t>::max()) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (const auto & s : syms) {
        if (auto it = piece_to_id_.find(s); it != piece_to_id_.end()) {
            out.push_back(it->second);
        } else {
            for (unsigned char b : s) {
                if (style_ == Style::Gpt2Bpe) {
                    auto bit = piece_to_id_.find(byte_to_gpt2_[b]);
                    if (bit != piece_to_id_.end()) out.push_back(bit->second);
                } else {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "<0x%02X>", b);
                    auto bit = piece_to_id_.find(buf);
                    if (bit != piece_to_id_.end()) out.push_back(bit->second);
                }
            }
        }
    }
}

void Tokenizer::encode_segment(const std::string & seg, std::vector<uint32_t> & out) const {
    if (seg.empty()) return;
    if (style_ == Style::Gpt2Bpe) {
        for (const auto & chunk : pretokenize_gpt2(seg)) {
            std::string mapped;
            mapped.reserve(chunk.size() * 2);
            for (unsigned char b : chunk) mapped += byte_to_gpt2_[b];
            bpe_word(mapped, out);
        }
    } else {
        std::string sp;
        sp.reserve(seg.size() + 8);
        for (size_t i = 0; i < seg.size(); ++i) {
            if (seg[i] == ' ') sp += "\xE2\x96\x81";
            else sp.push_back(seg[i]);
        }
        bpe_word(sp, out);
    }
}

std::vector<uint32_t> Tokenizer::encode(const std::string & text,
                                        bool add_bos,
                                        bool parse_special) const {
    std::vector<uint32_t> out;
    if (add_bos && bos_id_ < vocab_.size()) {
        out.push_back(bos_id_);
    }
    if (!parse_special || special_tokens_.empty()) {
        encode_segment(text, out);
        return out;
    }

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        if (text[pos] == '<') {
            for (const auto & [tok, id] : special_tokens_) {
                if (pos + tok.size() <= text.size() &&
                    text.compare(pos, tok.size(), tok) == 0) {
                    if (pos > seg_start) encode_segment(text.substr(seg_start, pos - seg_start), out);
                    out.push_back(id);
                    pos += tok.size();
                    seg_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++pos;
    }
    if (seg_start < text.size()) {
        encode_segment(text.substr(seg_start), out);
    }
    return out;
}

bool Tokenizer::is_eog(uint32_t token) const {
    for (uint32_t id : eog_ids_) if (id == token) return true;
    return false;
}

std::string Tokenizer::decode_token(uint32_t token, bool skip_special) const {
    if (token >= vocab_.size()) return {};
    if (skip_special) {
        if (token < token_types_.size() && token_types_[token] == 3) return {};
        if (is_eog(token) || token == bos_id_) return {};
    }
    const std::string & piece = vocab_[token];
    if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
        unsigned int val = 0;
        if (std::sscanf(piece.c_str(), "<0x%02X>", &val) == 1) {
            return std::string(1, static_cast<char>(val));
        }
    }
    if (style_ == Style::SentencePiece) {
        std::string out;
        for (size_t i = 0; i < piece.size();) {
            if (i + 3 <= piece.size() &&
                static_cast<unsigned char>(piece[i]) == 0xE2 &&
                static_cast<unsigned char>(piece[i + 1]) == 0x96 &&
                static_cast<unsigned char>(piece[i + 2]) == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(piece[i++]);
            }
        }
        return out;
    }
    // GPT-2 byte-level decode
    std::string out;
    out.reserve(piece.size());
    for (size_t i = 0; i < piece.size();) {
        const size_t clen = std::min(utf8_char_len(static_cast<unsigned char>(piece[i])),
                                     piece.size() - i);
        const std::string u = piece.substr(i, clen);
        auto it = gpt2_to_byte_.find(u);
        if (it != gpt2_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += u;
        }
        i += clen;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t> & tokens, bool skip_special) const {
    std::string out;
    for (uint32_t t : tokens) out += decode_token(t, skip_special);
    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage> & messages,
                                   bool add_generation_prompt) const {
    std::string out;
    const bool use_llama3 = (chat_template_.find("<|start_header_id|>") != std::string::npos);
    if (use_llama3) {
        if (bos_id_ < vocab_.size()) out += vocab_[bos_id_];
        for (const auto & m : messages) {
            out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
        }
        if (add_generation_prompt) {
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
        return out;
    }

    // ChatML / LFM2 format
    if (chat_template_.find("<|startoftext|>") != std::string::npos ||
        (bos_id_ < vocab_.size() && vocab_[bos_id_] == "<|startoftext|>")) {
        out += "<|startoftext|>";
    } else if (bos_id_ < vocab_.size() && chat_template_.find("bos_token") != std::string::npos) {
        out += vocab_[bos_id_];
    }
    for (const auto & m : messages) {
        out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

} // namespace kata
