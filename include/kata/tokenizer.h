#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace kata {

class GgufFile;

struct ChatMessage {
    std::string role;
    std::string content;
};

/// GGUF-backed BPE / SentencePiece tokenizer with special-token matching
/// and automatic ChatML / LFM2 / Llama3 chat template formatting.
class Tokenizer {
public:
    void load(const GgufFile & gguf);

    std::vector<uint32_t> encode(const std::string & text,
                                 bool add_bos = false,
                                 bool parse_special = true) const;

    std::string decode(const std::vector<uint32_t> & tokens,
                       bool skip_special = true) const;
    std::string decode_token(uint32_t token, bool skip_special = true) const;

    std::string format_chat(const std::vector<ChatMessage> & messages,
                            bool add_generation_prompt = true) const;

    bool is_eog(uint32_t token) const;
    uint32_t bos_id() const { return bos_id_; }
    uint32_t eos_id() const { return eos_id_; }
    size_t vocab_size() const { return vocab_.size(); }
    const std::string & model_type() const { return model_type_; }

private:
    enum class Style { Gpt2Bpe, SentencePiece };
    Style style_ = Style::Gpt2Bpe;
    std::string model_type_;
    std::string chat_template_;

    std::vector<std::string> vocab_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, uint32_t> piece_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;

    uint32_t bos_id_ = UINT32_MAX;
    uint32_t eos_id_ = UINT32_MAX;
    std::vector<uint32_t> eog_ids_;

    std::vector<std::string> byte_to_gpt2_;
    std::unordered_map<std::string, uint8_t> gpt2_to_byte_;

    void init_gpt2_tables();
    void encode_segment(const std::string & seg, std::vector<uint32_t> & out) const;
    void bpe_word(const std::string & word_utf8, std::vector<uint32_t> & out) const;
};

} // namespace kata
