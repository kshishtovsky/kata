#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kata {

// Minimal GGUF v3 reader: header, metadata, tensor table and the data section
// (memory mapped, never copied). Unknown metadata is skipped, not rejected.
// Multi-shard files (llama.cpp/HF `*-00001-of-NNNNN.gguf`) are opened as one
// logical file: every shard is mapped, metadata comes from shard 1 (plus any
// keys unique to later shards), tensors come from all shards.
struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims;   // ggml order: dims[0] varies fastest
    uint32_t type = 0;
    uint64_t offset = 0;          // bytes from the start of the data section
    size_t n_elements = 0;
    size_t n_bytes = 0;
    uint32_t shard_idx = 0;       // index into GgufFile::shards_
};

struct ShardMap {
    void * map = nullptr;
    size_t size = 0;
    size_t data_offset = 0;       // start of the data section in this shard
    std::string path;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    // Throws std::runtime_error on a malformed or unsupported file.
    void open(const std::string & path);

    const std::vector<GgufTensor> & tensors() const { return tensors_; }
    const GgufTensor * find(const std::string & name) const;
    uint32_t alignment() const { return alignment_; }
    const std::string & architecture() const { return architecture_; }

    size_t shard_count() const { return shards_.size(); }
    const std::string & shard_path(size_t idx) const { return shards_.at(idx).path; }

    // Absolute byte offset of the tensor inside its shard file (for direct
    // pread of cold regions without faulting mmap pages).
    uint64_t tensor_file_offset(const GgufTensor & t) const;

    // Pointer into the mapping for a tensor's first byte.
    const void * data(const GgufTensor & t) const;

    // Zero-copy view of rows [row_begin, row_begin + n_rows) of a 2D tensor
    // [cols, total_rows] (GGUF dims[0]=cols, dims[1]=rows). Validates bounds
    // and that cols is a multiple of the type's block size.
    GgufTensor slice_rows(const GgufTensor & t, uint64_t row_begin, uint64_t n_rows) const;

    uint32_t u32(const std::string & key) const;
    float f32(const std::string & key) const;
    const std::string & str(const std::string & key) const;
    const std::vector<std::string> & str_array(const std::string & key) const;
    const std::vector<int32_t> & i32_array(const std::string & key) const;
    // Integer arrays of any width, widened to int64 (per-layer config arrays
    // such as *.feed_forward_length, *.full_attention_layers, ...).
    const std::vector<int64_t> & get_i64_array(const std::string & key) const;
    bool has_key(const std::string & key) const;

private:
    uint32_t alignment_ = 32;
    std::string architecture_;
    std::vector<ShardMap> shards_;
    std::vector<GgufTensor> tensors_;
    std::vector<std::pair<std::string, uint32_t>> int_meta_;
    std::vector<std::pair<std::string, float>> float_meta_;
    std::vector<std::pair<std::string, std::string>> str_meta_;
    std::vector<std::pair<std::string, std::vector<std::string>>> str_array_meta_;
    std::vector<std::pair<std::string, std::vector<int32_t>>> i32_array_meta_;
    std::vector<std::pair<std::string, std::vector<int64_t>>> i64_array_meta_;
};

// ggml type table, limited to the types kata can reason about.
size_t ggml_type_block_size(uint32_t type);
size_t ggml_type_size(uint32_t type);
const char * ggml_type_name(uint32_t type);

} // namespace kata
