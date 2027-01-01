#include "kata/gguf.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cctype>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace kata {

namespace {

constexpr uint32_t GGUF_MAGIC = 0x46554747;   // "GGUF" little endian

struct Mapping {
    void * map = nullptr;
    size_t size = 0;
};

Mapping map_file(const std::string & path) {
    Mapping m;
#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) throw std::runtime_error("gguf: cannot open " + path);

    LARGE_INTEGER fsize {};
    if (!GetFileSizeEx(fh, &fsize)) {
        CloseHandle(fh);
        throw std::runtime_error("gguf: GetFileSizeEx failed");
    }
    m.size = static_cast<size_t>(fsize.QuadPart);
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(fh);
    if (!mh) throw std::runtime_error("gguf: CreateFileMappingA failed");
    m.map = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mh);
    if (!m.map) throw std::runtime_error("gguf: MapViewOfFile failed");
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);

    struct stat st {};
    if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("gguf: fstat failed"); }
    m.size = (size_t)st.st_size;
    m.map = mmap(nullptr, m.size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (m.map == MAP_FAILED) { m.map = nullptr; throw std::runtime_error("gguf: mmap failed"); }
#endif
    return m;
}

void unmap_file(void * map, size_t size) {
#ifdef _WIN32
    if (map) UnmapViewOfFile(map);
#else
    if (map) munmap(map, size);
#endif
}

struct Reader {
    const uint8_t * p;
    const uint8_t * end;

    void need(size_t n) const {
        if ((size_t)(end - p) < n) throw std::runtime_error("gguf: truncated file");
    }
    template <class T> T le() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;   // x86/arm are little endian; a big-endian port needs a swap here
    }
    std::string str() {
        const uint64_t n = le<uint64_t>();
        need(n);
        std::string s((const char *)p, n);
        p += n;
        return s;
    }
    void skip(size_t n) {
        need(n);
        p += n;
    }
};

enum class MetaType : uint32_t {
    UINT8 = 0, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL,
    STRING, ARRAY, UINT64, INT64, FLOAT64,
};

size_t meta_scalar_size(MetaType t) {
    switch (t) {
        case MetaType::UINT8:
        case MetaType::INT8:
        case MetaType::BOOL:    return 1;
        case MetaType::UINT16:
        case MetaType::INT16:   return 2;
        case MetaType::UINT32:
        case MetaType::INT32:
        case MetaType::FLOAT32: return 4;
        case MetaType::UINT64:
        case MetaType::INT64:
        case MetaType::FLOAT64: return 8;
        default:                return 0;
    }
}

bool meta_is_int(MetaType t) {
    switch (t) {
        case MetaType::UINT8: case MetaType::INT8:
        case MetaType::UINT16: case MetaType::INT16:
        case MetaType::UINT32: case MetaType::INT32:
        case MetaType::UINT64: case MetaType::INT64: return true;
        default: return false;
    }
}

struct MetaValue {
    enum class Kind { None, Str, UInt, Int, Float, Bool, Array } kind = Kind::None;
    std::string s;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::vector<std::string> sa;
    std::vector<int64_t> ia;
};

MetaValue read_meta(Reader & r, MetaType t, bool capture_array = false) {
    MetaValue v;
    switch (t) {
        case MetaType::STRING: v.kind = MetaValue::Kind::Str; v.s = r.str(); break;
        case MetaType::BOOL:   v.kind = MetaValue::Kind::Bool; v.b = r.le<uint8_t>() != 0; break;
        case MetaType::UINT8:  v.kind = MetaValue::Kind::UInt; v.u = r.le<uint8_t>(); break;
        case MetaType::UINT16: v.kind = MetaValue::Kind::UInt; v.u = r.le<uint16_t>(); break;
        case MetaType::UINT32: v.kind = MetaValue::Kind::UInt; v.u = r.le<uint32_t>(); break;
        case MetaType::UINT64: v.kind = MetaValue::Kind::UInt; v.u = r.le<uint64_t>(); break;
        case MetaType::INT8:   v.kind = MetaValue::Kind::Int; v.i = r.le<int8_t>(); break;
        case MetaType::INT16:  v.kind = MetaValue::Kind::Int; v.i = r.le<int16_t>(); break;
        case MetaType::INT32:  v.kind = MetaValue::Kind::Int; v.i = r.le<int32_t>(); break;
        case MetaType::INT64:  v.kind = MetaValue::Kind::Int; v.i = r.le<int64_t>(); break;
        case MetaType::FLOAT32: { v.kind = MetaValue::Kind::Float;
                                  const uint32_t bits = r.le<uint32_t>();
                                  float f; std::memcpy(&f, &bits, 4); v.f = f; break; }
        case MetaType::FLOAT64: { const uint64_t bits = r.le<uint64_t>();
                                  double d; std::memcpy(&d, &bits, 8); v.f = d; break; }
        case MetaType::ARRAY: {
            v.kind = MetaValue::Kind::Array;
            const MetaType et = (MetaType)r.le<uint32_t>();
            const uint64_t n = r.le<uint64_t>();
            if (capture_array && et == MetaType::STRING) {
                v.sa.reserve((size_t)n);
                for (uint64_t k = 0; k < n; ++k) v.sa.push_back(r.str());
            } else if (meta_is_int(et)) {
                // Integer arrays are always captured and widened: per-layer
                // config arrays are small and generic access beats bespoke
                // parsers per architecture key.
                v.ia.reserve((size_t)n);
                for (uint64_t k = 0; k < n; ++k) {
                    int64_t x = 0;
                    switch (et) {
                        case MetaType::INT8:   x = r.le<int8_t>(); break;
                        case MetaType::INT16:  x = r.le<int16_t>(); break;
                        case MetaType::INT32:  x = r.le<int32_t>(); break;
                        case MetaType::INT64:  x = r.le<int64_t>(); break;
                        case MetaType::UINT8:  x = r.le<uint8_t>(); break;
                        case MetaType::UINT16: x = r.le<uint16_t>(); break;
                        case MetaType::UINT32: x = r.le<uint32_t>(); break;
                        case MetaType::UINT64: x = (int64_t)r.le<uint64_t>(); break;
                        default: break;
                    }
                    v.ia.push_back(x);
                }
            } else if (const size_t ss = meta_scalar_size(et)) {
                r.skip((size_t)n * ss);       // skip the payload, we do not need it
            } else if (et == MetaType::STRING) {
                for (uint64_t k = 0; k < n; ++k) (void)r.str();
            } else {
                for (uint64_t k = 0; k < n; ++k) (void)read_meta(r, et, false);
            }
            break;
        }
        default: throw std::runtime_error("gguf: bad metadata type");
    }
    return v;
}

// One shard fully parsed: metadata + tensor table + data section position.
struct Parsed {
    uint32_t alignment = 32;
    size_t data_offset = 0;
    std::string architecture;
    std::vector<std::pair<std::string, uint32_t>> int_meta;
    std::vector<std::pair<std::string, float>> float_meta;
    std::vector<std::pair<std::string, std::string>> str_meta;
    std::vector<std::pair<std::string, std::vector<std::string>>> str_array_meta;
    std::vector<std::pair<std::string, std::vector<int32_t>>> i32_array_meta;
    std::vector<std::pair<std::string, std::vector<int64_t>>> i64_array_meta;
    std::vector<GgufTensor> tensors;
};

Parsed parse_gguf(Reader & r, const uint8_t * base) {
    Parsed p;
    if (r.le<uint32_t>() != GGUF_MAGIC) throw std::runtime_error("gguf: bad magic");
    const uint32_t version = r.le<uint32_t>();
    if (version != 2 && version != 3) throw std::runtime_error("gguf: unsupported version " + std::to_string(version));

    const uint64_t n_tensors = r.le<uint64_t>();
    const uint64_t n_kv = r.le<uint64_t>();

    for (uint64_t k = 0; k < n_kv; ++k) {
        const std::string key = r.str();
        const MetaType type = (MetaType)r.le<uint32_t>();
        const bool want_arr = (key == "tokenizer.ggml.tokens" ||
                               key == "tokenizer.ggml.merges" ||
                               key == "tokenizer.ggml.token_type");
        MetaValue v = read_meta(r, type, want_arr);

        if (key == "general.architecture" && v.kind == MetaValue::Kind::Str) { p.architecture = v.s; p.str_meta.emplace_back(key, v.s); }
        else if (key == "general.alignment" && v.kind == MetaValue::Kind::UInt) p.alignment = (uint32_t)v.u;
        else if (v.kind == MetaValue::Kind::UInt) p.int_meta.emplace_back(key, (uint32_t)v.u);
        else if (v.kind == MetaValue::Kind::Int) p.int_meta.emplace_back(key, v.i < 0 ? 0u : (uint32_t)v.i);
        else if (v.kind == MetaValue::Kind::Float) p.float_meta.emplace_back(key, v.f);
        else if (v.kind == MetaValue::Kind::Str) p.str_meta.emplace_back(key, std::move(v.s));
        else if (v.kind == MetaValue::Kind::Array) {
            if (!v.sa.empty()) p.str_array_meta.emplace_back(key, std::move(v.sa));
            if (!v.ia.empty()) {
                p.i64_array_meta.emplace_back(key, v.ia);
                if (want_arr) {
                    std::vector<int32_t> narrow(v.ia.begin(), v.ia.end());
                    p.i32_array_meta.emplace_back(key, std::move(narrow));
                }
            }
        }
    }

    p.tensors.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        t.name = r.str();
        const uint32_t n_dims = r.le<uint32_t>();
        if (n_dims == 0 || n_dims > 8) throw std::runtime_error("gguf: bad tensor rank");
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) t.dims[d] = r.le<uint64_t>();
        t.type = r.le<uint32_t>();
        t.offset = r.le<uint64_t>();

        size_t n = 1;
        for (auto d : t.dims) n *= (size_t)d;
        t.n_elements = n;
        const size_t bs = ggml_type_block_size(t.type);
        const size_t ts = ggml_type_size(t.type);
        if (bs == 0 || ts == 0) {
            throw std::runtime_error("gguf: unsupported tensor type " + std::to_string(t.type));
        }
        if (n % bs) throw std::runtime_error("gguf: tensor " + t.name + " size not a multiple of block size");
        t.n_bytes = n / bs * ts;
        p.tensors.push_back(std::move(t));
    }

    // Data section starts after the tensor table, aligned up.
    const size_t pos = (size_t)(r.p - base);
    const size_t pad = (p.alignment - (pos % p.alignment)) % p.alignment;
    p.data_offset = pos + pad;
    if (p.data_offset > (size_t)(r.end - base)) throw std::runtime_error("gguf: data offset past end of file");
    return p;
}

// Matches llama.cpp/HF shard naming `*-XXXXX-of-NNNNN.gguf` on the basename.
struct ShardPattern {
    bool ok = false;
    std::string prefix;   // everything before the shard-index digits
    size_t count = 0;
    size_t width = 0;     // zero-pad width of the index
};

ShardPattern shard_pattern(const std::string & path) {
    ShardPattern sp;
    const size_t slash = path.find_last_of("/\\");
    const std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    if (base.size() < 5 || base.compare(base.size() - 5, 5, ".gguf") != 0) return sp;
    const size_t dot = base.size() - 5;
    const size_t of = base.rfind("-of-", dot);
    if (of == std::string::npos) return sp;
    if (of + 4 >= dot) return sp;
    for (size_t j = of + 4; j < dot; ++j)
        if (!std::isdigit((unsigned char)base[j])) return sp;
    sp.count = 0;
    for (size_t j = of + 4; j < dot; ++j) sp.count = sp.count * 10 + (size_t)(base[j] - '0');

    size_t e = of, b = e;
    while (b > 0 && std::isdigit((unsigned char)base[b - 1])) --b;
    if (b == e) return sp;
    sp.width = e - b;
    sp.prefix = path.substr(0, slash == std::string::npos ? b : slash + 1 + b);
    sp.ok = true;
    return sp;
}

std::string zpad(uint64_t v, size_t w) {
    std::string s = std::to_string(v);
    while (s.size() < w) s.insert(s.begin(), '0');
    return s;
}

} // namespace

size_t ggml_type_block_size(uint32_t type) {
    switch (type) {
        case 0: case 1: case 24: case 25: case 26: case 27: case 28: case 30: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: case 20: return 32;
        default: return 256;   // all K-quants and IQ types
    }
}

size_t ggml_type_size(uint32_t type) {
    switch (type) {
        case 0: return 4;    // F32
        case 1: return 2;    // F16
        case 2: return 18;   // Q4_0
        case 3: return 20;   // Q4_1
        case 6: return 22;   // Q5_0
        case 7: return 24;   // Q5_1
        case 8: return 34;   // Q8_0
        case 9: return 36;   // Q8_1
        case 10: return 84;  // Q2_K
        case 11: return 110; // Q3_K
        case 12: return 144; // Q4_K
        case 13: return 176; // Q5_K
        case 14: return 210; // Q6_K
        case 15: return 292; // Q8_K
        case 20: return 18;  // IQ4_NL
        case 23: return 136; // IQ4_XS
        case 16: return 66;  // IQ2_XXS: 2 + 32*2
        case 17: return 74;  // IQ2_XS: 2 + 32*2 + 8
        case 18: return 98;  // IQ3_XXS: 2 + 3*32
        case 19: return 50;  // IQ1_S: 2 + 32 + 16
        case 21: return 110; // IQ3_S: 2 + 13*8 + 4
        case 22: return 82;  // IQ2_S: 2 + 64 + 16
        case 29: return 56;  // IQ1_M: 32 + 16 + 8
        case 24: return 1;   // I8
        case 25: return 2;   // I16
        case 26: return 4;   // I32
        case 27: return 8;   // I64
        case 28: return 8;   // F64
        case 30: return 2;   // BF16
        default: return 0;
    }
}

const char * ggml_type_name(uint32_t type) {
    switch (type) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 34: return "TQ1_0";
        case 35: return "TQ2_0";
        default: return "UNKNOWN";
    }
}

GgufFile::~GgufFile() {
    for (const auto & s : shards_) unmap_file(s.map, s.size);
}

void GgufFile::open(const std::string & path) {
    const ShardPattern sp = shard_pattern(path);
    std::vector<std::string> paths;
    if (sp.ok && sp.count > 1) {
        paths.reserve(sp.count);
        bool complete = true;
        for (size_t i = 1; i <= sp.count; ++i) {
            // prefix ends just before the index digits (the '-' separator is
            // already part of it).
            paths.push_back(sp.prefix + zpad(i, sp.width) + "-of-" +
                            zpad(sp.count, sp.width) + ".gguf");
            FILE * probe = std::fopen(paths.back().c_str(), "rb");
            if (!probe) complete = false;
            else std::fclose(probe);
        }
        // A lone shard is legal when the rest of the model is supplied as a
        // sidecar (e.g. Qwen4's PLE table from another quantization's shard 2).
        // Missing tensors still fail loudly in the loader's require().
        if (!complete) paths.assign(1, path);
    } else {
        paths.push_back(path);
    }

    for (size_t i = 0; i < paths.size(); ++i) {
        // A missing shard names itself in the error; that is the clear
        // multi-shard diagnostic.
        const Mapping m = map_file(paths[i]);
        Reader r{(const uint8_t *)m.map, (const uint8_t *)m.map + m.size};
        Parsed p;
        try {
            p = parse_gguf(r, (const uint8_t *)m.map);
        } catch (...) {
            unmap_file(m.map, m.size);
            throw;
        }

        ShardMap s;
        s.map = m.map;
        s.size = m.size;
        s.data_offset = p.data_offset;
        s.path = paths[i];
        shards_.push_back(std::move(s));

        if (i == 0) {
            // Shard 1 owns the metadata and the alignment.
            alignment_ = p.alignment;
            architecture_ = p.architecture;
            int_meta_ = std::move(p.int_meta);
            float_meta_ = std::move(p.float_meta);
            str_meta_ = std::move(p.str_meta);
            str_array_meta_ = std::move(p.str_array_meta);
            i32_array_meta_ = std::move(p.i32_array_meta);
            i64_array_meta_ = std::move(p.i64_array_meta);
        } else {
            // Later shards contribute only keys shard 1 does not have.
            for (const auto & kv : p.int_meta) if (!has_key(kv.first)) int_meta_.push_back(kv);
            for (const auto & kv : p.float_meta) if (!has_key(kv.first)) float_meta_.push_back(kv);
            for (const auto & kv : p.str_meta) if (!has_key(kv.first)) str_meta_.push_back(kv);
            for (const auto & kv : p.str_array_meta) if (!has_key(kv.first)) str_array_meta_.push_back(kv);
            for (const auto & kv : p.i32_array_meta) if (!has_key(kv.first)) i32_array_meta_.push_back(kv);
            for (const auto & kv : p.i64_array_meta) if (!has_key(kv.first)) i64_array_meta_.push_back(kv);
        }
        for (auto & t : p.tensors) {
            t.shard_idx = (uint32_t)i;
            tensors_.push_back(std::move(t));
        }
    }

    if (alignment_ == 0 || (alignment_ & (alignment_ - 1))) alignment_ = 32;
}

const GgufTensor * GgufFile::find(const std::string & name) const {
    for (const auto & t : tensors_) if (t.name == name) return &t;
    return nullptr;
}

uint64_t GgufFile::tensor_file_offset(const GgufTensor & t) const {
    const ShardMap & s = shards_.at(t.shard_idx);
    return s.data_offset + t.offset;
}

const void * GgufFile::data(const GgufTensor & t) const {
    const ShardMap & s = shards_.at(t.shard_idx);
    if (s.data_offset + t.offset + t.n_bytes > s.size) throw std::runtime_error("gguf: tensor out of range");
    return (const uint8_t *)s.map + s.data_offset + t.offset;
}

GgufTensor GgufFile::slice_rows(const GgufTensor & t, uint64_t row_begin, uint64_t n_rows) const {
    if (t.dims.size() != 2) throw std::runtime_error("gguf: slice_rows needs a 2D tensor");
    const uint64_t cols = t.dims[0];
    const uint64_t rows = t.dims[1];
    if (row_begin + n_rows > rows) throw std::runtime_error("gguf: slice_rows out of range");
    const size_t bs = ggml_type_block_size(t.type);
    const size_t ts = ggml_type_size(t.type);
    if (bs == 0 || ts == 0 || cols % bs)
        throw std::runtime_error("gguf: slice_rows cols not a multiple of block size");
    const uint64_t row_bytes = (cols / bs) * ts;
    GgufTensor out = t;
    out.offset = t.offset + row_begin * row_bytes;
    out.dims = {cols, n_rows};
    out.n_elements = (size_t)(cols * n_rows);
    out.n_bytes = (size_t)(cols * n_rows / bs * ts);
    return out;
}

bool GgufFile::has_key(const std::string & key) const {
    for (const auto & kv : int_meta_) if (kv.first == key) return true;
    for (const auto & kv : float_meta_) if (kv.first == key) return true;
    for (const auto & kv : str_meta_) if (kv.first == key) return true;
    for (const auto & kv : str_array_meta_) if (kv.first == key) return true;
    for (const auto & kv : i32_array_meta_) if (kv.first == key) return true;
    for (const auto & kv : i64_array_meta_) if (kv.first == key) return true;
    return false;
}

float GgufFile::f32(const std::string & key) const {
    for (const auto & kv : float_meta_) if (kv.first == key) return kv.second;
    throw std::runtime_error("gguf: missing key " + key);
}

uint32_t GgufFile::u32(const std::string & key) const {
    for (const auto & kv : int_meta_) if (kv.first == key) return kv.second;
    throw std::runtime_error("gguf: missing key " + key);
}

const std::string & GgufFile::str(const std::string & key) const {
    for (const auto & kv : str_meta_) if (kv.first == key) return kv.second;
    throw std::runtime_error("gguf: missing key " + key);
}

const std::vector<std::string> & GgufFile::str_array(const std::string & key) const {
    for (const auto & kv : str_array_meta_) if (kv.first == key) return kv.second;
    throw std::runtime_error("gguf: missing key " + key);
}

const std::vector<int32_t> & GgufFile::i32_array(const std::string & key) const {
    for (const auto & kv : i32_array_meta_) if (kv.first == key) return kv.second;
    throw std::runtime_error("gguf: missing key " + key);
}

const std::vector<int64_t> & GgufFile::get_i64_array(const std::string & key) const {
    for (const auto & kv : i64_array_meta_) if (kv.first == key) return kv.second;
    throw std::runtime_error("gguf: missing key " + key);
}

} // namespace kata
