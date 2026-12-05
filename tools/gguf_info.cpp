// Diagnostic: dump a GGUF's architecture, shape metadata and tensor table.
// Not a benchmark -- exists so a new model family can be checked against
// Model::load's expectations before a 20+ GB mapping is attempted.
#include "kata/gguf.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: kata_gguf_info <model.gguf> [--keys] [--tensors] [--arch-only]\n");
        return 2;
    }
    bool show_keys = false, show_tensors = false, arch_only = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--keys") show_keys = true;
        else if (a == "--tensors") show_tensors = true;
        else if (a == "--arch-only") arch_only = true;
    }
    try {
        kata::GgufFile f;
        f.open(argv[1]);
        std::printf("architecture: %s\n", f.architecture().c_str());
        std::printf("shards: %zu\n", f.shard_count());
        for (size_t i = 0; i < f.shard_count(); ++i)
            std::printf("  [%zu] %s\n", i, f.shard_path(i).c_str());
        std::printf("tensors: %zu  alignment: %u\n", f.tensors().size(), f.alignment());
        if (arch_only) return 0;

        const std::string k = f.architecture() + ".";
        const char * suffixes[] = {
            "embedding_length", "block_count", "feed_forward_length",
            "expert_count", "expert_used_count", "expert_feed_forward_length",
            "expert_gating_func", "attention.head_count", "attention.head_count_kv",
            "attention.key_length", "attention.value_length",
            "attention.layer_norm_rms_epsilon", "rope.dimension_count", "rope.freq_base",
            "rope.scaling.factor", "rope.scaling.type",
            "ssm.conv_kernel", "ssm.state_size", "ssm.group_count",
            "ssm.time_step_rank", "ssm.inner_size",
            "full_attention_interval", "nextn_predict_layers",
            "context_length", "vocab_size",
        };
        for (const char * s : suffixes) {
            const std::string key = k + s;
            if (!f.has_key(key)) continue;
            // rope.freq_base and eps are floats; the rest are ints in practice.
            const std::string sf = s;
            if (sf == "rope.freq_base" || sf == "attention.layer_norm_rms_epsilon" || sf == "rope.scaling.factor")
                std::printf("%s = %g\n", key.c_str(), f.f32(key));
            else
                std::printf("%s = %u\n", key.c_str(), f.u32(key));
        }
        if (show_keys) {
            std::printf("(use --tensors for the full table; metadata dump not implemented)\n");
        }
        if (show_tensors) {
            std::map<uint32_t, size_t> by_type;
            size_t total = 0;
            for (const auto & t : f.tensors()) {
                by_type[t.type] += t.n_bytes;
                total += t.n_bytes;
            }
            for (const auto & [ty, bytes] : by_type)
                std::printf("type %2u (%-8s): %12zu bytes (%.2f GiB)\n", ty,
                            kata::ggml_type_name(ty), bytes, bytes / 1073741824.0);
            std::printf("total tensor bytes: %.2f GiB\n", total / 1073741824.0);
            for (const auto & t : f.tensors()) {
                std::printf("%-72s type=%2u shard=%u dims=", t.name.c_str(), t.type, t.shard_idx);
                for (auto d : t.dims) std::printf("%llu,", (unsigned long long)d);
                std::printf(" bytes=%zu\n", t.n_bytes);
            }
        } else {
            std::map<uint32_t, size_t> by_type;
            size_t total = 0;
            for (const auto & t : f.tensors()) { by_type[t.type] += t.n_bytes; total += t.n_bytes; }
            for (const auto & [ty, bytes] : by_type)
                std::printf("type %2u (%-8s): %12zu bytes (%.2f GiB)\n", ty,
                            kata::ggml_type_name(ty), bytes, bytes / 1073741824.0);
            std::printf("total tensor bytes: %.2f GiB\n", total / 1073741824.0);
            // One example tensor per interesting name pattern.
            const char * pats[] = {"token_embd", "blk.0.", "blk.1.", "blk.2.", "blk.3.", "output"};
            for (const char * p : pats) {
                for (const auto & t : f.tensors()) {
                    if (t.name.find(p) == std::string::npos) continue;
                    std::printf("%-64s type=%2u shard=%u dims=", t.name.c_str(), t.type, t.shard_idx);
                    for (auto d : t.dims) std::printf("%llu,", (unsigned long long)d);
                    std::printf("\n");
                }
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
