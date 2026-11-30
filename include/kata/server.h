#pragma once
#include "kata/config.h"
#include "kata/sampler.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace kata {

class Model;
class Tokenizer;

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string model_name = "kata";
    size_t n_ctx = 4096;
    SamplerConfig default_sampling;
    Config exec_cfg;
};

/// Blocking single-model OpenAI-compatible HTTP/1.1 + SSE server
/// (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`)
/// with prefix KV reuse and formatted console telemetry.
int run_openai_server(Model & model, const Tokenizer & tok, const ServerConfig & cfg);

} // namespace kata
