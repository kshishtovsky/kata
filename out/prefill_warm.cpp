#include "kata/model.h"
#include "kata/placement.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
#ifdef _WIN32
    SetProcessAffinityMask(GetCurrentProcess(), 0x55555555ull);
#endif
    kata::Config cfg;
    cfg.placement.fixed = kata::Device::Gpu;
    cfg.placement.kv = kata::Device::Gpu;
    cfg.placement.experts = kata::Device::Gpu;
    cfg.placement.experts_on_gpu = 0;
    cfg.placement.router = kata::Device::Gpu;
    cfg.gpu_kv_dtype = kata::KvDtype::Int4;
    cfg.ubatch = 4096;
    kata::Model m(cfg);
    m.load(argv[1], 16640, argv[2]);
    std::vector<uint32_t> toks;
    {
        std::ifstream f(argv[3], std::ios::binary);
        f.seekg(0, std::ios::end);
        const size_t bytes = (size_t)f.tellg();
        f.seekg(0);
        toks.resize(bytes / 4);
        f.read(reinterpret_cast<char *>(toks.data()), (std::streamsize)(toks.size() * 4));
    }
    for (int i = 0; i < 2; ++i) {
        kata::ModelState st;
        const auto t0 = std::chrono::steady_clock::now();
        m.prefill(toks.data(), toks.size(), st);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("prefill%d %.1f ms = %.1f tok/s\n", i, ms, 1000.0 * toks.size() / ms);
    }
    return 0;
}
