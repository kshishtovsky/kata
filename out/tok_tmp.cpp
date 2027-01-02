#include "kata/gguf.h"
#include "kata/tokenizer.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s model.gguf text.txt out.bin [max_tokens]\n", argv[0]); return 2; }
    kata::GgufFile f; f.open(argv[1]);
    kata::Tokenizer tok; tok.load(f);
    std::ifstream tf(argv[2], std::ios::binary);
    std::ostringstream ss; ss << tf.rdbuf();
    std::vector<uint32_t> t = tok.encode(ss.str(), false, true);
    if (argc > 4) { size_t n = static_cast<size_t>(std::strtoul(argv[4], nullptr, 10)); if (t.size() > n) t.resize(n); }
    std::ofstream of(argv[3], std::ios::binary);
    of.write(reinterpret_cast<const char *>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(uint32_t)));
    std::fprintf(stderr, "tokens=%zu\n", t.size());
    return 0;
}
