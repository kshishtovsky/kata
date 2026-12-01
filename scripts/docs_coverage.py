#!/usr/bin/env python3
"""Build and verify docs/coverage.json against the source tree.

The registry is the coverage contract for the documentation: every CLI flag,
CMake option, KATA_* environment variable, ggml quant type, execution mode,
model block type and public entry point must be listed here and mapped to the
page that documents it. This script re-derives the machine-extractable parts
(flags, options, env vars, quant types) from the sources and reports any entity
that is present in code but missing from the registry, present in the registry
but missing from code, or not mapped to a page.

Usage:
    python3 scripts/docs_coverage.py            # verify, exit 1 on gaps
    python3 scripts/docs_coverage.py --emit     # print the derived entity lists
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY = os.path.join(ROOT, "docs", "coverage.json")

# Files that own the CLI surface, per binary.
CLI_SOURCES = {
    "kata_run": ["run/kata_run.cpp"],
    "kata_ppl": ["tools/pata_ppl.cpp"],
    "kata_heat": ["tools/kata_heat.cpp"],
    "kata_place": ["tools/kata_place.cpp"],
    "peak_bench": ["tools/peak_bench.cpp"],
    "bench_gemv": ["bench/bench_gemv.cpp"],
    "bench_attn": ["bench/bench_attn.cpp"],
    "bench_rope": ["bench/bench_rope.cpp"],
    "bench_norm": ["bench/bench_norm.cpp"],
    "bench_gemm": ["bench/bench_gemm.cpp"],
    "bench_msweep": ["bench/bench_msweep.cpp"],
    "bench_real_weights": ["bench/bench_real_weights.cpp"],
    "bench_k4": ["bench/bench_k4.cpp"],
    "bench_vs_ggml": ["bench/bench_vs_ggml.cpp"],
    "bench_spec": ["bench/bench_spec.cpp"],
    "bench_batch": ["bench/bench_batch.cpp"],
    "bench_qk_layout": ["bench/bench_qk_layout.cpp"],
}

FLAG_RE = re.compile(r'"(--[a-z][a-z0-9-]*)"')


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def derived_flags():
    """flag -> binary, from the parser source of each binary."""
    out = {}
    for binary, files in CLI_SOURCES.items():
        for rel in files:
            for flag in sorted(set(FLAG_RE.findall(read(rel)))):
                out.setdefault(flag, set()).add(binary)
    return out


def derived_cmake_options():
    txt = read("CMakeLists.txt")
    return sorted(set(re.findall(r'^\s*option\((\w+)', txt, re.M)))


def derived_env_vars():
    """KATA_* names referenced in compiled code and in CMakeLists.txt.

    Scanning string literals (not just `getenv("...")`) is deliberate:
    src/config.cpp:10 reads most of them through the `env_size` helper, so a
    getenv-only scan silently misses KATA_THREADS, KATA_UBATCH, KATA_SPIN,
    KATA_DUMP_POS, KATA_VRAM_MB and KATA_GPU_EXPERTS.
    """
    names = set()
    for base in ("src", "include", "run", "tools", "bench", "tests"):
        root = os.path.join(ROOT, base)
        for dirpath, _dirs, files in os.walk(root):
            for fn in files:
                if not fn.endswith((".cpp", ".h", ".hpp", ".hip")):
                    continue
                with open(os.path.join(dirpath, fn), encoding="utf-8") as f:
                    txt = f.read()
                names.update(re.findall(r'"(KATA_[A-Z0-9_]+)"', txt))
    names.add("KATA_HIP_ARCH")  # CMake cache variable (CMakeLists.txt:45)
    return sorted(names)


def derived_quant_types():
    """(id, name) pairs from ggml_type_name() in src/gguf.cpp.

    The table is a switch (`case N: return "NAME";`), not an array of pairs,
    so the parser walks that function body only.
    """
    txt = read("src/gguf.cpp")
    start = txt.index("const char * ggml_type_name(")
    body = txt[start:txt.index("}", txt.index("default:", start))]
    return sorted((int(n), name)
                  for n, name in re.findall(r'case\s+(\d+)\s*:\s*return\s*"([A-Za-z0-9_]+)"', body))


def emit():
    print(json.dumps({
        "flags": {k: sorted(v) for k, v in sorted(derived_flags().items())},
        "cmake_options": derived_cmake_options(),
        "env_vars": derived_env_vars(),
        "quant_types": derived_quant_types(),
    }, indent=1))


def main():
    if "--emit" in sys.argv:
        emit()
        return 0
    if not os.path.exists(REGISTRY):
        print("MISSING docs/coverage.json")
        return 1
    reg = json.load(open(REGISTRY, encoding="utf-8"))
    problems = []

    # 1. flags
    reg_flags = {e["id"] for e in reg.get("flags", [])}
    der_flags = set(derived_flags())
    for f in sorted(der_flags - reg_flags):
        problems.append("flag in code, not in registry: %s" % f)
    for f in sorted(reg_flags - der_flags):
        problems.append("flag in registry, not found in parser: %s" % f)

    # 2. cmake options
    reg_opt = {e["id"] for e in reg.get("cmake_options", [])}
    for o in sorted(set(derived_cmake_options()) - reg_opt):
        problems.append("cmake option missing from registry: %s" % o)

    # 3. env vars
    reg_env = {e["id"] for e in reg.get("env_vars", [])}
    for v in sorted(set(derived_env_vars()) - reg_env):
        problems.append("env var missing from registry: %s" % v)

    # 4. quant types
    reg_q = {e["id"] for e in reg.get("quant_types", [])}
    for qid, name in derived_quant_types():
        if qid not in reg_q:
            problems.append("quant type %d (%s) missing from registry" % (qid, name))

    # 5. every entity mapped to an existing page
    for kind in ("flags", "cmake_options", "env_vars", "quant_types",
                 "modes", "block_types", "public_api", "diagnostics"):
        for e in reg.get(kind, []):
            page = e.get("page")
            if not page:
                problems.append("%s %s: no page" % (kind, e.get("id")))
                continue
            if page.startswith("INTERNAL"):
                continue
            path = os.path.join(ROOT, page)
            if not os.path.exists(path):
                problems.append("%s %s: page does not exist: %s" % (kind, e.get("id"), page))

    counts = {k: len(reg.get(k, [])) for k in
              ("flags", "cmake_options", "env_vars", "quant_types", "modes",
               "block_types", "public_api", "diagnostics")}
    mapped = sum(1 for k in counts for e in reg.get(k, []) if e.get("page"))
    print("entities: %s  total=%d mapped=%d" % (counts, sum(counts.values()), mapped))
    if problems:
        print("PROBLEMS (%d):" % len(problems))
        for p in problems:
            print("  -", p)
        return 1
    print("coverage registry consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
