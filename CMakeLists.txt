cmake_minimum_required(VERSION 3.20)
project(kata LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(KATA_COVERAGE "Build with gcov instrumentation" OFF)
option(KATA_HIP "Enable ROCm/HIP GPU backend" OFF)

add_library(kata_core
  src/backend.cpp
  src/config.cpp
  src/cpu.cpp
  src/device.cpp
  src/norm.cpp
  src/placement.cpp
  src/gguf.cpp
  src/gemv.cpp
  src/gemm.cpp
  src/pool.cpp
  src/attn.cpp
  src/prefill.cpp
  src/model.cpp
  src/rope.cpp
    src/sampler.cpp
  src/quant.cpp
  src/shortconv.cpp
  src/tokenizer.cpp
  src/server.cpp
)
target_include_directories(kata_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(kata_core PRIVATE -Wall -Wextra -Wpedantic -O3)

find_package(Threads REQUIRED)
target_link_libraries(kata_core PUBLIC Threads::Threads)
if(WIN32)
  target_link_libraries(kata_core PUBLIC ws2_32)
endif()

if(KATA_HIP)
  set(KATA_HIP_ARCH "gfx1100" CACHE STRING "Target AMD GPU architecture(s) for HIP")
  find_package(hip CONFIG REQUIRED)
  set_source_files_properties(src/hip/hip_kernels.hip PROPERTIES
    LANGUAGE CXX
    # HIP_ENABLE_WARP_SYNC_BUILTINS: the ROCm 6.4 Windows headers hide
    # __shfl_*_sync behind this opt-in (preview since 6.2); every kernel here
    # uses the explicit-mask form.
    COMPILE_OPTIONS "-x;hip;--offload-arch=${KATA_HIP_ARCH};-DHIP_ENABLE_WARP_SYNC_BUILTINS"
  )
  add_library(kata_hip STATIC src/hip/hip_backend.cpp src/hip/hip_kernels.hip)
  if(KATA_HIP_ARCH MATCHES "gfx110[0-3]")
    target_compile_definitions(kata_hip PRIVATE KATA_WMMA_ARCH=1)
  else()
    target_compile_definitions(kata_hip PRIVATE KATA_WMMA_ARCH=0)
  endif()
  target_include_directories(kata_hip PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # amdclang++ locates its device libraries relative to the compiler binary;
  # the project's G:/llm/rocm-win/Scripts shim is a bare copy, so spell the
  # real ROCm root out. Falls back to the installed SDK when ROCM_PATH is unset.
  if(NOT DEFINED ENV{ROCM_PATH} AND DEFINED ENV{HIP_PATH})
    set(ENV{ROCM_PATH} "$ENV{HIP_PATH}")
  endif()
  if(DEFINED ENV{ROCM_PATH})
    target_compile_options(kata_hip PRIVATE "--rocm-path=$ENV{ROCM_PATH}")
  endif()
  target_compile_options(kata_hip PRIVATE -Wall -Wextra -Wpedantic -O3)
  target_link_libraries(kata_hip PUBLIC hip::host)
  target_compile_definitions(kata_core PUBLIC KATA_HAS_HIP=1)
  target_link_libraries(kata_core PUBLIC kata_hip)
endif()
# and picks the fastest path at runtime.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_definitions(kata_core PRIVATE KATA_X86=1)
  if(MINGW)
    target_compile_options(kata_core PRIVATE -Wa,-muse-unaligned-vector-move)
  endif()
endif()

if(KATA_COVERAGE)
  target_compile_options(kata_core PRIVATE --coverage -O0 -g)
  target_link_options(kata_core PUBLIC --coverage)
endif()

add_executable(kata_ppl tools/pata_ppl.cpp)
target_link_libraries(kata_ppl PRIVATE kata_core)

add_executable(kata_heat tools/kata_heat.cpp)
target_link_libraries(kata_heat PRIVATE kata_core)

add_executable(kata_place tools/kata_place.cpp)
target_link_libraries(kata_place PRIVATE kata_core)

add_executable(kata_gguf_info tools/gguf_info.cpp)
target_link_libraries(kata_gguf_info PRIVATE kata_core)

add_executable(bench_gemv bench/bench_gemv.cpp)
target_link_libraries(bench_gemv PRIVATE kata_core)

add_executable(bench_attn bench/bench_attn.cpp)
target_link_libraries(bench_attn PRIVATE kata_core)
add_executable(bench_rope bench/bench_rope.cpp)
target_link_libraries(bench_rope PRIVATE kata_core)
add_executable(bench_norm bench/bench_norm.cpp)
target_link_libraries(bench_norm PRIVATE kata_core)

add_executable(kata_run run/kata_run.cpp)
target_link_libraries(kata_run PRIVATE kata_core)

add_executable(bench_real_weights bench/bench_real_weights.cpp)
add_executable(bench_k4 bench/bench_k4.cpp)
add_executable(peak_bench tools/peak_bench.cpp)
target_link_libraries(peak_bench PRIVATE Threads::Threads)

add_executable(bench_msweep bench/bench_msweep.cpp)
target_link_libraries(bench_msweep PRIVATE kata_core)

add_executable(bench_gemm bench/bench_gemm.cpp)
target_link_libraries(bench_real_weights PRIVATE kata_core ${CMAKE_DL_LIBS})
target_link_libraries(bench_k4 PRIVATE kata_core ${CMAKE_DL_LIBS})
target_link_libraries(bench_gemm PRIVATE kata_core)

# EXP-0046: draft acceptance and verification cost for speculative decoding.
add_executable(bench_spec bench/bench_spec.cpp)
target_link_libraries(bench_spec PRIVATE kata_core)

add_executable(bench_batch bench/bench_batch.cpp)
target_link_libraries(bench_batch PRIVATE kata_core)

# EXP-0072: q4_K GEMV on the GPU. Not part of the C++ build because it needs
# hipcc; build it by hand:
#   hipcc -O3 bench/bench_hip_gemv.cpp -o build/bench_hip_gemv \
#         -I include -L build -lkata_core -lpthread

# Optional : compares our kernels against a local llama.cpp build.
add_executable(bench_vs_ggml bench/bench_vs_ggml.cpp)
target_link_libraries(bench_vs_ggml PRIVATE kata_core ${CMAKE_DL_LIBS})

find_package(GTest QUIET)
if(GTest_FOUND)
  set(KATA_GTEST_TARGET GTest::gtest_main)
else()
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(GTEST QUIET gtest_main)
  endif()
  if(GTEST_FOUND)
    set(KATA_GTEST_TARGET ${GTEST_LIBRARIES})
    set(KATA_GTEST_INCLUDES ${GTEST_INCLUDE_DIRS})
  else()
    include(FetchContent)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    set(KATA_GTEST_TARGET GTest::gtest_main)
  endif()
endif()

enable_testing()
add_executable(kata_tests EXCLUDE_FROM_ALL
  tests/test_quant.cpp tests/test_gemv.cpp tests/test_shortconv.cpp
  tests/test_pool.cpp tests/test_norm.cpp tests/test_rope.cpp
  tests/test_sampler.cpp tests/test_attn.cpp tests/test_gemm.cpp tests/test_prefill.cpp tests/test_prof.cpp
  tests/test_routing.cpp
  tests/test_gguf.cpp
  tests/test_config.cpp
  tests/test_placement.cpp
  tests/test_backend.cpp
  tests/test_hip_kernels.cpp
  tests/test_model.cpp tests/test_qwen4exp.cpp)
if(DEFINED KATA_GTEST_INCLUDES)
  target_include_directories(kata_tests PRIVATE ${KATA_GTEST_INCLUDES})
endif()
target_link_libraries(kata_tests PRIVATE kata_core ${KATA_GTEST_TARGET})

if(KATA_COVERAGE)
  target_compile_options(kata_tests PRIVATE --coverage -O0 -g)
endif()

add_test(NAME unit COMMAND kata_tests)

# QK layout microbenchmark. Frozen: build_qk_layout --selftest is meant to run in
# make bench, because three iterations were lost to un-frozen oracle numbers.
add_executable(bench_qk_layout bench/bench_qk_layout.cpp)
target_compile_options(bench_qk_layout PRIVATE -O3)
