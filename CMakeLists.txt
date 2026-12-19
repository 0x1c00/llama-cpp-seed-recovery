cmake_minimum_required(VERSION 3.16)
project(llama-cpp-seed-recovery CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(seed-search search.cpp)
find_package(Threads REQUIRED)
target_link_libraries(seed-search PRIVATE Threads::Threads)

if(MSVC)
  target_compile_options(seed-search PRIVATE /O2 /W4)
  # MSVC has no per-function target attributes; pick the SIMD backend at
  # compile time. Default is AVX2 (most x86-64 CPUs since 2013); pass
  # -DSEED_MSVC_ARCH=AVX512 for an AVX-512 build, or NONE for scalar.
  set(SEED_MSVC_ARCH "AVX2" CACHE STRING "MSVC SIMD arch: AVX2, AVX512, NONE")
  if(SEED_MSVC_ARCH STREQUAL "AVX2")
    target_compile_options(seed-search PRIVATE /arch:AVX2)
  elseif(SEED_MSVC_ARCH STREQUAL "AVX512")
    target_compile_options(seed-search PRIVATE /arch:AVX512)
  endif()
else()
  target_compile_options(seed-search PRIVATE -O3 -Wall -Wextra -funroll-loops)
  # No -march flags needed: on x86-64 GCC/Clang the AVX2/AVX-512 screening
  # functions carry target attributes and are dispatched at runtime, so a
  # single binary runs on any x86-64 CPU. ARM64 uses NEON unconditionally.
endif()

enable_testing()
add_test(NAME selftest COMMAND seed-search --selftest)
