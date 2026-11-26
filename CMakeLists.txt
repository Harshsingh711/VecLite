cmake_minimum_required(VERSION 3.20)
project(veclite VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(VECLITE_BUILD_TESTS "Build unit and SQL tests" ON)
option(VECLITE_BUILD_SHELL "Build a sqlite3 shell with VecLite built in" ON)
option(VECLITE_BUILD_FUZZERS "Build libFuzzer targets (clang only)" OFF)
set(VECLITE_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. address;undefined or thread")

set(SQLITE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sqlite)

# ---------------------------------------------------------------- warnings / sanitizers
if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8 /wd4100 /wd4996)
else()
  set(VECLITE_WARN -Wall -Wextra -Wno-unused-parameter)
endif()

if(VECLITE_SANITIZE)
  string(REPLACE ";" "," _san "${VECLITE_SANITIZE}")
  add_compile_options(-fsanitize=${_san} -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${_san})
endif()

# ---------------------------------------------------------------- architecture
set(VECLITE_X86 OFF)
set(VECLITE_ARM64 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|i[3-6]86)$")
  set(VECLITE_X86 ON)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(VECLITE_ARM64 ON)
endif()
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
  # Universal builds: fall back to scalar unless a single arch is requested.
  list(LENGTH CMAKE_OSX_ARCHITECTURES _narch)
  if(_narch EQUAL 1 AND CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    set(VECLITE_X86 OFF)
    set(VECLITE_ARM64 ON)
  elseif(_narch EQUAL 1 AND CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    set(VECLITE_X86 ON)
    set(VECLITE_ARM64 OFF)
  else()
    set(VECLITE_X86 OFF)
    set(VECLITE_ARM64 OFF)
  endif()
endif()

# ---------------------------------------------------------------- core library (no SQLite)
add_library(veclite_core STATIC
  src/core/common.cpp
  src/core/simd_scalar.cpp
  src/core/simd_dispatch.cpp
  src/core/quant.cpp
  src/core/store.cpp
  src/core/hnsw.cpp)
target_include_directories(veclite_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(veclite_core PRIVATE ${VECLITE_WARN})
find_package(Threads REQUIRED)
target_link_libraries(veclite_core PUBLIC Threads::Threads)

if(VECLITE_X86)
  target_sources(veclite_core PRIVATE src/core/simd_avx2.cpp)
  target_compile_definitions(veclite_core PUBLIC VECLITE_HAVE_AVX2=1)
  if(MSVC)
    set_source_files_properties(src/core/simd_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/core/simd_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
elseif(VECLITE_ARM64)
  target_sources(veclite_core PRIVATE src/core/simd_neon.cpp)
  target_compile_definitions(veclite_core PUBLIC VECLITE_HAVE_NEON=1)
endif()

# ---------------------------------------------------------------- SQLite extension sources
set(VECLITE_SQL_SOURCES
  src/sqlite/extension.cpp
  src/sqlite/vtab.cpp
  src/sqlite/functions.cpp
  src/sqlite/vector_io.cpp)

# Loadable extension: veclite.dll / veclite.so / veclite.dylib
add_library(veclite MODULE ${VECLITE_SQL_SOURCES})
target_include_directories(veclite PRIVATE ${SQLITE_DIR} src/sqlite)
target_compile_options(veclite PRIVATE ${VECLITE_WARN})
target_link_libraries(veclite PRIVATE veclite_core)
set_target_properties(veclite PROPERTIES PREFIX "" CXX_VISIBILITY_PRESET hidden
                                         VISIBILITY_INLINES_HIDDEN ON)
if(MINGW)
  # Self-contained DLL: no libstdc++/libc++ runtime DLLs needed at load time.
  target_link_options(veclite PRIVATE -static)
endif()

# Bundled SQLite (used by tests, the shell, and benchmarks).
add_library(sqlite3_bundled STATIC ${SQLITE_DIR}/sqlite3.c)
target_include_directories(sqlite3_bundled PUBLIC ${SQLITE_DIR})
target_compile_definitions(sqlite3_bundled PUBLIC
  SQLITE_ENABLE_FTS5 SQLITE_ENABLE_MATH_FUNCTIONS SQLITE_DQS=0 SQLITE_THREADSAFE=1)
if(NOT WIN32)
  target_link_libraries(sqlite3_bundled PUBLIC ${CMAKE_DL_LIBS} m)
endif()

# VecLite compiled into an application with SQLITE_CORE (no dlopen needed).
add_library(veclite_static STATIC ${VECLITE_SQL_SOURCES})
target_include_directories(veclite_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include src/sqlite)
target_compile_definitions(veclite_static PUBLIC SQLITE_CORE VECLITE_STATIC)
target_compile_options(veclite_static PRIVATE ${VECLITE_WARN})
target_link_libraries(veclite_static PUBLIC veclite_core sqlite3_bundled)

if(VECLITE_BUILD_SHELL)
  add_executable(sqlite3_veclite ${SQLITE_DIR}/shell.c src/shell_init.c)
  target_compile_definitions(sqlite3_veclite PRIVATE SQLITE_SHELL_INIT_PROC=veclite_shell_init)
  set_target_properties(sqlite3_veclite PROPERTIES OUTPUT_NAME sqlite3-veclite)
  target_link_libraries(sqlite3_veclite PRIVATE veclite_static)
  if(MINGW)
    target_link_options(sqlite3_veclite PRIVATE -static)
  endif()
endif()

# ---------------------------------------------------------------- tests
if(VECLITE_BUILD_TESTS)
  enable_testing()
  add_executable(test_core tests/cpp/test_core.cpp)
  target_link_libraries(test_core PRIVATE veclite_core)
  target_compile_options(test_core PRIVATE ${VECLITE_WARN})
  add_test(NAME core COMMAND test_core)

  add_executable(test_sql tests/cpp/test_sql.cpp)
  target_link_libraries(test_sql PRIVATE veclite_static)
  target_compile_options(test_sql PRIVATE ${VECLITE_WARN})
  add_test(NAME sql COMMAND test_sql)

  add_executable(bench_core bench/bench_core.cpp)
  target_link_libraries(bench_core PRIVATE veclite_core)
  if(MINGW)
    target_link_options(test_core PRIVATE -static)
    target_link_options(test_sql PRIVATE -static)
    target_link_options(bench_core PRIVATE -static)
  endif()
endif()

if(VECLITE_BUILD_FUZZERS)
  foreach(f fuzz_graph fuzz_vector_parse)
    add_executable(${f} tests/fuzz/${f}.cpp)
    target_link_libraries(${f} PRIVATE veclite_static)
    target_compile_options(${f} PRIVATE -fsanitize=fuzzer,address,undefined)
    target_link_options(${f} PRIVATE -fsanitize=fuzzer,address,undefined)
  endforeach()
endif()
