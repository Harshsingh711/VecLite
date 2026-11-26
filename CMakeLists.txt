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
  # /permissive- is C++ only; /W4 is applied to VecLite's own targets, not to
  # the bundled sqlite3.c / shell.c (which produce thousands of /W4 warnings).
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/permissive-> /utf-8 /wd4100 /wd4996)
  set(VECLITE_WARN /W4)
else()
  set(VECLITE_WARN -Wall -Wextra -Wno-unused-parameter)
endif()

# Fuzzers need sanitizers; default to ASan + UBSan when none were requested
# (VECLITE_SANITIZE=none builds them without any sanitizer).
if(VECLITE_SANITIZE STREQUAL "none")
  set(VECLITE_SANITIZE "")
elseif(VECLITE_BUILD_FUZZERS AND NOT VECLITE_SANITIZE)
  if(MSVC)
    set(VECLITE_SANITIZE address)
  else()
    set(VECLITE_SANITIZE "address;undefined")
  endif()
  message(STATUS "VecLite fuzzers: defaulting VECLITE_SANITIZE to ${VECLITE_SANITIZE}")
endif()

if(VECLITE_SANITIZE)
  if(MSVC)
    # MSVC only implements AddressSanitizer.
    if(NOT VECLITE_SANITIZE STREQUAL "address")
      message(FATAL_ERROR "MSVC supports only VECLITE_SANITIZE=address (got '${VECLITE_SANITIZE}')")
    endif()
    add_compile_options(/fsanitize=address /Zi)
    add_link_options(/INCREMENTAL:NO /DEBUG)
  else()
    string(REPLACE ";" "," _san "${VECLITE_SANITIZE}")
    add_compile_options(-fsanitize=${_san} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${_san})
  endif()
endif()

# ---------------------------------------------------------------- fuzzing engine
# VECLITE_FUZZ_ENGINE:
#   libfuzzer  - clang's -fsanitize=fuzzer (Linux, macOS with LLVM clang), or on
#                llvm-mingw the libclang_rt.fuzzer archive linked by hand
#                (the driver rejects -fsanitize=fuzzer for *-windows-gnu)
#   standalone - tests/fuzz/standalone_main.cpp (any compiler, incl. MSVC/GCC)
#   auto       - libfuzzer when available, else standalone
set(VECLITE_FUZZ_ENGINE "auto" CACHE STRING "Fuzzing engine: auto, libfuzzer or standalone")
set(VECLITE_FUZZ_LINK "")
if(VECLITE_BUILD_FUZZERS)
  set(_engine "${VECLITE_FUZZ_ENGINE}")
  set(_mingw_fuzzer_lib "")
  if(_engine STREQUAL "auto" OR _engine STREQUAL "libfuzzer")
    set(_have_lf OFF)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
      include(CheckCXXSourceCompiles)
      set(CMAKE_REQUIRED_FLAGS "-fsanitize=fuzzer")
      set(CMAKE_REQUIRED_LINK_OPTIONS "-fsanitize=fuzzer")
      check_cxx_source_compiles(
        "#include <cstddef>\n#include <cstdint>\nextern \"C\" int LLVMFuzzerTestOneInput(const uint8_t*, size_t) { return 0; }"
        VECLITE_HAVE_FSANITIZE_FUZZER)
      unset(CMAKE_REQUIRED_FLAGS)
      unset(CMAKE_REQUIRED_LINK_OPTIONS)
      if(VECLITE_HAVE_FSANITIZE_FUZZER)
        set(_have_lf ON)
      elseif(MINGW)
        execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-resource-dir
                        OUTPUT_VARIABLE _rdir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
          set(_farch x86_64)
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
          set(_farch aarch64)
        else()
          set(_farch i386)
        endif()
        if(_rdir AND EXISTS "${_rdir}/lib/windows/libclang_rt.fuzzer-${_farch}.a")
          set(_mingw_fuzzer_lib "${_rdir}/lib/windows/libclang_rt.fuzzer-${_farch}.a")
          set(_have_lf ON)
        endif()
      endif()
    endif()
    if(_have_lf)
      set(_engine libfuzzer)
    elseif(_engine STREQUAL "libfuzzer")
      message(FATAL_ERROR "VECLITE_FUZZ_ENGINE=libfuzzer, but libFuzzer is not available with this compiler")
    else()
      set(_engine standalone)
    endif()
  endif()
  set(VECLITE_FUZZ_ENGINE_RESOLVED "${_engine}")
  message(STATUS "VecLite fuzzing engine: ${_engine} ${_mingw_fuzzer_lib}")
  if(_engine STREQUAL "libfuzzer")
    # Coverage instrumentation for every object (library + SQLite), so the
    # fuzzer is guided by the code under test.
    if(_mingw_fuzzer_lib)
      add_compile_options(-fsanitize-coverage=inline-8bit-counters,pc-table,trace-cmp)
      set(VECLITE_FUZZ_LINK "${_mingw_fuzzer_lib}")
    else()
      add_compile_options(-fsanitize=fuzzer-no-link)
      set(VECLITE_FUZZ_LINK "-fsanitize=fuzzer")
    endif()
  endif()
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

  # Bugs found by fuzzing / stress testing stay fixed: each repro must run
  # through the shell without crashing.
  if(VECLITE_BUILD_SHELL)
    file(GLOB _regressions ${CMAKE_CURRENT_SOURCE_DIR}/tests/fuzz/regressions/*.sql)
    foreach(_r ${_regressions})
      get_filename_component(_n ${_r} NAME_WE)
      add_test(NAME regression_${_n}
               COMMAND ${CMAKE_COMMAND} -DSHELL=$<TARGET_FILE:sqlite3_veclite> -DSCRIPT=${_r}
                       -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/fuzz/run_sql_regression.cmake)
      set_tests_properties(regression_${_n} PROPERTIES LABELS regression)
    endforeach()
  endif()

  add_executable(bench_core bench/bench_core.cpp)
  target_link_libraries(bench_core PRIVATE veclite_core)

  # Crash-consistency stress test: kills child writers mid-transaction and
  # verifies the database after every crash (see tests/stress/crash_stress.cpp).
  add_executable(crash_stress tests/stress/crash_stress.cpp)
  target_link_libraries(crash_stress PRIVATE veclite_static)
  target_compile_options(crash_stress PRIVATE ${VECLITE_WARN})
  add_test(NAME crash_stress COMMAND crash_stress --seconds 20 --dir ${CMAKE_CURRENT_BINARY_DIR}/crash_stress_db)
  set_tests_properties(crash_stress PROPERTIES LABELS stress TIMEOUT 600)

  if(MINGW)
    target_link_options(test_core PRIVATE -static)
    target_link_options(test_sql PRIVATE -static)
    target_link_options(bench_core PRIVATE -static)
    target_link_options(crash_stress PRIVATE -static)
  endif()
endif()

if(VECLITE_BUILD_FUZZERS)
  # fuzz_graph / fuzz_vector_parse; with the standalone engine the targets are
  # linked with tests/fuzz/standalone_main.cpp. Seed corpora: tests/fuzz/corpus/<target>.
  foreach(f fuzz_graph fuzz_vector_parse)
    if(VECLITE_FUZZ_ENGINE_RESOLVED STREQUAL "libfuzzer")
      add_executable(${f} tests/fuzz/${f}.cpp)
      target_link_libraries(${f} PRIVATE veclite_static ${VECLITE_FUZZ_LINK})
    else()
      add_executable(${f} tests/fuzz/${f}.cpp tests/fuzz/standalone_main.cpp)
      target_link_libraries(${f} PRIVATE veclite_static)
    endif()
    if(MINGW)
      target_link_options(${f} PRIVATE -static)
    endif()
    string(REPLACE "fuzz_" "" _corpus ${f})
    if(VECLITE_BUILD_TESTS)
      # Replays the seed corpus only (-runs=0 works for both engines).
      add_test(NAME ${f}_corpus COMMAND ${f} -runs=0 ${CMAKE_CURRENT_SOURCE_DIR}/tests/fuzz/corpus/${_corpus})
      set_tests_properties(${f}_corpus PROPERTIES LABELS fuzz)
    endif()
  endforeach()
endif()
