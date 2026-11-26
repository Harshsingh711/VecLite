// Standalone driver for libFuzzer-style targets, used where libFuzzer is not
// available (MSVC, GCC). It links against a target's LLVMFuzzerTestOneInput
// and either replays inputs or runs a simple (non coverage-guided) mutation
// fuzzer seeded from a corpus.
//
//   fuzz_graph_standalone [options] [file-or-dir ...]
//     -runs=N             run N generated inputs (default: 0 if corpus given, else 100000)
//     -max_total_time=S   stop generating inputs after S seconds
//     -seed=N             RNG seed (default: time based; printed at start)
//     -max_len=N          maximum generated input length (default 4096)
//     -timeout=S          abort if a single input runs longer than S seconds (default 30)
//     -artifact_prefix=P  where crash/timeout inputs are written (default ./)
//
// Files are replayed first (directories recursively, sorted). On a crash,
// sanitizer report, or timeout the current input is written to
// <prefix>crash-<hash> / <prefix>timeout-<hash> so it can be replayed by
// passing the file as an argument (to this driver or to a libFuzzer build).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size);

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define VECLITE_DRIVER_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) && !defined(VECLITE_DRIVER_ASAN) && !defined(_MSC_VER)
#define VECLITE_DRIVER_ASAN 1
#endif
#ifdef VECLITE_DRIVER_ASAN
extern "C" void __sanitizer_set_death_callback(void (*callback)(void));
#endif

namespace fs = std::filesystem;
using namespace std::string_view_literals;
using Clock = std::chrono::steady_clock;

namespace {

// State shared with crash handlers. The current input is kept in a fixed
// buffer so handlers do not allocate.
constexpr size_t kMaxLenHard = 1 << 20;
uint8_t g_cur[kMaxLenHard];
std::atomic<size_t> g_cur_len{0};
std::atomic<bool> g_have_input{false};
std::atomic<int64_t> g_start_ns{0};  // 0 = idle
std::atomic<bool> g_dumped{false};
char g_prefix[1024] = "./";

uint64_t fnv1a(const uint8_t* d, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) {
    h ^= d[i];
    h *= 1099511628211ULL;
  }
  return h;
}

// Writes the current input; safe enough to call from a signal handler
// (no allocation, stdio only).
void dump_current(const char* kind) {
  if (!g_have_input.load() || g_dumped.exchange(true)) return;
  const size_t n = g_cur_len.load();
  char path[1200];
  std::snprintf(path, sizeof(path), "%s%s-%016llx", g_prefix, kind,
                static_cast<unsigned long long>(fnv1a(g_cur, n)));
  if (FILE* f = std::fopen(path, "wb")) {
    std::fwrite(g_cur, 1, n, f);
    std::fclose(f);
    std::fprintf(stderr, "\n==standalone== %s: input (%zu bytes) written to %s\n", kind, n, path);
  } else {
    std::fprintf(stderr, "\n==standalone== %s: could not write %s\n", kind, path);
  }
  std::fflush(stderr);
}

void on_death() { dump_current("crash"); }

void on_signal(int sig) {
  dump_current("crash");
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}

#ifdef _WIN32
LONG WINAPI on_seh(EXCEPTION_POINTERS* ep) {
  std::fprintf(stderr, "\n==standalone== unhandled exception 0x%08lx\n",
               static_cast<unsigned long>(ep->ExceptionRecord->ExceptionCode));
  dump_current("crash");
  return EXCEPTION_CONTINUE_SEARCH;
}
#endif

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

void run_one(const uint8_t* d, size_t n) {
  n = std::min(n, kMaxLenHard);
  std::memcpy(g_cur, d, n);
  g_cur_len.store(n);
  g_have_input.store(true);
  g_start_ns.store(now_ns());
  // Run on an exactly-sized heap copy so overreads are caught by ASan.
  std::vector<uint8_t> copy(d, d + n);
  LLVMFuzzerTestOneInput(copy.empty() ? nullptr : copy.data(), copy.size());
  g_start_ns.store(0);
}

std::vector<uint8_t> read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void mutate(std::vector<uint8_t>& v, std::mt19937_64& rng, size_t max_len,
            const std::vector<std::vector<uint8_t>>& pool) {
  auto r = [&](size_t n) { return n ? size_t(rng() % n) : 0; };
  static const uint8_t kInteresting[] = {0, 1, 2, 0x7f, 0x80, 0xff, 0xfe, 16, 32, 64, 100, 127, 128, 255};
  static const std::string_view kTokens[] = {
      "["sv, "]"sv, ","sv, "-"sv, "+"sv, "."sv, "e"sv, "E"sv, "e-"sv, "e+"sv, "1e39"sv, "1e-46"sv,
      "0"sv, "NaN"sv, "inf"sv, " "sv, "\t"sv, "\n"sv, "9999999999999999999999"sv, "0."sv, ".5"sv,
      "[]"sv, "\xff\xff\xff\x7f"sv, "\x00\x00\xc0\x7f"sv, "\x00\x00\x80\x7f"sv};
  const int n_mut = 1 + int(r(8));
  for (int m = 0; m < n_mut; ++m) {
    switch (r(10)) {
      case 0:  // flip a bit
        if (!v.empty()) v[r(v.size())] ^= uint8_t(1u << r(8));
        break;
      case 1:  // random byte
        if (!v.empty()) v[r(v.size())] = uint8_t(rng());
        break;
      case 2:  // interesting byte
        if (!v.empty()) v[r(v.size())] = kInteresting[r(sizeof(kInteresting))];
        break;
      case 3:  // insert random bytes
        if (v.size() < max_len) {
          const size_t at = r(v.size() + 1), k = 1 + r(8);
          for (size_t i = 0; i < k && v.size() < max_len; ++i) v.insert(v.begin() + std::ptrdiff_t(at), uint8_t(rng()));
        }
        break;
      case 4:  // erase a range
        if (!v.empty()) {
          const size_t at = r(v.size()), k = 1 + r(std::min<size_t>(16, v.size() - at));
          v.erase(v.begin() + std::ptrdiff_t(at), v.begin() + std::ptrdiff_t(at + k));
        }
        break;
      case 5: {  // insert a token
        const std::string_view t = kTokens[r(sizeof(kTokens) / sizeof(kTokens[0]))];
        const size_t at = r(v.size() + 1);
        if (v.size() + t.size() <= max_len) v.insert(v.begin() + std::ptrdiff_t(at), t.begin(), t.end());
        break;
      }
      case 6:  // duplicate a range
        if (!v.empty() && v.size() < max_len) {
          const size_t at = r(v.size()), k = 1 + r(std::min<size_t>(64, v.size() - at));
          std::vector<uint8_t> chunk(v.begin() + std::ptrdiff_t(at), v.begin() + std::ptrdiff_t(at + k));
          const size_t to = r(v.size() + 1);
          v.insert(v.begin() + std::ptrdiff_t(to), chunk.begin(), chunk.end());
          if (v.size() > max_len) v.resize(max_len);
        }
        break;
      case 7:  // splice with another corpus entry
        if (!pool.empty()) {
          const auto& o = pool[r(pool.size())];
          if (!o.empty()) {
            const size_t a = r(o.size()), k = 1 + r(o.size() - a);
            const size_t at = r(v.size() + 1);
            v.insert(v.begin() + std::ptrdiff_t(at), o.begin() + std::ptrdiff_t(a), o.begin() + std::ptrdiff_t(a + k));
            if (v.size() > max_len) v.resize(max_len);
          }
        }
        break;
      case 8:  // overwrite 4 bytes with a random / interesting 32-bit value
        if (v.size() >= 4) {
          uint32_t x = (rng() & 1) ? uint32_t(rng()) : uint32_t(kInteresting[r(sizeof(kInteresting))]);
          std::memcpy(&v[r(v.size() - 3)], &x, 4);
        }
        break;
      default:  // add/subtract small value
        if (!v.empty()) v[r(v.size())] += uint8_t(int(r(35)) - 17);
        break;
    }
  }
}

void collect(const fs::path& p, std::vector<fs::path>& out) {
  std::error_code ec;
  if (fs::is_directory(p, ec)) {
    for (auto& e : fs::recursive_directory_iterator(p, ec))
      if (e.is_regular_file()) out.push_back(e.path());
  } else if (fs::exists(p, ec)) {
    out.push_back(p);
  } else {
    std::fprintf(stderr, "==standalone== warning: %s does not exist\n", p.string().c_str());
  }
}

}  // namespace

int main(int argc, char** argv) {
  int64_t runs = -1;
  double max_time = -1;
  uint64_t seed = uint64_t(std::chrono::system_clock::now().time_since_epoch().count());
  size_t max_len = 4096;
  double timeout = 30;
  std::vector<fs::path> files;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&](const char* k) -> const char* {
      const size_t kl = std::strlen(k);
      return a.compare(0, kl, k) == 0 ? a.c_str() + kl : nullptr;
    };
    if (const char* v = val("-runs=")) runs = std::atoll(v);
    else if (const char* v2 = val("-max_total_time=")) max_time = std::atof(v2);
    else if (const char* v3 = val("-seed=")) seed = std::strtoull(v3, nullptr, 10);
    else if (const char* v4 = val("-max_len=")) max_len = std::min<size_t>(kMaxLenHard, size_t(std::atoll(v4)));
    else if (const char* v5 = val("-timeout=")) timeout = std::atof(v5);
    else if (const char* v6 = val("-artifact_prefix=")) std::snprintf(g_prefix, sizeof(g_prefix), "%s", v6);
    else if (!a.empty() && a[0] == '-') std::fprintf(stderr, "==standalone== ignoring unknown flag %s\n", a.c_str());
    else collect(a, files);
  }
  std::sort(files.begin(), files.end());
  if (runs < 0) runs = (files.empty() && max_time < 0) ? 100000 : 0;
  if (max_time > 0 && runs == 0) runs = INT64_MAX;

#ifdef VECLITE_DRIVER_ASAN
  __sanitizer_set_death_callback(on_death);
#endif
  std::signal(SIGSEGV, on_signal);
  std::signal(SIGABRT, on_signal);
  std::signal(SIGFPE, on_signal);
  std::signal(SIGILL, on_signal);
#ifdef _WIN32
  SetUnhandledExceptionFilter(on_seh);
#endif

  // Watchdog for hangs.
  std::thread([timeout] {
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const int64_t s = g_start_ns.load();
      if (s && double(now_ns() - s) / 1e9 > timeout) {
        std::fprintf(stderr, "\n==standalone== timeout: an input ran longer than %.0f s\n", timeout);
        dump_current("timeout");
        std::fflush(stderr);
        std::_Exit(70);
      }
    }
  }).detach();

  std::fprintf(stderr, "==standalone== seed=%llu, %zu corpus file(s), runs=%lld, max_total_time=%g, max_len=%zu\n",
               static_cast<unsigned long long>(seed), files.size(), static_cast<long long>(runs), max_time, max_len);

  const auto t0 = Clock::now();
  std::vector<std::vector<uint8_t>> pool;
  for (const auto& f : files) {
    pool.push_back(read_file(f));
    run_one(pool.back().data(), pool.back().size());
  }
  if (!files.empty())
    std::fprintf(stderr, "==standalone== replayed %zu file(s) in %.2f s\n", files.size(),
                 std::chrono::duration<double>(Clock::now() - t0).count());

  std::mt19937_64 rng(seed);
  const auto t1 = Clock::now();
  auto last_report = t1;
  int64_t done = 0;
  std::vector<uint8_t> in;
  for (; done < runs; ++done) {
    const double el = std::chrono::duration<double>(Clock::now() - t1).count();
    if (max_time > 0 && el >= max_time) break;
    if (pool.empty() || rng() % 8 == 0) {
      in.resize(rng() % std::min<size_t>(max_len + 1, 512));
      for (auto& b : in) b = uint8_t(rng());
    } else {
      in = pool[rng() % pool.size()];
      if (in.size() > max_len) in.resize(max_len);
    }
    mutate(in, rng, max_len, pool);
    run_one(in.data(), in.size());
    // Keep a small rolling pool of generated inputs for splicing/mutation.
    if (rng() % 64 == 0) {
      if (pool.size() < files.size() + 256)
        pool.push_back(in);
      else
        pool[files.size() + rng() % 256] = in;
    }
    const auto now = Clock::now();
    if (std::chrono::duration<double>(now - last_report).count() >= 10) {
      last_report = now;
      const double t = std::chrono::duration<double>(now - t1).count();
      std::fprintf(stderr, "==standalone== #%lld  %.0f s  %.0f exec/s\n", static_cast<long long>(done + 1), t,
                   double(done + 1) / t);
    }
  }
  const double total = std::chrono::duration<double>(Clock::now() - t1).count();
  std::fprintf(stderr, "==standalone== done: %lld generated input(s) in %.1f s (%.0f exec/s), no crashes\n",
               static_cast<long long>(done), total, total > 0 ? double(done) / total : 0.0);
  return 0;
}
