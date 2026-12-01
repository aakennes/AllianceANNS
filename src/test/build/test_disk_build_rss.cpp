// Deterministic checks of the real report implementation through wrapped libc
// calls: sample -> print -> trim -> sample -> newline -> reset must be preserved.
#include "index/index_disk.hpp"
#include "disk_build/memory/process.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using Index = alliance::AllianceIndexDisk<int, float>;
static void Require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
namespace {
struct Script {
  bool fail_status = false, fail_reset = false, omit_peak = false;
  size_t before_kb = 10240, peak_kb = 20480, after_kb = 4096;
  size_t reads = 0;
  char status[4][256]{};
  char reset[32]{};
  FILE *handles[4]{};
  FILE *reset_handle = nullptr;
  std::vector<std::string> events;
} script;
bool passthrough = false;

struct Capture {
  FILE *file = std::tmpfile();
  int saved = ::dup(STDERR_FILENO);
  Capture() {
    Require(file && saved >= 0, "capture stderr");
    std::fflush(stderr);
    Require(::dup2(fileno(file), STDERR_FILENO) >= 0, "redirect stderr");
  }
  std::string Read() {
    std::fflush(stderr);
    std::rewind(file);
    std::string result;
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), file))
      result += buffer;
    return result;
  }
  ~Capture() {
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::fclose(file);
  }
};
} // namespace

extern "C" FILE *__real_fopen(const char *, const char *);
extern "C" int __real_fclose(FILE *);
extern "C" int __real_malloc_trim(size_t);
extern "C" FILE *__wrap_fopen(const char *path, const char *mode) {
  if (passthrough)
    return __real_fopen(path, mode);
  if (std::strcmp(path, "/proc/self/status") == 0) {
    script.events.emplace_back("sample");
    if (script.fail_status)
      return nullptr;
    Require(script.reads < 4, "unexpected extra sampling");
    size_t slot = script.reads++;
    size_t current = slot == 0 ? script.before_kb : script.after_kb;
    if (script.omit_peak)
      std::snprintf(script.status[slot], 256, "Name: fixture\nVmRSS: %zu kB\n", current);
    else
      std::snprintf(script.status[slot], 256, "Name: fixture\nVmRSS: %zu kB\nVmHWM: %zu kB\n",
                    current, script.peak_kb);
    script.handles[slot] = ::fmemopen(script.status[slot], std::strlen(script.status[slot]), "r");
    Require(script.handles[slot], "fake status file");
    return script.handles[slot];
  }
  if (std::strcmp(path, "/proc/self/clear_refs") == 0) {
    script.events.emplace_back("reset");
    Require(std::strcmp(mode, "w") == 0, "reset must open for writing");
    if (script.fail_reset)
      return nullptr;
    script.reset_handle = ::fmemopen(script.reset, sizeof(script.reset), "w");
    Require(script.reset_handle, "fake reset file");
    return script.reset_handle;
  }
  return __real_fopen(path, mode);
}
extern "C" int __wrap_fclose(FILE *file) {
  for (FILE *&handle : script.handles)
    if (file == handle && handle) {
      script.events.emplace_back("close_sample");
      handle = nullptr;
    }
  if (file == script.reset_handle && file) {
    script.events.emplace_back("close_reset");
    script.reset_handle = nullptr;
  }
  return __real_fclose(file);
}
extern "C" int __wrap_malloc_trim(size_t pad) {
  if (passthrough)
    return __real_malloc_trim(pad);
  Require(pad == 0, "allocator trim argument");
  script.events.emplace_back("trim");
  return 1;
}

int main(int argc, char **argv) {
  try {
    const char *env = std::getenv("TEST_TMPDIR");
    std::string folder = std::string(env ? env : "/tmp") + "/alliance_rss_XXXXXX";
    Require(::mkdtemp(folder.data()), "temporary directory");
    struct Cleanup {
      std::string path;
      ~Cleanup() {
        std::filesystem::remove_all(path);
      }
    } cleanup{folder};
    Index index(4, 128, 8, 24, "l2", folder + "/graph", 2, 0, false, 64);
    std::ofstream dump;
    if (argc == 3 && std::string(argv[1]) == "--dump") {
      dump.open(argv[2]);
      Require(dump.is_open(), "open dump");
    } else
      Require(argc == 1, "usage: test_disk_build_rss [--dump FILE]");
    for (int scenario = 0; scenario < 6; ++scenario) {
      script = Script{};
      script.fail_status = scenario == 2;
      script.omit_peak = scenario == 3;
      script.fail_reset = scenario == 4;
      if (scenario == 5)
        script.after_kb = script.before_kb;
      index.build_config_.build_mem_gb_ = scenario == 1 ? 0.01 : 0;
      std::string report;
      {
        Capture capture;
        index.ReportPhaseRss("fixture", scenario == 0 ? 0 : 5ull << 20);
        report = capture.Read();
      }
      std::vector<std::string> expected = {"sample"};
      if (!script.fail_status)
        expected.emplace_back("close_sample");
      if (scenario != 2 && scenario != 3) {
        expected.insert(expected.end(), {"trim", "sample", "close_sample", "reset"});
        if (!script.fail_reset)
          expected.emplace_back("close_reset");
        Require(report.find("[RSS]") != std::string::npos && report.back() == '\n',
                "complete RSS line");
        if (!script.fail_reset)
          Require(std::string(script.reset) == "5\n", "exact peak-reset command");
        if (scenario == 1)
          Require(report.find("EXCEEDED") != std::string::npos, "over-budget report");
        if (scenario == 0)
          Require(report.find("model      -") != std::string::npos, "no model marker");
        if (scenario == 5)
          Require(report.find("trim -") == std::string::npos, "no fictitious reclaimed bytes");
        else
          Require(report.find("trim -6.0 MB -> 4.0 MB") != std::string::npos, "trim delta");
      } else
        Require(report.empty(), "missing peak must skip report, trim and reset");
      Require(script.events == expected, "RSS side-effect ordering");
      if (dump.is_open()) {
        dump << "CASE " << scenario << '\n' << report;
        for (const auto &event : script.events)
          dump << event << ' ';
        dump << '\n';
      }
    }
    // Rendering must not sample, trim or reset: controllers own those actions.
    script = Script{};
    script.fail_status = true;
    {
      Capture capture;
      alliance::disk_build::PrintMemorySample(stderr, "captured", 1ull << 20, 0,
                                              {1ull << 20, 2ull << 20});
      alliance::disk_build::PrintTrimResult(stderr, 10ull << 20, 4ull << 20);
      const auto rendered = capture.Read();
      Require(script.events.empty(), "rendering must not access process state");
      Require(rendered.find("peak/model 2.00x") != std::string::npos &&
                  rendered.find("trim -6.0 MB -> 4.0 MB") != std::string::npos,
              "render only the supplied snapshot");
    }
    script = Script{};
    alliance::disk_build::TrimReleasedMemory();
    Require(script.events == std::vector<std::string>{"trim"}, "trim must not sample or reset");
    script = Script{};
    alliance::disk_build::ResetPeakWindow();
    Require(script.events == std::vector<std::string>{"reset", "close_reset"},
            "reset must not sample or trim");
    Require(std::string(script.reset) == "5\n", "direct reset command");
    script = Script{};
    size_t current = 99, peak = 99;
    Index::ProcRss(&current, &peak);
    Require(current == 10240ull * 1024 && peak == 20480ull * 1024, "kB to bytes");
    script = Script{};
    script.fail_status = true;
    Index::ProcRss(&current, &peak);
    Require(current == 0 && peak == 0, "failed sample must clear outputs");
    Index::ProcRss(nullptr, nullptr);
    // Also check the real proc interface; reset failure remains best effort.
    passthrough = true;
    Index::ProcRss(&current, &peak);
    Require(current > 0 && peak >= current, "real proc RSS sample");
    std::cout << "PASS: six report/trim/reset scenarios and direct sampling\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
