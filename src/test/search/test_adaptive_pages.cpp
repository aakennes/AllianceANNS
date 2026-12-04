#include "search/adaptive_pages.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace {
using alliance::AdaptivePages;
namespace fs = std::filesystem;
void Check(bool ok) {
  if (!ok)
    throw std::runtime_error("ranked page invariant failed");
}
template <class F> void Reject(F fn) {
  try {
    fn();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error("invalid page cache accepted");
}
} // namespace

int main() {
  const auto dir = fs::temp_directory_path() / ("alliance-pages-" + std::to_string(getpid()));
  Check(fs::create_directory(dir));
  const auto graph = dir / "graph";
  std::ofstream(graph) << "source";
  std::ofstream(dir / "manifest") << AdaptivePages::Identity(graph) << "\n4096 2\n3\n3\n";
  std::vector<std::vector<int32_t>> blocks{{0, 1, 2}, {3, 4, 5}};
  for (size_t i = 0; i < 2; ++i) {
    const auto prefix = (dir / std::to_string(i)).string();
    std::ofstream ids(prefix + ".ids"), checks(prefix + ".checksums"), pages(prefix + ".pages");
    for (int id : blocks[i]) {
      std::string bytes(4096, char(10 + id));
      pages << bytes;
      ids << id << '\n';
      checks << id << ' ' << AdaptivePages::Checksum(id, bytes.data(), bytes.size()) << '\n';
    }
  }
  AdaptivePages cache;
  auto load = [&](size_t budget, std::string landing = "") {
    cache.Prepare(dir, graph, 4096, budget, blocks, {1, 0}, landing);
  };
  constexpr size_t budget = 13500;
  load(budget);
  Check(cache.Counts() == "2,1" && cache.PayloadBytes() + cache.MetadataBytes() <= budget);
  Check(!cache.Find(0, 2) && !cache.Find(1, 2) && cache.Refresh() == 0);
  cache.Record(1);
  Check(cache.Refresh() == 2 && cache.Counts() == "0,3" && *cache.Find(1, 5) == 15);
  Check(!cache.Find(0, 0) && cache.Refresh() == 0);
  cache.Record(0);
  Check(cache.Refresh() == 2 && cache.Counts() == "2,1" && *cache.Find(0, 1) == 11);
  const uint64_t counts[] = {2, 1, 0};
  std::ofstream(dir / "landing", std::ios::binary)
      .write(reinterpret_cast<const char *>(counts), sizeof counts);
  load(budget, dir / "landing");
  Check(cache.Counts() == "0,3");
  load(22000, dir / "landing");
  Check(cache.Counts() == "2,3");
  Reject([&] { load(4096); });
  std::ofstream(dir / "0.pages", std::ios::in | std::ios::binary).put('x');
  Reject([&] { load(budget); });
  std::ofstream(graph, std::ios::app) << "changed";
  Reject([&] { load(budget, dir / "landing"); });
  fs::remove_all(dir);
}
