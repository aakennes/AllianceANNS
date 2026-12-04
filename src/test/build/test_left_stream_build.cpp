// Check persisted LeftStream records and actual kernel IO coverage, independent
// of the graph's internal counters. Cases cross batches, wraps and short tails.
#include "../support/window_fixture.hpp"
#include "index/index_disk.hpp"
#include "disk_build/stages/execute.hpp"
#include "support/disk_build_test_peer.hpp"
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <set>
#include <unistd.h>

using Index = alliance::AllianceIndexDisk<int, float>;
namespace fs = std::filesystem;
namespace probe {
static bool active = false, invalid = false, fail_next_write = false;
static size_t header = 0, page = 0;
static std::vector<size_t> reads, writes;
} // namespace probe
extern "C" int __real_io_submit(io_context_t, long, iocb **);
extern "C" int __wrap_io_submit(io_context_t ctx, long count, iocb **requests) {
  if (probe::fail_next_write && count > 0 && requests[0]->aio_lio_opcode == IO_CMD_PWRITE) {
    probe::fail_next_write = false;
    return -EIO;
  }
  const int accepted = __real_io_submit(ctx, count, requests);
  if (!probe::active)
    return accepted;
  for (int k = 0; k < accepted; ++k) {
    const auto &cb = *requests[k];
    const auto offset = static_cast<size_t>(cb.u.c.offset);
    const auto bytes = static_cast<size_t>(cb.u.c.nbytes);
    const bool read = cb.aio_lio_opcode == IO_CMD_PREAD;
    if ((!read && cb.aio_lio_opcode != IO_CMD_PWRITE) || offset < probe::header ||
        (offset - probe::header) % probe::page || !bytes || bytes % probe::page) {
      probe::invalid = true;
      continue;
    }
    auto &coverage = read ? probe::reads : probe::writes;
    const size_t first = (offset - probe::header) / probe::page;
    const size_t nodes = bytes / probe::page;
    if (first > coverage.size() || nodes > coverage.size() - first) {
      probe::invalid = true;
      continue;
    }
    for (size_t i = first; i < first + nodes; ++i)
      ++coverage[i];
  }
  return accepted;
}
static void Check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
struct Scratch {
  fs::path path;
  Scratch() {
    const char *base = std::getenv("TEST_TMPDIR");
    auto pattern = ((base ? fs::path(base) : fs::current_path()) / "left-stream-XXXXXX").string();
    std::vector<char> bytes(pattern.begin(), pattern.end());
    bytes.push_back(0);
    Check(mkdtemp(bytes.data()) != nullptr, "mkdtemp failed");
    path = bytes.data();
  }
  ~Scratch() {
    std::error_code error;
    fs::remove_all(path, error);
  }
};
static std::vector<char> ReadFile(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  Check(bool(file), "open fixture");
  return {std::istreambuf_iterator<char>(file), {}};
}
static void FixtureData(size_t n, size_t d, std::vector<float> &base, std::vector<int> &attrs) {
  base.resize(n * d);
  attrs.resize(n);
  for (size_t i = 0; i < n; ++i) {
    attrs[i] = static_cast<int>(n - 1 - i); // Nonidentity input/attribute order.
    for (size_t j = 0; j < d; ++j)
      base[i * d + j] = std::sin(float(i * 19 + j * 31) * .023f);
  }
}
static void CheckRecords(Index &index, const std::vector<float> &base,
                         const std::vector<int> &attrs, alliance::layer_t maximum) {
  const size_t n = index.curvec_num_, d = index.vec_d_;
  std::ifstream file(index.graph_file_->path(), std::ios::binary);
  std::vector<char> row(index.node_disk_bytes_);
  for (size_t rank = 0; rank < n; ++rank) {
    const auto id = index.sorted_ids_[rank];
    const auto label = index.labels_[id];
    Check(label < n && index.atts_[id] == attrs[label], "label/attribute alignment changed");
    file.seekg(index.graph_file_->node_offset(rank));
    file.read(row.data(), row.size());
    Check(bool(file), "truncated graph record");
    Check(!std::memcmp(row.data() + index.VecOffsetInRecord(), base.data() + label * d,
                       d * sizeof(float)),
          "persisted vector changed");
    for (alliance::layer_t layer = 0; layer <= static_cast<alliance::layer_t>(index.wp_); ++layer) {
      const char *data = row.data() + index.EdgeOffsetInRecord(layer);
      alliance::tableint degree = 0;
      std::memcpy(&degree, data + index.M_ * sizeof(alliance::tableint), sizeof(degree));
      if (layer > maximum) {
        Check(degree == 0, "resident builder changed an upper layer");
        continue;
      }
      Check(degree == std::min(index.M_, n - 1), "persisted degree is incomplete");
      std::set<alliance::tableint> seen;
      for (size_t edge = 0; edge < degree; ++edge) {
        alliance::tableint target = 0;
        std::memcpy(&target, data + edge * sizeof(target), sizeof(target));
        Check(target < n && target != id && seen.insert(target).second,
              "invalid/self/duplicate neighbor");
        const size_t target_rank = index.position_by_id_[target];
        const size_t delta = rank > target_rank ? rank - target_rank : target_rank - rank;
        Check(delta <= index.window_size_[layer] / 2, "edge escaped its rank window");
      }
      for (size_t byte = 0; byte < index.EdgeDistBytes(); ++byte)
        Check(data[index.EdgeIdBytes() + byte] == 0,
              "resident distance persisted in ID-only graph");
    }
  }
}
static void RunBoundary(const fs::path &root, size_t n, size_t batch, alliance::layer_t maximum,
                        int threads, const std::string &metric) {
  constexpr size_t d = 16, m = 8;
  const auto name = std::to_string(n) + "_" + std::to_string(batch) + "_" + metric;
  const auto graph = (root / name).string(), meta = graph + ".meta";
  std::vector<float> base;
  std::vector<int> attrs;
  FixtureData(n, d, base, attrs);
  Index index(n, d, m, 24, metric, graph, 2, alliance::test::BottomWindows(n, 2, 2, 32));
  Check(index.build_config_.left_stream_build_, "fresh build did not default to LeftStream");
  index.build_config_.left_stream_batch_ = batch;
  index.build_config_.merge_build_threads_ = threads;
  index.PopulateElements(base.data(), attrs.data(), n);
  index.graph_file_->Sync();
  Check(!index.left_stream_complete_, "fresh input is marked complete");
  probe::header = index.header_bytes_;
  probe::page = index.node_disk_bytes_;
  probe::reads.assign(n, 0);
  probe::writes.assign(n, 0);
  probe::invalid = false;
  probe::active = true;
  const auto completed_before = index.last_completed_layer_;
  try {
    index.BuildLeftStreamLayers(maximum, n);
  } catch (...) {
    probe::active = false;
    throw;
  }
  probe::active = false;
  Check(index.last_completed_layer_ == completed_before,
        "direct resident API advanced the stage cursor");
  Check(!probe::invalid, "resident IO violated record geometry");
  Check(std::all_of(probe::reads.begin(), probe::reads.end(),
                    [](size_t value) { return value == 1; }),
        "resident records were not read exactly once");
  Check(std::all_of(probe::writes.begin(), probe::writes.end(),
                    [](size_t value) { return value == 1; }),
        "resident records were not written exactly once");
  Check(index.left_stream_complete_ && index.left_stream_max_ == size_t(maximum) &&
            index.id_only_start_layer_ == 0,
        "successful resident phase did not commit ID-only state");
  Check(fs::file_size(graph) == index.header_bytes_ + n * index.node_disk_bytes_,
        "graph length changed");
  CheckRecords(index, base, attrs, maximum);
  index.Save(meta);
  Index loaded(graph, meta, metric);
  Check(loaded.build_config_.left_stream_build_ && loaded.left_stream_complete_ &&
            loaded.left_stream_max_ == size_t(maximum) && loaded.id_only_start_layer_ == 0,
        "resident completion metadata roundtrip failed");
  CheckRecords(loaded, base, attrs, maximum);
  std::cout << "LEFT_STREAM_BOUNDARY_PASS n=" << n << " batch=" << batch << " top=" << maximum
            << " threads=" << threads << " metric=" << metric << " records_read=" << n
            << " records_written=" << n << '\n';
}
static void Lifecycle(const fs::path &root) {
  constexpr size_t n = 73, d = 128;
  std::vector<float> base;
  std::vector<int> attrs;
  FixtureData(n, d, base, attrs);
  const auto graph = (root / "lifecycle").string(), meta = graph + ".meta";
  Index index(n, d, 8, 24, "l2", graph, 2, alliance::test::BottomWindows(n, 2, 2, 32));
  index.build_config_.wow_threshold_ = 128;
  index.build_config_.left_stream_batch_ = 17;
  // Search compatibility needs the same real quantization setup as production.
  // Two fixture centers and exact nearest-center assignments stay in input-ID order.
  const auto centers = (root / "lifecycle_centers.fvecs").string();
  const auto cids = (root / "lifecycle_cids.ivecs").string();
  {
    std::ofstream out(centers, std::ios::binary);
    const uint32_t dimension = d;
    for (size_t id : {size_t(0), n / 2}) {
      out.write(reinterpret_cast<const char *>(&dimension), sizeof(dimension));
      out.write(reinterpret_cast<const char *>(base.data() + id * d), d * sizeof(float));
    }
    Check(bool(out), "write quantization centers");
  }
  {
    std::ofstream out(cids, std::ios::binary);
    const uint32_t dimension = 1;
    for (size_t id = 0; id < n; ++id) {
      double first = 0, second = 0;
      for (size_t j = 0; j < d; ++j) {
        const double a = double(base[id * d + j]) - base[j];
        const double b = double(base[id * d + j]) - base[(n / 2) * d + j];
        first += a * a;
        second += b * b;
      }
      const uint32_t cid = second < first ? 1 : 0;
      out.write(reinterpret_cast<const char *>(&dimension), sizeof(dimension));
      out.write(reinterpret_cast<const char *>(&cid), sizeof(cid));
    }
    Check(bool(out), "write quantization assignments");
  }
  index.curvec_num_ = n;
  index.InitRaBitQ(centers, cids, "l2", 1);
  index.PopulateElements(base.data(), attrs.data(), n);
  alliance::disk_build::BuildInvocation request{1, 1, meta};
  alliance::disk_build::ExecuteBuild(index, request);
  Check(index.last_completed_layer_ == 2 && index.left_stream_complete_,
        "lifecycle progress not committed");
  Index loaded(graph, meta, "l2");
  const auto before = ReadFile(graph);
  request.start_layer = alliance::disk_build::ResumeStartLayer(
      alliance::disk_build::CaptureBuildProgress(loaded), true);
  Check(request.start_layer == 3, "resume skipped wrong layers");
  alliance::disk_build::ExecuteBuild(loaded, request);
  Check(ReadFile(graph) == before, "resume rewrote a completed resident graph");

  const auto expected =
      loaded.searchKNN(base.data(), n, 5, alliance::attr_range<int>{0, int(n - 1)});
  Check(expected.size() == 5, "complete graph is not searchable");

  // A legacy complete graph remains loadable, but cannot be relabeled and built.
  loaded.build_config_.left_stream_build_ = false;
  loaded.Save(meta);
  Index legacy(graph, meta, "l2");
  Check(!legacy.build_config_.left_stream_build_, "legacy metadata was relabeled as LeftStream");
  Check(legacy.searchKNN(base.data(), n, 5, alliance::attr_range<int>{0, int(n - 1)}) == expected,
        "legacy metadata changed completed-graph search");
  const auto legacy_meta = ReadFile(meta);
  const int old_threads = legacy.build_config_.merge_build_threads_;
  request.threads = 3;
  bool refused = false;
  try {
    alliance::disk_build::ExecuteBuild(legacy, request);
  } catch (const std::runtime_error &error) {
    refused = std::string(error.what()).find("retired") != std::string::npos;
  }
  Check(refused && !legacy.build_config_.left_stream_build_ &&
            legacy.build_config_.merge_build_threads_ == old_threads &&
            !alliance::DiskBuildTestPeer::HasWorkspace(legacy),
        "legacy build rejection mutated session state");
  Check(ReadFile(graph) == before && ReadFile(meta) == legacy_meta,
        "legacy build rejection mutated files");
  legacy.Save((root / "legacy_roundtrip.meta").string());
  Check(ReadFile(root / "legacy_roundtrip.meta") == legacy_meta, "legacy Load/Save changed format");
  refused = false;
  try {
    alliance::disk_build::ResumeStartLayer({0, false, 0}, true);
  } catch (const std::runtime_error &) {
    refused = true;
  }
  Check(refused, "incomplete resident checkpoint accepted");
  refused = false;
  try {
    alliance::disk_build::ResumeStartLayer({2, true, 2}, false);
  } catch (const std::runtime_error &) {
    refused = true;
  }
  Check(refused, "legacy resident checkpoint accepted for resume");
  std::cout << "LEFT_STREAM_LIFECYCLE_PASS completion_resume_legacy_read_only\n";
}
// Inject an actual kernel write failure, then a later partition-input failure.
// In both cases the durable checkpoint must describe only completed work.
static void FailureCheckpoints(const fs::path &root) {
  constexpr size_t n = 192, d = 16;
  std::vector<float> base;
  std::vector<int> attrs;
  FixtureData(n, d, base, attrs);
  const auto graph = (root / "failed_stage").string();
  const auto meta = graph + ".meta";
  // Index owns a large fixed lock array; heap ownership keeps this multi-load
  // lifecycle test within the normal process stack limit.
  auto fresh = [&] {
    auto index = std::make_unique<Index>(n, d, 8, 24, "l2", graph, 2,
                                         alliance::test::BottomWindows(n, 2, 3, 32));
    index->build_config_.wow_threshold_ = 64;
    index->build_config_.left_stream_batch_ = 17;
    index->PopulateElements(base.data(), attrs.data(), n);
    return index;
  };
  auto index = fresh();
  const auto original_progress = index->last_completed_layer_;
  alliance::disk_build::BuildInvocation request{1, 1, meta};
  probe::fail_next_write = true;
  bool failed = false;
  try {
    alliance::disk_build::ExecuteBuild(*index, request);
  } catch (const std::runtime_error &error) {
    failed = std::string(error.what()).find("io_submit failed") != std::string::npos;
  }
  Check(failed && !probe::fail_next_write, "write failure was not injected");
  Check(!index->left_stream_complete_ && index->last_completed_layer_ == original_progress,
        "failed resident executor published completion");
  index.reset();
  {
    auto incomplete = std::make_unique<Index>(graph, meta, "l2");
    Check(!incomplete->left_stream_complete_ &&
              incomplete->last_completed_layer_ == original_progress,
          "failed resident checkpoint published completion");
    bool refused = false;
    try {
      alliance::disk_build::ResumeStartLayer(
          alliance::disk_build::CaptureBuildProgress(*incomplete), true);
    } catch (const std::runtime_error &) {
      refused = true;
    }
    Check(refused, "failed resident checkpoint became resumable");
  }

  // Restart from base with a new index/order table, after all old graph owners
  // have closed. Invalid memberships then fail after resident completion and
  // must leave that resumable checkpoint intact.
  index = fresh();
  std::vector<float> centers(2 * d, 0.0f);
  std::vector<uint32_t> memberships(n * 2, 0);
  index->cluster_centroids_ext_ = centers.data();
  index->cluster_ids_ext_ = memberships.data();
  index->cluster_K_file_ = 2;
  failed = false;
  try {
    alliance::disk_build::ExecuteBuild(*index, request);
  } catch (const std::invalid_argument &error) {
    failed = std::string(error.what()) == "invalid nearest-two membership";
  }
  Check(failed && index->left_stream_complete_ && index->left_stream_max_ < index->wp_,
        "upper failure did not preserve resident completion");
  Check(index->last_completed_layer_ == index->left_stream_max_ && !index->ClusterScratch(),
        "upper failure advanced progress or retained scratch");
  index.reset();
  auto resumed = std::make_unique<Index>(graph, meta, "l2");
  Check(resumed->left_stream_complete_ &&
            resumed->last_completed_layer_ == resumed->left_stream_max_,
        "upper failure overwrote resident checkpoint");
  const auto resident_graph = ReadFile(graph);
  for (size_t i = 0; i < n; ++i)
    memberships[2 * i + 1] = 1;
  resumed->cluster_centroids_ext_ = centers.data();
  resumed->cluster_ids_ext_ = memberships.data();
  resumed->cluster_K_file_ = 2;
  request.start_layer = alliance::disk_build::ResumeStartLayer(
      alliance::disk_build::CaptureBuildProgress(*resumed), true);
  alliance::disk_build::ExecuteBuild(*resumed, request);
  Check(resumed->last_completed_layer_ == resumed->wp_, "upper retry did not commit completion");
  const auto finished_graph = ReadFile(graph);
  for (size_t rank = 0; rank < n; ++rank) {
    for (alliance::layer_t layer = 0;
         layer <= static_cast<alliance::layer_t>(resumed->left_stream_max_); ++layer) {
      const size_t offset =
          resumed->graph_file_->node_offset(rank) + resumed->EdgeOffsetInRecord(layer);
      Check(!std::memcmp(resident_graph.data() + offset, finished_graph.data() + offset,
                         resumed->EdgeBytes()),
            "upper retry changed resident records");
    }
  }
  resumed.reset();
  auto complete = std::make_unique<Index>(graph, meta, "l2");
  Check(complete->last_completed_layer_ == complete->wp_, "upper checkpoint did not roundtrip");
  std::cout << "LEFT_STREAM_FAILURE_CHECKPOINT_PASS resident_io_upper_validation_resume\n";
}
int main() {
  try {
    Scratch scratch;
    RunBoundary(scratch.path, 1, 17, 0, 1, "l2");
    RunBoundary(scratch.path, 7, 17, 1, 1, "l2");
    RunBoundary(scratch.path, 32, 16, 1, 1, "l2");
    RunBoundary(scratch.path, 277, 17, 2, 1, "l2");
    RunBoundary(scratch.path, 513, 64, 2, 2, "ip");
    Lifecycle(scratch.path);
    FailureCheckpoints(scratch.path);
    std::cout << "LEFT_STREAM_BUILD_PASS boundary_cases=5\n";
    return 0;
  } catch (const std::exception &error) {
    probe::active = false;
    probe::fail_next_write = false;
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
