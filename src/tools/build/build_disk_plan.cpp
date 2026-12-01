#include "build/build_disk_options.hpp"
#include "build/build_disk_config.hpp"
#include "build/disk/build_inputs.hpp"
#include "io/float_vector_input.hpp"
#include "storage/disk_metadata.hpp"
#include "disk_build/memory/budget.hpp"
#include "build/disk_build_geometry.hpp"
#include "storage/window_ladder.hpp"
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace benchmark {
namespace {

using alliance::storage::BoundedBinaryInput;

struct Geometry {
  size_t n{}, dim{}, degree{}, wp{}, node_bytes{}, completed{};
  alliance::WindowAnchor anchor{alliance::WindowAnchor::kBottom};
  bool left_stream{false}, left_complete{false};
  size_t left_batch{256}, left_max{0};
  std::vector<size_t> windows;
};

auto ReadCheckpointGeometry(const DiskBuildOptions &options) -> Geometry {
  const auto metadata = alliance::storage::ReadDiskMetadata<int>(
      options.checkpoint_meta, alliance::storage::MetadataReadMode::Inspect);
  Geometry g;
  g.n = metadata.count;
  g.dim = metadata.vec_d;
  g.degree = metadata.degree;
  g.wp = metadata.wp;
  g.node_bytes = metadata.node_bytes;
  g.completed = metadata.completed_layer;
  g.anchor = metadata.anchor;
  g.left_stream = metadata.left_stream;
  g.left_complete = metadata.left_complete;
  g.left_batch = metadata.left_batch;
  g.left_max = metadata.left_max;
  g.windows = metadata.windows;
  if (!g.left_stream)
    throw std::runtime_error(
        "non-LeftStream checkpoint cannot be resumed by this builder; use its frozen original binary");
  if (!g.left_complete)
    throw std::runtime_error("incomplete left_stream checkpoint: restart from base vectors");
  if (g.n == 0 || g.n > metadata.max_elements || g.dim == 0 ||
      g.dim > std::numeric_limits<size_t>::max() / sizeof(float) || metadata.order < 2 ||
      g.wp >= static_cast<size_t>(std::numeric_limits<alliance::layer_t>::max()) ||
      g.windows.size() < g.wp + 1 || g.windows.size() > g.wp + 2)
    throw std::runtime_error("Invalid checkpoint geometry");
  if (g.windows.front() == 0 || !std::is_sorted(g.windows.begin(), g.windows.end()))
    throw std::runtime_error("Invalid checkpoint window ladder");
  const auto storage =
      alliance::disk_build::PlanNodeStorage(g.wp, g.degree, g.dim * sizeof(float), g.node_bytes);
  if (metadata.record_bytes != storage.record_bytes)
    throw std::runtime_error("Invalid checkpoint record size");
  BoundedBinaryInput graph(options.graph_file);
  graph.Skip(alliance::kDiskPageSize);
  graph.Skip(g.n, g.node_bytes);
  return g;
}
} // namespace

int ReportDiskBuildMemory(const DiskBuildOptions &options) {
  if (options.space != "l2" && options.space != "ip")
    throw std::runtime_error("unsupported space type " + options.space);
  const auto anchor = alliance::ParseWindowAnchor(options.win_anchor);
  const size_t enum_thresh = options.enum_thresh > 0 ? options.enum_thresh : 2048;
  Geometry g;
  if (options.resume) {
    g = ReadCheckpointGeometry(options);
    if (g.anchor != anchor)
      throw std::runtime_error("--win_anchor " + options.win_anchor +
                               " disagrees with the checkpoint's " +
                               alliance::WindowAnchorName(g.anchor) +
                               " anchor; pass the original --win_anchor or rebuild.");
    std::cout << "Resumed: N=" << g.n << " last_completed_layer=" << g.completed
              << " -> starting at layer " << g.completed + 1 << " (report only)\n";
  } else {
    const auto base = disk_build::ReadBuildInputShape(options);
    g.n = base.count;
    g.dim = base.dim;
    g.degree = options.m;
    const auto ladder = alliance::BuildWindowLadder(g.n, options.o, options.wp, enum_thresh,
                                                    g.degree, anchor, !options.wp_explicit);
    g.wp = ladder.wp;
    g.windows = ladder.window_size;
    const auto storage = alliance::disk_build::PlanNodeStorage(
        g.wp, g.degree, g.dim * sizeof(float), options.node_page_bytes);
    g.node_bytes = storage.page_bytes;
    std::cout << "Base vectors: N=" << g.n << " D=" << g.dim << " (report only)\n";
  }
  alliance::disk_build::MemoryPlanner<int, float> plan(g.windows);
  plan.vec_d_ = g.dim;
  plan.M_ = g.degree;
  plan.wp_ = g.wp;
  plan.node_disk_bytes_ = g.node_bytes;
  alliance::disk_build::BuildConfig checkpoint;
  checkpoint.left_stream_build_ = g.left_stream;
  checkpoint.left_stream_batch_ = g.left_batch;
  static_cast<alliance::disk_build::BuildConfig &>(plan) =
      ResolveBuildConfig(options, options.resume ? &checkpoint : nullptr);
  plan.left_stream_locked_max_ = g.left_complete ? g.left_max : SIZE_MAX;
  if (!options.ClusterCentroids().empty() && !options.ClusterIds().empty()) {
    const auto centroids = alliance::ReadFloatVectorFileShape(options.ClusterCentroids(), "fvecs");
    if (centroids.dim != g.dim)
      throw std::runtime_error("cluster centroids dim differs from index dim");
    const auto ids = alliance::ReadFloatVectorFileShape(
        options.ClusterIds(), "fvecs"); // ivecs use the same 4-byte record shape
    if (ids.count < g.n)
      throw std::runtime_error("cluster cids file has fewer entries than the index");
    if (ids.dim != 2)
      throw std::runtime_error("Vamana cluster cids must have exactly two IDs per node");
    plan.cluster_K_file_ = centroids.count;
    std::cout << "Cluster input for report: K=" << centroids.count << " n=" << g.n << "\n";
  }
  plan.ReportBuildMemoryBudget(g.n);
  return 0;
}
} // namespace benchmark
