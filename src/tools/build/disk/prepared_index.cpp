#include "build/disk/prepared_index.hpp"
#include "build/build_disk_config.hpp"
#include "common/bench_utils.hpp"
#include "disk_build/stages/execute.hpp"
#include "storage/disk_metadata.hpp"
#include <iostream>
#include <stdexcept>

namespace benchmark::disk_build {
namespace {

std::unique_ptr<DiskIndex> CreateFreshIndex(const DiskBuildOptions &options,
                                            const BuildInputShape &input) {
  std::cout << "Base vectors: N=" << input.count << " D=" << input.dim
            << " (streaming from disk)\n";
  // Attribute validation/loading must finish before the constructor opens graph
  // output. A prefix build accepts a full-length attribute file as before.
  const auto attributes = LoadBuildAttributes(options, input.count);
  const size_t enum_threshold = options.enum_thresh > 0 ? options.enum_thresh : 2048;
  const auto anchor = alliance::ParseWindowAnchor(options.win_anchor);
  auto index = std::make_unique<DiskIndex>(
      input.count, input.dim, options.m, options.efc, options.space, options.graph_file, options.o,
      options.wp, !options.wp_explicit, enum_threshold, options.node_page_bytes, anchor);
  index->build_config_ = ResolveBuildConfig(options);

  if (!options.centroids.empty() && !options.cids.empty()) {
    index->curvec_num_ = input.count;
    index->InitRaBitQ(options.centroids, options.cids, options.space, options.rabitq_bits);
  }
  // Population writes initial graph records and optional persistent search
  // codes. Graph construction starts later in ExecuteBuild.
  index->PopulateElements(options.basevec, attributes.data(), input.count, options.basevec_format);
  std::cout << "PopulateElements done (streaming).\n";
  return index;
}

std::unique_ptr<DiskIndex> LoadCheckpointIndex(const DiskBuildOptions &options) {
  auto index =
      std::make_unique<DiskIndex>(options.graph_file, options.checkpoint_meta, options.space);
  index->enum_threshold_ = options.enum_thresh > 0 ? options.enum_thresh : 2048;
  // Reapply tuning while retaining persisted LeftStream geometry. The ladder
  // and anchor describe already-written layers and cannot change on resume.
  index->build_config_ = ResolveBuildConfig(options, &index->build_config_);
  const auto anchor = alliance::ParseWindowAnchor(options.win_anchor);
  if (index->win_anchor_ != anchor)
    throw std::runtime_error(
        "--win_anchor " + options.win_anchor + " disagrees with the checkpoint's " +
        alliance::WindowAnchorName(index->win_anchor_) + " anchor; layers 0.." +
        std::to_string(index->last_completed_layer_) +
        " were built against that ladder. Pass the original --win_anchor or rebuild.");
  return index;
}

void LoadExternalPartition(PreparedDiskBuild &prepared, const DiskBuildOptions &options) {
  if (options.ClusterCentroids().empty() && options.ClusterIds().empty())
    return;
  if (options.ClusterCentroids().empty() || options.ClusterIds().empty())
    throw std::runtime_error("external cluster inputs must be paired");

  auto &index = *prepared.index;
  size_t centroid_dim, centroid_count;
  prepared.cluster_centroids.reset(
      benchmark::fvecs_read(options.ClusterCentroids(), centroid_dim, centroid_count));
  if (centroid_dim != index.vec_d_)
    throw std::runtime_error("cluster centroids dim " + std::to_string(centroid_dim) +
                             " != index dim " + std::to_string(index.vec_d_));

  size_t membership_dim, membership_count;
  std::unique_ptr<int[]> memberships(
      ::ivecs_read(options.ClusterIds(), membership_dim, membership_count));
  if (membership_count < index.curvec_num_)
    throw std::runtime_error("cluster cids file has " + std::to_string(membership_count) +
                             " entries, need " + std::to_string(index.curvec_num_));
  constexpr size_t memberships_per_node = 2;
  if (membership_dim != memberships_per_node)
    throw std::runtime_error("Vamana cluster cids must have exactly two IDs per node");

  prepared.cluster_ids = std::make_unique<uint32_t[]>(index.curvec_num_ * memberships_per_node);
  for (size_t i = 0; i < index.curvec_num_; ++i) {
    for (size_t slot = 0; slot < memberships_per_node; ++slot) {
      const size_t position = i * memberships_per_node + slot;
      prepared.cluster_ids[position] = static_cast<uint32_t>(memberships[position]);
    }
  }
  memberships.reset();
  index.cluster_centroids_ext_ = prepared.cluster_centroids.get();
  index.cluster_ids_ext_ = prepared.cluster_ids.get();
  index.cluster_K_file_ = centroid_count;
  std::cerr << "Loaded cluster data for upper stage: K=" << centroid_count
            << ", n=" << index.curvec_num_ << '\n';
}

} // namespace

void ValidateResumeCheckpoint(const DiskBuildOptions &options) {
  const auto progress = alliance::storage::ReadDiskMetadata<int>(
      options.checkpoint_meta, alliance::storage::MetadataReadMode::Inspect);
  if (!progress.left_stream)
    throw std::runtime_error(
        "non-LeftStream checkpoint cannot be resumed by this builder; use its frozen original binary");
  if (!progress.left_complete)
    throw std::runtime_error("incomplete left_stream checkpoint: restart from base vectors");
}

PreparedDiskBuild PrepareDiskIndex(const DiskBuildOptions &options, const BuildInputShape &input) {
  PreparedDiskBuild prepared;
  if (options.resume) {
    prepared.index = LoadCheckpointIndex(options);
    prepared.start_layer = alliance::disk_build::ResumeStartLayer(
        alliance::disk_build::CaptureBuildProgress(*prepared.index),
        prepared.index->build_config_.left_stream_build_);
    std::cout << "Resumed: N=" << prepared.index->curvec_num_
              << " last_completed_layer=" << prepared.index->last_completed_layer_
              << " -> starting at layer " << prepared.start_layer << '\n';
  } else {
    prepared.index = CreateFreshIndex(options, input);
  }
  LoadExternalPartition(prepared, options);
  return prepared;
}

void SaveBuildArtifacts(DiskIndex &index, const DiskBuildOptions &options) {
  if (options.rawvec_export) {
    index.vec_file_path_ = options.vec_file;
    index.WriteVecFileFromDisk();
  } else {
    // Preserve existing files, but advertise no raw-vector capability. A
    // shuffled layout provides its own exact-vector region independently.
    index.vec_file_path_.clear();
    index.vec_file_available_ = false;
  }
  index.Save(options.meta_file);
  std::cout << "Index saved: graph=" << options.graph_file << " meta=" << options.meta_file
            << " vec_file=" << index.vec_file_path_ << '\n';
}

} // namespace benchmark::disk_build
