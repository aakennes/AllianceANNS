#pragma once

#include "build/disk/build_inputs.hpp"
#include "index/index_disk.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace benchmark::disk_build {

using DiskIndex = alliance::AllianceIndexDisk<int, float>;

// Partition arrays are borrowed by the index through upper-stage teardown.
// Declaration order ensures the index is destroyed before its borrowed inputs.
struct PreparedDiskBuild {
  PreparedDiskBuild() = default;
  PreparedDiskBuild(PreparedDiskBuild &&) = default;
  PreparedDiskBuild &operator=(PreparedDiskBuild &&) = delete;

  std::unique_ptr<float[]> cluster_centroids;
  std::unique_ptr<uint32_t[]> cluster_ids;
  std::unique_ptr<DiskIndex> index;
  size_t start_layer{1};
};

// Inspect persisted progress before opening any writable artifact or lock.
void ValidateResumeCheckpoint(const DiskBuildOptions &options);

PreparedDiskBuild PrepareDiskIndex(const DiskBuildOptions &options, const BuildInputShape &input);

void SaveBuildArtifacts(DiskIndex &index, const DiskBuildOptions &options);

} // namespace benchmark::disk_build
