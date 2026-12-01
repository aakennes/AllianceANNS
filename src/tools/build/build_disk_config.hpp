#pragma once

#include "build/build_disk_options.hpp"
#include "build/disk_build_config.hpp"
#include <algorithm>
#include <stdexcept>

namespace benchmark {

// Used by both the executable build and its non-mutating memory report.
// Resume retains LeftStream batch geometry; retired resident algorithms cannot
// be continued by this builder. Other persisted progress is not configuration.
inline auto ResolveBuildConfig(const DiskBuildOptions &options,
                               const alliance::disk_build::BuildConfig *checkpoint = nullptr)
    -> alliance::disk_build::BuildConfig {
  if (options.resume && !checkpoint)
    throw std::invalid_argument("resume build configuration requires checkpoint policy");
  auto config = checkpoint ? *checkpoint : alliance::disk_build::BuildConfig{};
  if (options.resident_builder != "left_stream")
    throw std::runtime_error(
        "resident builder is retired or unknown; only left_stream is supported");
  if (options.resume && !config.left_stream_build_)
    throw std::runtime_error(
        "non-LeftStream checkpoint cannot be resumed by this builder; use its frozen original binary");
  if (options.cluster_builder != "wow" || options.cluster_partition != "vamana")
    throw std::runtime_error("retired cluster policy; only ClusterWoW/Vamana is supported");
  config.left_stream_build_ = true;
  if (!options.resume)
    config.left_stream_batch_ = options.resident_batch;
  config.merge_build_threads_ = options.threads;
  config.wow_threshold_ = options.wow_thresh;
  config.wow_efc_ = options.wow_efc;
  config.build_mem_gb_ = options.build_mem_gb;
  config.cluster_wow_efc_ = options.cluster_wow_efc;
  config.cluster_wow_passes_ = options.cluster_wow_passes;
  config.cluster_K_ = options.cluster_K;
  return config;
}

} // namespace benchmark
