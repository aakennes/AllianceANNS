#include "build/build_disk_options.hpp"
#include "build/build_disk_artifacts.hpp"
#include "build/disk/build_inputs.hpp"
#include "build/disk/prepared_index.hpp"
#include "disk_build/stages/execute.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace benchmark {

int RunDiskBuild(const DiskBuildOptions &options) {
  options.Print();
  alliance::ParseWindowAnchor(options.win_anchor);
  if (options.rabitq_bits != 1 && options.rabitq_bits != 2 && options.rabitq_bits != 3 &&
      options.rabitq_bits != 4 && options.rabitq_bits != 8)
    throw std::runtime_error("--rabitq_bits must be 1, 2, 3, 4, or 8 (got " +
                             std::to_string(options.rabitq_bits) + ")");
  if (options.build_mem_report)
    return ReportDiskBuildMemory(options);

  // Validate source geometry or persisted progress before opening outputs. A
  // resume must not read base inputs, which may no longer be available.
  disk_build::BuildInputShape input;
  if (options.resume) {
    disk_build::ValidateResumeCheckpoint(options);
  } else {
    input = disk_build::ReadBuildInputShape(options);
  }

  BuildArtifactLock artifact_lock(options.graph_file);
  auto prepared = disk_build::PrepareDiskIndex(options, input);

  // Only graph construction is timed here; population and final export retain
  // their existing boundaries outside this interval.
  const auto start = std::chrono::high_resolution_clock::now();
  alliance::disk_build::ExecuteBuild(
      *prepared.index, {options.threads, prepared.start_layer, options.checkpoint_meta});
  const auto end = std::chrono::high_resolution_clock::now();
  std::cout << "ExecuteBuild done in " << std::chrono::duration<double>(end - start).count()
            << " seconds\n";

  disk_build::SaveBuildArtifacts(*prepared.index, options);
  return 0;
}

} // namespace benchmark
