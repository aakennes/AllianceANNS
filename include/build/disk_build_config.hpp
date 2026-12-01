#pragma once

#include <cstddef>

namespace alliance::disk_build {

// Build policy only. Geometry/progress remain on the index; BuildState owns scratch.
struct BuildConfig {
  int merge_build_threads_{1};
  double build_mem_gb_{0.0};
  // Persisted provenance: new builds use LeftStream; legacy loads may be false.
  bool left_stream_build_{true};
  size_t left_stream_batch_{256};
  size_t wow_threshold_{0};
  size_t wow_efc_{64};
  size_t cluster_wow_efc_{256};
  size_t cluster_wow_passes_{1};
  size_t cluster_K_{0}; // zero lets Vamana choose K against the whole-process budget
  // Measured maximum/average membership count, never a reassignment capacity cap.
  float cluster_balance_{1.15f};
};

} // namespace alliance::disk_build
