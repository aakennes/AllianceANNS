#pragma once

#include <cstddef>
#include "core/types.hpp"

namespace alliance::disk_build {

// Value results shared by the index and resource-free memory planner.
struct Phase15Plan {
  size_t base_bytes;          // EstimateBaseBuildBytes(n)
  size_t avail_bytes;         // budget - base - fixed scratch (0 when unavailable)
  size_t node_bytes;          // node_disk_bytes_
  size_t batch_size;          // configured LeftStream batch size
  size_t derived_threshold;   // max_window_allowed; SIZE_MAX if all n records fit
  size_t effective_threshold; // threshold actually used (user or derived)
  layer_t wow_max;            // largest layer whose window fits (0 = none)
  size_t residency_bytes;     // record residency at the highest resident layer, including L0
  // LeftStream side storage: visited/ready state, L0 totals per resident record,
  // batch snapshots, worker search/pruning scratch and bounded extent I/O.
  size_t thread_scratch_bytes;
  double min_budget_gb_l1; // budget (GB) needed to fit even layer 1
  bool user_over_budget;   // user gave wow_threshold_ exceeding derived
  bool base_over_budget;   // BASE alone already exceeds the budget
};

struct Phase2Plan {
  size_t base_bytes;
  size_t avail_bytes;
  bool base_over_budget;
  size_t rec_bytes; // rank + layer lengths + ID-only edge spill
  size_t vec_bytes;
  size_t np; // Vamana assigns each vector to two distinct clusters
  size_t cluster_layers;
  size_t threads;
  size_t thread_scratch_bytes;
  size_t state_bytes; // CSR, input memberships and retained gather staging
  size_t cap_slots;   // measured/estimated largest cluster
  size_t prep_bytes;
  size_t pass_a_bytes;
  size_t pass_b_bytes;
  static constexpr size_t kTableSize = 5;
  size_t table_K[kTableSize];
  size_t table_residency[kTableSize];
  size_t fixed_bytes; // K-independent lower bound used to explain infeasibility
  size_t derived_K;   // smallest fitting provisional K, zero when none fits
  size_t requested_K;
  bool k_from_file;
  size_t effective_K;
  size_t residency_bytes; // maximum phase working set above base_bytes
  bool user_over_budget;
  size_t spill_bytes; // disk footprint, not RSS
};

} // namespace alliance::disk_build
