#pragma once
#include "search/disk_search_policy.hpp"
#include <cstdint>

namespace alliance {

enum class RangeSearchRoute { Empty, Graph, Prefilter, LegacyExact };

inline void ValidateFilterPolicy(const DiskSearchPolicy &policy, size_t k) {
  using Mode = DiskSearchPolicy::FilterMode;
  const bool prefilter_enabled =
      policy.filter_mode == Mode::Prefilter || policy.filter_mode == Mode::Auto;
  if (prefilter_enabled &&
      ((policy.prefilter_rerank != 0 && policy.prefilter_rerank < k) ||
       (policy.filter_mode == Mode::Auto && policy.prefilter_threshold == 0))) {
    throw std::invalid_argument("prefilter requires R=0 or R>=k and a positive auto threshold");
  }
}

// Use the stored layer count to distinguish real windows from checkpoint padding.
struct LandingWindows {
  size_t bottom;
  size_t next; // Zero for a single-layer index.

  template <typename Index> static LandingWindows FromIndex(const Index &index) {
    return {index.window_size_.front(), index.wp_ ? index.window_size_[1] : 0};
  }

  bool LandsOnBottom(size_t count) const {
    if (!next)
      return count <= bottom;
    // Compare W0 / C with C / W1 exactly. Equal ratios select L1.
    using Wide = __uint128_t;
    return Wide(count) * count < Wide(bottom) * next;
  }

  // Reports use the largest inclusive count accepted by the same predicate.
  // The query path needs only the multiplication above.
  size_t InclusiveCutoff(const DiskSearchPolicy &policy) const {
    if (policy.prefilter_threshold)
      return *policy.prefilter_threshold;
    if (!next)
      return bottom;
    size_t lo = 0, hi = next;
    while (hi - lo > 1) {
      const size_t mid = lo + (hi - lo) / 2;
      if (LandsOnBottom(mid))
        lo = mid;
      else
        hi = mid;
    }
    return lo;
  }
};

// Routing only inspects range cardinality and available storage. It does not
// allocate estimator/scratch, scan vectors or invalidate query caches.
inline RangeSearchRoute ResolveRangeRoute(const DiskSearchPolicy &policy, size_t cardinality,
                                          bool reversed_range, bool ml_vectors_available,
                                          bool raw_vectors_available, LandingWindows windows) {
  using Mode = DiskSearchPolicy::FilterMode;
  if (cardinality == 0 || reversed_range)
    return RangeSearchRoute::Empty;
  const bool use_prefilter = policy.prefilter_threshold
                                 ? cardinality <= *policy.prefilter_threshold
                                 : windows.LandsOnBottom(cardinality);
  if (policy.filter_mode == Mode::Prefilter ||
      (policy.filter_mode == Mode::Auto && ml_vectors_available && use_prefilter)) {
    if (!ml_vectors_available)
      throw std::invalid_argument("prefilter requires a colocated ML vector region and IO context");
    return RangeSearchRoute::Prefilter;
  }
  if (policy.filter_mode == Mode::Legacy && raw_vectors_available && cardinality < windows.bottom)
    return RangeSearchRoute::LegacyExact;
  return RangeSearchRoute::Graph;
}

} // namespace alliance
