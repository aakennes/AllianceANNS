#pragma once

#include <memory>

namespace alliance::disk_build {

struct ClusterBuildState;

// Transient build ownership. Search-only indexes do not allocate this state.
// Reset releases scratch memory, never checkpoint or spill files.
template <typename att_t, typename vec_t> class BuildState {
public:
  BuildState();
  ~BuildState();
  BuildState(const BuildState &) = delete;
  BuildState &operator=(const BuildState &) = delete;
  void Reset() noexcept;
  std::unique_ptr<ClusterBuildState> cluster;
};

// One invocation owns its workspace on success, failure and early return.
// Persistent files remain available for resume.
template <typename att_t, typename vec_t> class BuildSession {
public:
  explicit BuildSession(BuildState<att_t, vec_t> &state) : state_(state) {
    state_.Reset();
  }
  ~BuildSession() {
    state_.Reset();
  }
  BuildSession(const BuildSession &) = delete;
  BuildSession &operator=(const BuildSession &) = delete;

private:
  BuildState<att_t, vec_t> &state_;
};

} // namespace alliance::disk_build
