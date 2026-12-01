#pragma once
#include "index/index_disk.hpp"
#include "shuffle/layout.hpp"
#include <numeric>

namespace identity_fixture {
// A predictable physical order for tests of the reader, independent of the packer.
inline void ExportIdentity(alliance::AllianceIndexDisk<int, float> &idx,
                           const alliance::LayoutExportConfig &cfg) {
  std::vector<alliance::LevelShuffleResult> orders;
  for (auto range : alliance::GenerateLevelRanges(idx.cur_max_layer_, cfg.level_config)) {
    alliance::LevelShuffleResult level{};
    level.range = range;
    level.order.resize(idx.curvec_num_);
    std::iota(level.order.begin(), level.order.end(), alliance::tableint(0));
    orders.push_back(std::move(level));
  }
  alliance::ExportMultiLevelLayout(&idx, cfg, orders);
}
} // namespace identity_fixture
