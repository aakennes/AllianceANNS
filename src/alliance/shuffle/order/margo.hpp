#pragma once
#include "shuffle/shuffle.hpp"
namespace alliance::shuffle_detail {
void OrderMargo(AllianceIndexDisk<int, float> &index, const MargoParams &params, size_t stride,
                LevelShuffleResult &level);
}
