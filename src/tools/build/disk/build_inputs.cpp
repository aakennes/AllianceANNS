#include "build/disk/build_inputs.hpp"
#include "io/float_vector_input.hpp"
#include "storage/disk_metadata.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace benchmark::disk_build {
namespace {

bool UsesSerialAttributes(const DiskBuildOptions &options) {
  return options.baseatt.empty() || options.baseatt == "serial";
}

size_t ValidateAttributeCount(const alliance::storage::BoundedBinaryInput &input, size_t required) {
  const size_t bytes = input.Remaining();
  if (bytes % sizeof(int) != 0 || bytes / sizeof(int) < required)
    throw std::runtime_error("Invalid or short baseatt file: need at least " +
                             std::to_string(required) + " int32 attributes");
  return bytes / sizeof(int);
}

} // namespace

BuildInputShape ReadBuildInputShape(const DiskBuildOptions &options) {
  {
    std::ifstream probe(options.basevec, std::ios::binary);
    if (!probe)
      throw std::runtime_error("Cannot open basevec file: " + options.basevec);
  }
  const auto vectors = alliance::ReadFloatVectorFileShape(options.basevec, options.basevec_format);
  const size_t count =
      options.n_limit > 0 ? std::min(vectors.count, options.n_limit) : vectors.count;
  if (count == 0)
    throw std::runtime_error("Empty basevec file");
  if (!UsesSerialAttributes(options)) {
    alliance::storage::BoundedBinaryInput attributes(options.baseatt);
    ValidateAttributeCount(attributes, count);
  }
  return {count, vectors.dim};
}

std::vector<int> LoadBuildAttributes(const DiskBuildOptions &options, size_t count) {
  std::vector<int> attributes;
  if (UsesSerialAttributes(options)) {
    attributes.resize(count);
    std::iota(attributes.begin(), attributes.end(), 0);
  } else {
    alliance::storage::BoundedBinaryInput input(options.baseatt);
    const size_t available = ValidateAttributeCount(input, count);
    input.ReadVector(attributes, available, true);
    std::cout << "Loaded att_vec: " << options.baseatt << ", size: " << available << '\n';
  }
  return attributes;
}

} // namespace benchmark::disk_build
