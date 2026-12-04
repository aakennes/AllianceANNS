#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace alliance {

// Each level owns a prefix of its ranked pages. Only the batch coordinator
// changes prefixes. Workers read immutable slots during traversal.
class AdaptivePages {
  struct Level {
    int32_t first{};
    std::vector<uint32_t> rank, slots;
    std::vector<uint64_t> hashes;
    size_t used{};
  };
  std::vector<Level> levels_;
  std::vector<size_t> histogram_;
  std::vector<uint32_t> free_;
  std::unique_ptr<char[]> pool_;
  std::string directory_;
  size_t page_bytes_{}, capacity_{};
  std::vector<size_t> Quotas(const std::vector<size_t> &weights) const;
  size_t Resize(const std::vector<size_t> &quotas);

public:
  static std::string Identity(const std::string &graph);
  static uint64_t Checksum(size_t block, const char *data, size_t bytes);
  void Prepare(const std::string &directory, const std::string &graph, size_t bytes, size_t budget,
               const std::vector<std::vector<int32_t>> &blocks, const std::vector<size_t> &owners,
               const std::string &landing);
  bool Enabled() const {
    return !levels_.empty();
  }
  const char *Find(size_t level, int32_t block) const;
  void Record(size_t level) {
    ++histogram_.at(level);
  }
  size_t Refresh();
  size_t MetadataBytes() const;
  size_t PayloadBytes() const {
    return capacity_ * page_bytes_;
  }
  std::string Counts() const;
};
} // namespace alliance
