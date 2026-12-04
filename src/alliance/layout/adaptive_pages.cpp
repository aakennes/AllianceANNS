#include "search/adaptive_pages.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace alliance {
namespace {
constexpr uint32_t missing = std::numeric_limits<uint32_t>::max();

void Require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
std::string Prefix(const std::string &dir, size_t group) {
  return dir + "/" + std::to_string(group);
}
} // namespace

// Page numbers refer to one immutable local graph. A replaced or relocated
// graph needs its own export even if the page geometry happens to match.
std::string AdaptivePages::Identity(const std::string &graph) {
  struct stat st{};
  Require(stat(graph.c_str(), &st) == 0, "cannot identify page source");
  std::ostringstream out;
  out << "AlliancePages1 " << st.st_dev << ' ' << st.st_ino << ' ' << st.st_size << ' '
      << st.st_mtim.tv_sec << ' ' << st.st_mtim.tv_nsec;
  return out.str();
}

uint64_t AdaptivePages::Checksum(size_t block, const char *data, size_t bytes) {
  uint64_t hash = 14695981039346656037ULL;
  for (size_t i = 0; i < bytes; ++i)
    hash = (hash ^ static_cast<unsigned char>(data[i])) * 1099511628211ULL;
  return hash ^ block;
}

size_t AdaptivePages::MetadataBytes() const {
  size_t bytes = levels_.capacity() * sizeof(Level) + histogram_.capacity() * sizeof(size_t) +
                 free_.capacity() * sizeof(uint32_t);
  for (const auto &level : levels_)
    bytes += (level.rank.capacity() + level.slots.capacity()) * sizeof(uint32_t) +
             level.hashes.capacity() * sizeof(uint64_t);
  return bytes;
}

std::string AdaptivePages::Counts() const {
  std::ostringstream out;
  for (size_t i = 0; i < levels_.size(); ++i)
    out << (i ? "," : "") << levels_[i].used;
  return out.str();
}

void AdaptivePages::Prepare(const std::string &directory, const std::string &graph, size_t bytes,
                            size_t budget, const std::vector<std::vector<int32_t>> &blocks,
                            const std::vector<size_t> &owners, const std::string &landing) {
  *this = AdaptivePages{};
  directory_ = directory;
  page_bytes_ = bytes;
  std::ifstream manifest(directory + "/manifest");
  std::string identity;
  size_t width = 0, groups = 0;
  std::getline(manifest, identity);
  Require(identity == Identity(graph) && (manifest >> width >> groups) && bytes && width == bytes &&
              groups == blocks.size() && groups,
          "missing or mismatched ranked page manifest");
  levels_.resize(groups);
  histogram_.assign(groups, 0);
  size_t available = 0;
  for (size_t i = 0; i < groups; ++i) {
    auto &l = levels_[i];
    Require(!blocks[i].empty(), "empty block map");
    auto bounds = std::minmax_element(blocks[i].begin(), blocks[i].end());
    l.first = *bounds.first;
    Require(l.first >= 0, "invalid page range");
    const size_t span = size_t(*bounds.second) - l.first + 1;
    const auto prefix = Prefix(directory, i);
    size_t count = 0;
    Require((manifest >> count) && count && count <= span &&
                std::filesystem::file_size(prefix + ".pages") == count * bytes,
            "invalid ranked page count");
    const size_t used = MetadataBytes();
    Require(used <= budget && span <= (budget - used) / sizeof(uint32_t) &&
                count <= (budget - used - span * sizeof(uint32_t)) /
                             (sizeof(uint32_t) + sizeof(uint64_t)),
            "static page map exceeds budget");
    l.rank.assign(span, missing);
    l.slots.resize(count);
    l.hashes.resize(count);
    std::ifstream ids(prefix + ".ids"), hashes(prefix + ".checksums");
    for (size_t r = 0; r < count; ++r) {
      int32_t block, expected;
      Require((ids >> block) && (hashes >> expected >> l.hashes[r]) && expected == block &&
                  block >= l.first && block <= *bounds.second && l.rank[block - l.first] == missing,
              "invalid ranked page map");
      l.rank[block - l.first] = r;
      // The map ID is verified above. Remove it from the stored checksum for payload validation.
      l.hashes[r] ^= uint64_t(block);
    }
    Require((ids >> std::ws).eof() && (hashes >> std::ws).eof(), "extra page map records");
    available += count;
  }
  Require((manifest >> std::ws).eof(), "extra page groups");
  // Reserve a free-slot ID for every payload page. Shrinking levels return
  // slots before growing levels read their suffix, so there is no second pool.
  Require(budget > MetadataBytes(), "static page maps exhaust budget");
  capacity_ = std::min(available, (budget - MetadataBytes()) / (bytes + sizeof(uint32_t)));
  Require(capacity_ && capacity_ < missing, "invalid resident page capacity");
  free_.resize(capacity_);
  std::iota(free_.rbegin(), free_.rend(), 0);
  Require(MetadataBytes() + PayloadBytes() <= budget, "static pages exceed budget");
  pool_.reset(new char[PayloadBytes()]);
  std::vector<size_t> weights(groups, 1);
  if (!landing.empty()) {
    std::fill(weights.begin(), weights.end(), 0);
    std::ifstream in(landing, std::ios::binary);
    uint64_t n = 0;
    Require(in.read(reinterpret_cast<char *>(&n), sizeof(n)) && n == owners.size(),
            "invalid landing histogram");
    uint64_t total = 0;
    for (size_t owner : owners) {
      uint64_t value = 0;
      Require(in.read(reinterpret_cast<char *>(&value), sizeof(value)) &&
                  value <= UINT64_MAX - total,
              "invalid landing count");
      if (value)
        weights.at(owner) += value;
      total += value;
    }
    Require(in.peek() == EOF, "extra landing counts");
  }
  Resize(Quotas(weights));
}

const char *AdaptivePages::Find(size_t level, int32_t block) const {
  const auto &l = levels_.at(level);
  if (block < l.first || size_t(block - l.first) >= l.rank.size())
    return nullptr;
  const auto r = l.rank[block - l.first];
  return r < l.used ? pool_.get() + size_t(l.slots[r]) * page_bytes_ : nullptr;
}

size_t AdaptivePages::Refresh() {
  if (std::none_of(histogram_.begin(), histogram_.end(), [](size_t n) { return n != 0; }))
    return 0;
  return Resize(Quotas(histogram_));
}

size_t AdaptivePages::Resize(const std::vector<size_t> &quota) {
  for (size_t i = 0; i < levels_.size(); ++i) {
    auto &l = levels_[i];
    while (l.used > quota[i])
      free_.push_back(l.slots[--l.used]);
  }
  size_t reads = 0;
  for (size_t i = 0; i < levels_.size(); ++i) {
    auto &l = levels_[i];
    if (l.used >= quota[i])
      continue;
    std::ifstream in(Prefix(directory_, i) + ".pages", std::ios::binary);
    in.seekg(l.used * page_bytes_);
    while (l.used < quota[i]) {
      Require(!free_.empty(), "page quota exceeds capacity");
      auto slot = free_.back();
      free_.pop_back();
      char *dst = pool_.get() + size_t(slot) * page_bytes_;
      Require(in.read(dst, page_bytes_) && Checksum(0, dst, page_bytes_) == l.hashes[l.used],
              "ranked page read or checksum failure");
      l.slots[l.used++] = slot;
      ++reads;
    }
  }
  return reads;
}

// Allocate whole pages by largest remainder, redistributing saturated levels.
std::vector<size_t> AdaptivePages::Quotas(const std::vector<size_t> &weights) const {
  std::vector<size_t> result(levels_.size());
  size_t remaining = capacity_;
  while (remaining) {
    size_t total = 0;
    std::vector<size_t> available;
    for (size_t i = 0; i < levels_.size(); ++i) {
      if (result[i] < levels_[i].slots.size()) {
        available.push_back(i);
        total += weights[i];
      }
    }
    if (available.empty())
      break;
    const size_t denominator = total ? total : available.size();
    const size_t pool = remaining;
    std::vector<size_t> remainder(levels_.size());
    bool capped = false;
    for (size_t i : available) {
      const __uint128_t share = static_cast<__uint128_t>(pool) * (total ? weights[i] : 1);
      const size_t whole = share / denominator;
      const size_t take = std::min(whole, levels_[i].slots.size() - result[i]);
      capped |= take < whole;
      result[i] += take;
      remaining -= take;
      remainder[i] = share % denominator;
    }
    if (capped)
      continue;
    std::stable_sort(available.begin(), available.end(),
                     [&](size_t a, size_t b) { return remainder[a] > remainder[b]; });
    for (size_t i : available) {
      if (!remaining)
        break;
      if (result[i] < levels_[i].slots.size()) {
        ++result[i];
        --remaining;
      }
    }
  }
  return result;
}

} // namespace alliance
