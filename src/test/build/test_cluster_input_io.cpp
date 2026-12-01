#include "disk_build/cluster_wow/input.hpp"
#include "disk_build/cluster_wow/scratch.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>

static void Check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
int main() {
  using namespace alliance;
  using namespace alliance::disk_build;
  namespace fs = std::filesystem;
  const auto root = fs::current_path() / std::string("cluster-input-" + std::to_string(getpid()));
  fs::create_directory(root);
  struct Cleanup {
    fs::path p;
    ~Cleanup() {
      std::error_code e;
      fs::remove_all(p, e);
    }
  } cleanup{root};
  const std::string raw = (root / "graph").string();
  constexpr size_t n = 25007, page = 4096, vb = 128, m = 8, vo = 256, so = 64, header = 8192;
  const uint32_t offsets[] = {0, n, 2 * n, 2 * n};
  std::vector<uint32_t> cids(n * 2);
  for (size_t i = 0; i < n; ++i) {
    cids[2 * i] = uint32_t(i % 2);
    cids[2 * i + 1] = uint32_t(1 - i % 2);
  }
  AioPreallocate(raw, header + n * page);
  auto write_raw = [&](bool bad) {
    AioRegionWriter writer(raw, header);
    std::vector<char> node(page, 0);
    for (uint32_t i = 0; i < n; ++i) {
      std::fill(node.begin(), node.end(), char(0x5a));
      for (size_t b = 0; b < vb; ++b)
        node[vo + b] = char((i + b) % 251);
      for (uint32_t j = 0; j < m; ++j) {
        uint32_t id = (i + j + 1) % n;
        std::memcpy(node.data() + so + 4 * j, &id, 4);
      }
      uint32_t degree = i % (m + 1);
      if (bad && i == 20000)
        degree = m + 1;
      std::memcpy(node.data() + so + 4 * m, &degree, 4);
      writer.Append(node.data(), page);
    }
    writer.Close();
  };
  write_raw(false);
  std::string temporary;
  {
    ClusterScratchDirectory scratch(raw, offsets, 3);
    SequentialClusterInputs input(scratch.InputFile(), n, vb, m, offsets, 3);
    temporary = input.Path();
    input.Distribute(raw, header, page, vo, so, cids.data(), 2);
    Check(fs::exists(temporary), "input file missing");
    Check(input.RecordBytes() == 168 && input.InputBytes() == 2 * n * 168,
          "compact geometry mismatch");
    for (size_t c = 0; c < 2; ++c) {
      auto reader = input.Reader(c);
      std::vector<char> record(input.RecordBytes());
      for (uint32_t i = 0; i < n; ++i) {
        reader->Read(record.data(), record.size());
        uint32_t rank, degree;
        std::memcpy(&rank, record.data(), 4);
        std::memcpy(&degree, record.data() + 4, 4);
        Check(rank == i && degree == i % (m + 1), "rank or degree changed");
        for (size_t b = 0; b < vb; ++b)
          Check(record[8 + b] == char((i + b) % 251), "vector changed");
        for (uint32_t j = 0; j < m; ++j) {
          uint32_t id;
          std::memcpy(&id, record.data() + 8 + vb + 4 * j, 4);
          Check(id == (j < degree ? (i + j + 1) % n : 0), "seed or padding changed");
        }
      }
    }
    Check(input.RegionBegin(2) == input.RegionEnd(2), "empty cluster not empty");
    input.ReportComplete();
    bool threw = false;
    try {
      input.Reader(0);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    Check(threw, "duplicate reader accepted");
  }
  Check(!fs::exists(temporary), "successful input not cleaned up");
  // More clusters than queue slots: tail flushing must apply backpressure,
  // drain completed requests and keep each region's independent rank order.
  {
    constexpr size_t k = 80;
    std::vector<uint32_t> offsets_many(k + 1, 0), memberships(2 * n);
    for (size_t i = 0; i < n; ++i)
      for (size_t a = 0; a < 2; ++a) {
        const auto c = uint32_t((i + a * 17) % k);
        memberships[2 * i + a] = c;
        ++offsets_many[c + 1];
      }
    for (size_t c = 0; c < k; ++c)
      offsets_many[c + 1] += offsets_many[c];
    ClusterScratchDirectory scratch(raw, offsets_many.data(), k);
    SequentialClusterInputs input(scratch.InputFile(), n, vb, m, offsets_many.data(), k);
    input.Distribute(raw, header, page, vo, so, memberships.data(), 2);
    for (size_t c = 0; c < k; ++c) {
      auto reader = input.Reader(c);
      std::vector<char> record(input.RecordBytes());
      uint32_t previous = 0;
      for (size_t j = offsets_many[c]; j < offsets_many[c + 1]; ++j) {
        reader->Read(record.data(), record.size());
        uint32_t rank = 0;
        std::memcpy(&rank, record.data(), 4);
        Check(rank < n && (j == offsets_many[c] || rank > previous), "many-cluster order changed");
        Check(memberships[2 * rank] == c || memberships[2 * rank + 1] == c,
              "many-cluster membership changed");
        Check(record[8] == char(rank % 251), "many-cluster vector changed");
        previous = rank;
      }
    }
    input.ReportComplete();
  }
  // A consumed input/spill can be reclaimed while this generation still owns
  // other files. Closing the reader first also proves unlinked open handles
  // cannot hide the bytes from allocation accounting.
  {
    ClusterScratchDirectory scratch(raw, offsets, 3);
    const auto input = scratch.InputFile(), spill = scratch.File(0), keep = scratch.File(1);
    AioPreallocate(input, 4096);
    AioPreallocate(spill, 4096);
    AioPreallocate(keep, 4096);
    scratch.Sample();
    scratch.ReleaseInput();
    scratch.ReleaseSpill(0);
    Check(!fs::exists(input) && !fs::exists(spill) && fs::exists(keep),
          "consumed scratch not released precisely");
    scratch.Sample();
    scratch.Complete();
  }
  {
    ClusterScratchDirectory scratch(raw, offsets, 3);
    const auto owned = scratch.File(0), foreign = raw + ".foreign";
    std::ofstream outside(foreign);
    outside << "retain";
    outside.close();
    fs::remove(owned);
    fs::create_symlink(foreign, owned);
    bool rejected = false;
    try {
      scratch.ReleaseSpill(0);
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    Check(rejected && fs::is_regular_file(foreign), "foreign scratch replacement not protected");
    fs::remove(owned);
    fs::remove(foreign);
    scratch.Complete();
  }
  // Fail after multiple buffer flushes: pending requests must drain before
  // request and buffer destruction, and the private temporary must be removed.
  write_raw(true);
  bool threw = false;
  try {
    ClusterScratchDirectory scratch(raw, offsets, 3);
    SequentialClusterInputs input(scratch.InputFile(), n, vb, m, offsets, 3);
    temporary = input.Path();
    input.Distribute(raw, header, page, vo, so, cids.data(), 2);
  } catch (const std::runtime_error &e) {
    threw = std::string(e.what()).find("seed degree") != std::string::npos;
  }
  Check(threw && !fs::exists(temporary), "invalid input/error cleanup failed");
  for (size_t k : {size_t(2), size_t(24), size_t(1024), size_t(32768)})
    Check(2 * k * ClusterInputChunkBytes(k, 1000000, 168) <= (32ull << 20),
          "distribution buffers exceeded cap");
  Check(ClusterInputDistributionScratch(24, 1000000, 168, page) > (32ull << 20),
        "planner omitted stream buffers");
  std::cout
      << "sequential cluster inputs: records, crossing buffers, empty cluster, cleanup and budget passed\n";
}
