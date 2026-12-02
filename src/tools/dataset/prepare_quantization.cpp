#include "search/search_disk_checkpoint.hpp"

#include <cstdlib>
#include <iostream>
#include <system_error>

namespace fs = std::filesystem;
namespace {

constexpr char usage[] =
    "Usage: alliance_prepare_quantization GRAPH META {l2|ip} {1|2|3|4|8} "
    "CENTROIDS.fvecs CIDS.ivecs OUTPUT.bin";

// Stage on the output filesystem so publication is atomic and never replaces a checkpoint.
struct StagingDirectory {
  fs::path path;
  explicit StagingDirectory(const fs::path &output) {
    auto pattern = (output.parent_path() / ".alliance-quant-XXXXXX").string();
    if (!::mkdtemp(pattern.data()))
      throw std::system_error(errno, std::generic_category(), "create checkpoint staging directory");
    path = pattern;
  }
  ~StagingDirectory() {
    std::error_code ec;
    fs::remove(path / "checkpoint", ec);
    fs::remove(path, ec);
  }
};

uint64_t WriteCheckpoint(const fs::path &path, const benchmark::CheckpointIndex &index) {
  const uint64_t nodes = index.curvec_num_, code_bytes = index.quant_vecs_.size(),
                 factor_count = index.factors_.size();
  const double scale = index.rabitq_config_.t_const;
  const uint64_t fingerprint = benchmark::QuantizationFingerprint(index);
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path, std::ios::binary);
  auto write = [&](const void *data, size_t size) {
    out.write(static_cast<const char *>(data), size);
  };
  write(&nodes, sizeof(nodes));
  write(&code_bytes, sizeof(code_bytes));
  write(&factor_count, sizeof(factor_count));
  write(&scale, sizeof(scale));
  write(&fingerprint, sizeof(fingerprint));
  write(index.quant_vecs_.data(), code_bytes);
  write(index.factors_.data(), factor_count * sizeof(float));
  out.close();
  return fingerprint;
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout << usage << '\n';
    return 0;
  }
  if (argc != 8) {
    std::cerr << usage << '\n';
    return 2;
  }
  try {
    benchmark::DiskSearchConfig options;
    options.space = argv[3];
    const std::string bits = argv[4];
    if ((options.space != "ip" && options.space != "l2") ||
        bits.size() != 1 || bits.find_first_not_of("12348") != std::string::npos)
      throw std::invalid_argument(usage);
    options.rabitq_bits = bits[0] - '0';
    options.rabitq_centroids = argv[5];
    options.rabitq_cids = argv[6];
    const fs::path output = argv[7];
    if (fs::exists(output))
      throw std::runtime_error("checkpoint already exists: " + output.string());
    StagingDirectory staging(output);
    options.quant_checkpoint = (staging.path / "checkpoint").string();
    uint64_t fingerprint;
    {
      benchmark::CheckpointIndex index(argv[1], argv[2], options.space);
      index.RequantizeRaBitQ(options.rabitq_centroids, options.rabitq_cids,
                            options.space, options.rabitq_bits);
      fingerprint = WriteCheckpoint(options.quant_checkpoint, index);
    }
    benchmark::CheckpointIndex reader(argv[1], argv[2], options.space);
    if (benchmark::LoadSearchCheckpoint(reader, options) != fingerprint)
      throw std::runtime_error("checkpoint readback fingerprint mismatch");
    fs::create_hard_link(options.quant_checkpoint, output);
    std::cout << "fingerprint=" << fingerprint << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
