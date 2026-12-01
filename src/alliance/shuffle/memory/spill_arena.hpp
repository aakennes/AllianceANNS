// Each MARGO group owns file-backed PMR storage. Mapped segments keep live
// allocations at stable addresses and let Linux reclaim pages under memory.max.
#pragma once

#include <boost/interprocess/managed_external_buffer.hpp>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <linux/magic.h>
#include <map>
#include <memory>
#include <memory_resource>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace spill {
constexpr size_t MiB = 1ULL << 20;
using Buffer = boost::interprocess::managed_external_buffer;

class Segment {
  void *address_ = MAP_FAILED;
  size_t bytes_;
  std::unique_ptr<Buffer> buffer_;

public:
  Segment(const std::filesystem::path &dir, size_t bytes) : bytes_(bytes) {
    std::string name = (dir / "group-heap-XXXXXX").string();
    int fd = mkstemp(name.data());
    if (fd < 0)
      throw std::system_error(errno, std::generic_category(), "create group scratch");
    // The mapping holds the inode until munmap, including on process exit.
    int error = unlink(name.c_str()) < 0 ? errno : 0;
    if (!error) {
      do {
        error = posix_fallocate(fd, 0, bytes);
      } while (error == EINTR);
    }
    if (!error) {
      address_ = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (address_ == MAP_FAILED)
        error = errno;
    }
    close(fd);
    if (error)
      throw std::system_error(error, std::generic_category(),
                              "reserve/map " + std::to_string(bytes) + " bytes of SSD scratch");
    try {
      buffer_ = std::make_unique<Buffer>(boost::interprocess::create_only, address_, bytes);
    } catch (...) {
      munmap(address_, bytes_);
      throw;
    }
  }
  ~Segment() {
    buffer_.reset();
    munmap(address_, bytes_);
  }
  uintptr_t start() const {
    return reinterpret_cast<uintptr_t>(address_);
  }
  Buffer &buffer() {
    return *buffer_;
  }
};

// The arena grows one mapped segment at a time. The packing pool shares these
// segments across its small allocations.
class FileArena final : public std::pmr::memory_resource {
  std::filesystem::path dir_;
  std::map<uintptr_t, std::unique_ptr<Segment>> segments_;
  Segment *recent_ = nullptr;
  size_t bytes_ = 0;
  size_t next_ = 2 * MiB;

  void *do_allocate(size_t bytes, size_t alignment) override {
    auto take = [&](Segment &seg) {
      return seg.buffer().allocate_aligned(bytes, alignment, std::nothrow);
    };
    if (recent_)
      if (void *p = take(*recent_))
        return p;
    for (auto &item : segments_) {
      auto &seg = *item.second;
      if (&seg == recent_ || seg.buffer().get_free_memory() < bytes)
        continue;
      if (void *p = take(seg)) {
        recent_ = &seg;
        return p;
      }
    }
    size_t size = std::max(next_, (bytes + alignment + 2 * MiB - 1) / MiB * MiB);
    // Reserve disk space before mapping. Writing to an unallocated page on a
    // full filesystem can raise SIGBUS.
    if (std::filesystem::space(dir_).available < size + 16 * MiB)
      throw std::runtime_error("SSD group scratch needs another " + std::to_string(size) +
                               " bytes; already reserved " + std::to_string(bytes_));
    auto seg = std::make_unique<Segment>(dir_, size);
    void *p = take(*seg);
    if (!p)
      throw std::bad_alloc();
    recent_ = seg.get();
    auto address = seg->start();
    segments_.emplace(address, std::move(seg));
    bytes_ += size;
    next_ = std::min<size_t>(next_ * 2, 64 * MiB);
    return p;
  }
  void do_deallocate(void *p, size_t, size_t) override {
    auto it = segments_.upper_bound(reinterpret_cast<uintptr_t>(p));
    std::prev(it)->second->buffer().deallocate(p);
  }
  bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override {
    return this == &other;
  }

public:
  explicit FileArena(std::filesystem::path dir) : dir_(std::move(dir)) {
    struct statfs info{};
    if (statfs(dir_.c_str(), &info))
      throw std::system_error(errno, std::generic_category(), "inspect group scratch filesystem");
    if (info.f_type == TMPFS_MAGIC || info.f_type == RAMFS_MAGIC)
      throw std::runtime_error("group scratch requires a disk-backed filesystem");
  }
  size_t reserved_bytes() const {
    return bytes_;
  }
};

} // namespace spill
