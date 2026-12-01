#pragma once

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace benchmark {

// finalize_build.py takes the same lock. Keep the lock file itself in place:
// unlinking it would let another process lock a different inode at the same path.
class BuildArtifactLock {
public:
  explicit BuildArtifactLock(const std::string& graph_path) {
    // A graph/ancestor symlink could otherwise give the same graph two lock
    // names. Match the finalizer's explicit-path policy before opening a lock.
    std::filesystem::path current;
    const auto absolute = std::filesystem::absolute(graph_path);
    for (const auto& component : absolute) {
      current /= component;
      std::error_code error;
      const auto status = std::filesystem::symlink_status(current, error);
      if (std::filesystem::is_symlink(status))
        throw std::runtime_error("symbolic links are not accepted for build artifacts: " + current.string());
      if (error && error != std::errc::no_such_file_or_directory)
        throw std::runtime_error("cannot inspect build artifact path: " + current.string());
      if (error && current != absolute)
        throw std::runtime_error("build artifact parent does not exist: " + current.string());
    }
    const std::string path = graph_path + ".build.lock";
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0644);
    if (fd_ < 0) throw std::runtime_error("cannot open build artifact lock: " + path);
    struct stat info{};
    if (::fstat(fd_, &info) != 0 || !S_ISREG(info.st_mode) || info.st_nlink != 1 ||
        ::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
      ::close(fd_); fd_ = -1;
      throw std::runtime_error("build artifacts are locked or lock is not a private regular file: " + path);
    }
    const std::string marker = graph_path + ".build.finalized.json";
    if (::lstat(marker.c_str(), &info) == 0 || errno != ENOENT) {
      ::close(fd_); fd_ = -1;
      throw std::runtime_error("build resume window is closed: " + marker + "; use a new graph path");
    }
  }
  ~BuildArtifactLock() { if (fd_ >= 0) ::close(fd_); }
  BuildArtifactLock(const BuildArtifactLock&) = delete;
  BuildArtifactLock& operator=(const BuildArtifactLock&) = delete;

private:
  int fd_{-1};
};

}  // namespace benchmark
