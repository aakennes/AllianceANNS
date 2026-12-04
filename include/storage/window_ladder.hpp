#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace alliance {

// Both values are part of the on-disk metadata. Loaded indexes retain their stored windows.
enum class WindowAnchor : uint8_t { kBottom = 0, kTop = 1 };

inline auto WindowAnchorName(WindowAnchor a) -> const char * {
  return a == WindowAnchor::kTop ? "top" : "bottom";
}

struct WindowLadder {
  size_t wp;
  std::vector<size_t> window_size;
  WindowAnchor anchor;
};

/// Use the shallowest ladder whose bottom window fits the rank bound.
/// Round the bottom once, grow geometrically, and pin the last window to n.
inline WindowLadder BuildWindowLadder(size_t n, size_t o, size_t degree) {
  constexpr size_t kMaxBottomWindow = 4096;
  if (!n || o < 2)
    throw std::invalid_argument("window planning requires n > 0 and o >= 2");
  if (degree >= kMaxBottomWindow && n > kMaxBottomWindow)
    throw std::invalid_argument("degree exceeds the bottom window capacity");

  size_t base = n;
  size_t wp = 0;
  while (base > kMaxBottomWindow) {
    base = 1 + (base - 1) / o;
    ++wp;
  }

  // A large growth factor can leave too few candidates for a full neighbor list.
  base = std::min(n, std::max({base, size_t{64}, degree + 1}));
  WindowLadder ladder{wp, {}, WindowAnchor::kTop};
  for (size_t level = 0; level < wp; ++level) {
    ladder.window_size.push_back(base);
    base = base > n / o ? n : base * o;
  }
  ladder.window_size.push_back(n);
  return ladder;
}

} // namespace alliance
