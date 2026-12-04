#pragma once

#include "storage/window_ladder.hpp"

namespace alliance::test {

// Tiny storage fixtures exercise several layers and the optional trailing
// window in historical bottom-anchored metadata.
inline WindowLadder BottomWindows(size_t n, size_t o, size_t wp, size_t base = 2048) {
  WindowLadder result{wp, {base}, WindowAnchor::kBottom};
  while (result.window_size.size() <= wp)
    result.window_size.push_back(result.window_size.back() * o);
  if (result.window_size.back() >= n)
    result.window_size.push_back(result.window_size.back() * o);
  return result;
}

inline WindowLadder TopWindows(size_t n, size_t o, size_t wp, size_t degree) {
  size_t base = n;
  for (size_t i = 0; i < wp; ++i)
    base = 1 + (base - 1) / o;
  base = std::min(n, std::max({base, degree + 1, size_t{64}}));
  WindowLadder result{wp, {}, WindowAnchor::kTop};
  for (size_t i = 0; i < wp; ++i) {
    result.window_size.push_back(base);
    base = std::min(n, base * o);
  }
  result.window_size.push_back(n);
  return result;
}

} // namespace alliance::test
