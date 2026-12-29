#pragma once
// Oracle stub: the mRoPE layout type named in reference.hpp. Text runs always
// pass a null layout, so Position is never called.
#include <array>
#include <cstdint>

namespace gufo::models::qwen::vision {
struct RopeLayout {
  std::array<std::uint32_t, 3> Position(std::uint32_t physical) const {
    return {physical, physical, physical};
  }
};
}  // namespace gufo::models::qwen::vision
