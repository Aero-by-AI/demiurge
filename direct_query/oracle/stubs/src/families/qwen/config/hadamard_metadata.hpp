#pragma once
// Oracle stub: the real key list is not in gufo_ref. It only sets
// ModelWeights::hadamard_folded, which the reference never reads.
#include <array>
#include <string_view>

namespace gufo::models::qwen {
inline constexpr std::array<std::string_view, 0> kHadamardMetadataKeys{};
}
