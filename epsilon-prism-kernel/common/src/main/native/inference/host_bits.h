// 推論の計画を組む時に使う、64 ビットの集合の演算。
#pragma once

#include <cstdint>

namespace prism::host {

constexpr int bitCount(uint64_t bits) {
  int count = 0;
  for (; bits != 0; bits &= bits - 1) ++count;
  return count;
}

// 0 の時は 64 を返す。
constexpr int leadingZeros(uint64_t bits) {
  int zeros = 64;
  for (; bits != 0; bits >>= 1) --zeros;
  return zeros;
}

constexpr int trailingZeros(uint64_t bits) { return bitCount((bits & (0 - bits)) - 1); }

static_assert(bitCount(0) == 0 && bitCount(0x8000000000000001ull) == 2);
static_assert(leadingZeros(0) == 64 && leadingZeros(1ull << 63) == 0);
static_assert(trailingZeros(1ull << 63) == 63 && trailingZeros(0x18) == 3);

}  // namespace prism::host
