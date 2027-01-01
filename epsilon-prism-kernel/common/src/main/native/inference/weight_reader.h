// 重みのバイト列を、決まった順に 1 つずつ読む。
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "inference/tokens.h"

namespace prism {

// 配列は、どれも kAlignment バイトの境界から始まる。host は届いたバイト列、device はその写しを置く場所で、返す領域は device の側。host が null なら、
// 読まずに大きさだけを数える。
class WeightReader {
 public:
  static constexpr size_t kAlignment = 256;

  WeightReader(const void* host, const void* device)
      : host_(static_cast<const uint8_t*>(host)), device_(static_cast<const uint8_t*>(device)) {}

  // BF16 の行列。
  Span<const uint16_t> matrix(size_t elements) {
    return next<uint16_t>(elements, [](uint16_t bits) { return (bits & 0x7f80u) != 0x7f80u; });
  }
  Span<const float> vector(size_t elements) {
    return next<float>(elements, [](float value) { return std::isfinite(value); });
  }
  Span<const uint8_t> codes(size_t elements) {
    return next<uint8_t>(elements, [](uint8_t) { return true; });
  }

  // 次の配列の始まり（バイト）。
  size_t position() const { return at_; }

 private:
  template <class T, class Valid>
  Span<const T> next(size_t elements, Valid valid) {
    if (host_ != nullptr) {
      const T* values = reinterpret_cast<const T*>(host_ + at_);
      for (size_t i = 0; i < elements; ++i) {
        if (!valid(values[i])) throw std::invalid_argument("the weights contain a value that is not finite");
      }
    }
    const T* start = device_ == nullptr ? nullptr : reinterpret_cast<const T*>(device_ + at_);
    at_ = (at_ + elements * sizeof(T) + kAlignment - 1) / kAlignment * kAlignment;
    return {start, elements};
  }

  const uint8_t* host_;
  const uint8_t* device_;
  size_t at_ = 0;
};

}  // namespace prism
