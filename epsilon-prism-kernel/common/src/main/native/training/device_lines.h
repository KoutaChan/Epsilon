#pragma once

#include <type_traits>

#include "inference/tokens.h"
#include "backend/training_vectors.h"

namespace prism::PRISM_RULE::training {

// 配列の要素 at から続く T。ウェーブで一様な先頭と、lane ごとの 32 bit のバイト位置に分ける。配列は 4 GB まで。
template <class T, class E>
__device__ __forceinline__ auto* placeOf(E* array, uint32_t at) {
  using Target = std::conditional_t<std::is_const_v<E>, const T, T>;
  using Byte = std::conditional_t<std::is_const_v<E>, const char, char>;
  return reinterpret_cast<Target*>(reinterpret_cast<Byte*>(array) + at * static_cast<uint32_t>(sizeof(E)));
}
template <class T, class E>
__device__ __forceinline__ auto* placeOf(const Span<E>& span, uint32_t at, Bounds& bounds) {
  return placeOf<T>(span.data, static_cast<uint32_t>(bounds.index(at, sizeof(T) / sizeof(E), span.limit)));
}

// 行を順にたどる、ウェーブで一様な番地。行ごとの番地を先に全て作らせると SGPR に載り切らないので、1 行ずつ進める。
template <class T>
struct Lines {
  Global<T>* line;
  int stride;

  __device__ __forceinline__ Lines(T* first, int stride) : line((Global<T>*)first), stride(stride) {}

  // 行の column + offset 列目。offset は、命令に埋め込める定数。
  __device__ __forceinline__ Global<T>* at(int column, int offset = 0) const {
    const uint32_t bytes = static_cast<uint32_t>(column) * static_cast<uint32_t>(sizeof(T));
    return (Global<T>*)((Global<const char>*)line + bytes) + offset;
  }
  __device__ __forceinline__ void advance(bool more = true) {
    line += more ? stride : 0;
    keepUniform(line);
  }
};

}  // namespace prism::PRISM_RULE::training
