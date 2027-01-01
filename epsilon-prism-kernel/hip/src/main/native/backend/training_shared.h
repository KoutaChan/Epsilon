#pragma once

#include "backend/device.h"

#define PRISM_TRAINING_SHARED(Type, name)                             \
  static_assert(sizeof(Type) <= ::prism::device::kStaticSharedBytes); \
  __shared__ Type name

namespace prism {

// 共有メモリの表に FP32 の値を足すワークグループの、受け持つ項目の数。
constexpr int kSharedSumSpan = 128;

// 重みの勾配の積和で、次に使う値を、いまの積和の途中で共有メモリに置く。
constexpr bool kStoresBetweenProducts = false;

template <class T, class Kernel>
inline size_t trainingSharedBytes(Kernel) {
  return 0;
}

}  // namespace prism
