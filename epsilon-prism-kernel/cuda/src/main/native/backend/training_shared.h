#pragma once

#include "backend/runtime.h"

#define PRISM_TRAINING_SHARED(Type, name) auto& name = ::prism::trainingShared<Type>()

namespace prism {

// 共有メモリの表に FP32 の値を足すワークグループの、受け持つ項目の数。FP32 の加算は、同じ値に足すスレッドの数だけやり直すので、少なくする。
constexpr int kSharedSumSpan = 32;

// 重みの勾配の積和で、次に使う値を、いまの積和の途中で共有メモリに置く。積和の回路は、ほかの命令と並んで進む。
constexpr bool kStoresBetweenProducts = true;

// 48 KiB を超える領域は起動時に確保する。
template <class T>
__device__ __forceinline__ T& trainingShared() {
  static_assert(alignof(T) <= 16);
  extern __shared__ __align__(16) unsigned char storage[];
  return *reinterpret_cast<T*>(storage);
}

template <class T, class Kernel>
inline size_t trainingSharedBytes(Kernel kernel) {
  PRISM_GPU(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(T)));
  return sizeof(T);
}

}  // namespace prism
