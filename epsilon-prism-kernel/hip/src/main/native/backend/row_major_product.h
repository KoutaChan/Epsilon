#pragma once

#include "backend/device.h"

namespace prism::row_major_product {

// 重み [rows, stride] の行 row の、K の向きの 16 要素（タイル積和の B のフラグメント）。
__device__ __forceinline__ bf16x16 weightFragment(const uint16_t* __restrict__ weight, size_t limit, int stride,
                                                  int row, int k0, Bounds& bounds) {
  return fragment(weight + bounds.index(static_cast<size_t>(row) * stride + k0, 16, limit));
}

// 重みは 1 ステップ先、共有メモリの入力は使った直後に次の分を読む。
template <int kColumns, int K, int Rows, int Stride>
__device__ __forceinline__ void multiply(f32x8 (&acc)[Rows / 16][kColumns], const uint16_t (&a)[Rows][Stride],
                                         const uint16_t* __restrict__ weight, size_t weightLimit, int ldw, int k0,
                                         const int (&out)[kColumns], Bounds& bounds) {
  static_assert(Stride % 64 != 0, "the rows of the tile must be padded");
  const int column = threadIdx.x % 16;
  constexpr int kRowTiles = Rows / 16;
  constexpr int kSteps = K / 16;
  bf16x16 b[2][kColumns];
  bf16x16 fragments[kRowTiles];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    b[0][j] = weightFragment(weight, weightLimit, ldw, out[j], k0, bounds);
  }
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    fragments[m] = fragment(&a[m * 16 + column][0]);
  }
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    if (k + 1 < kSteps) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        b[(k + 1) % 2][j] = weightFragment(weight, weightLimit, ldw, out[j], k0 + (k + 1) * 16, bounds);
      }
    }
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        acc[m][j] = mma(fragments[m], b[k % 2][j], acc[m][j]);
      }
      if (k + 1 < kSteps) {
        fragments[m] = fragment(&a[m * 16 + column][(k + 1) * 16]);
      }
      device::scheduleLoads();
    }
  }
}

// ゲートの積は 12 ステップずつ先読みする。末尾では最後の重みを繰り返し、余分な積は取らない。
template <int K>
__device__ __forceinline__ f32x8 gate(const uint16_t (*input)[K + 8], const uint16_t* weight, size_t limit, int unit,
                                      Bounds& bounds) {
  constexpr int kGateDepth = 12;
  const int lanes = threadIdx.x % 16;

  constexpr int kSteps = K / 16;
  static_assert(kGateDepth > 0 && kSteps % kGateDepth == 0, "the ring covers the K steps in rounds of kGateDepth");
  bf16x16 b[kGateDepth];
#pragma unroll
  for (int d = 0; d < kGateDepth; ++d) {
    b[d] = weightFragment(weight, limit, K, unit, d * 16, bounds);
  }
  f32x8 acc = f32x8{};
#pragma unroll 1
  for (int k0 = 0; k0 < kSteps; k0 += kGateDepth) {
#pragma unroll
    for (int d = 0; d < kGateDepth; ++d) {
      const int k = k0 + d;
      acc = mma(fragment(&input[lanes][k * 16]), b[d], acc);
      b[d] = weightFragment(weight, limit, K, unit, min(k + kGateDepth, kSteps - 1) * 16, bounds);
      device::scheduleLoads();
    }
  }
  return acc;
}

}  // namespace prism::row_major_product
