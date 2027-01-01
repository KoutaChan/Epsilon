#pragma once

#include "backend/device.h"
#include "inference/feed_forward_tiles.h"

namespace prism::packed_mlp_product {

using FfnAccumulator = f32x8;

__device__ __forceinline__ bf16x16 fragmentAt(device::Buffer weight, int at) {
  const unsigned lane = (threadIdx.x % 16) * 16;
  const u32x4 lo = device::loadWords(weight, lane, at);
  const u32x4 hi = device::loadWords(weight, lane, at + tile::kFragmentHalfBytes);
  return device::joinWords(lo, hi);
}

template <int Columns>
struct First {
  bf16x16 values[Columns];
};

// 最初のステップの重みは、共有メモリのバリアより前に読める。
template <int Columns>
__device__ __forceinline__ First<Columns> prefetch(device::Buffer weight, const int (&base)[Columns]) {
  First<Columns> first;
#pragma unroll
  for (int j = 0; j < Columns; ++j) first.values[j] = fragmentAt(weight, base[j]);
  return first;
}

// 3 組の重みを回し、積の 2 ステップ先まで読む。入力は行ごとの積の直後に読む。
template <int K, int kColumns, int Rows, int Stride>
__device__ __forceinline__ void multiply(f32x8 (&acc)[Rows / 16][kColumns], const uint16_t (&a)[Rows][Stride],
                                         device::Buffer weight, const int (&base)[kColumns],
                                         const First<kColumns>& first) {
  const int column = threadIdx.x % 16;
  constexpr int kRowTiles = Rows / 16;
  constexpr int kSteps = K / 16;
  constexpr int kFragmentAhead = 2;
  constexpr int kRing = kFragmentAhead + 1;
  bf16x16 b[kRing][kColumns];
  bf16x16 fragments[kRowTiles];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    b[0][j] = first.values[j];
  }
#pragma unroll
  for (int s = 1; s < kFragmentAhead && s < kSteps; ++s) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      b[s][j] = fragmentAt(weight, base[j] + s * tile::kFragmentBytes);
    }
  }
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    fragments[m] = fragment(&a[m * 16 + column][0]);
  }
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    if (k + kFragmentAhead < kSteps) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        b[(k + kFragmentAhead) % kRing][j] = fragmentAt(weight, base[j] + (k + kFragmentAhead) * tile::kFragmentBytes);
      }
    }
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        acc[m][j] = mma(fragments[m], b[k % kRing][j], acc[m][j]);
      }
      if (k + 1 < kSteps) {
        fragments[m] = fragment(&a[m * 16 + column][(k + 1) * 16]);
      }
      device::scheduleLoads();
    }
  }
}

template <int K, int kColumns, int Rows, int Stride>
__device__ __forceinline__ void multiplyFfn(FfnAccumulator (&acc)[Rows / 16][kColumns],
                                            const uint16_t (&a)[Rows][Stride], device::Buffer weight,
                                            const int (&base)[kColumns], const First<kColumns>& first) {
  multiply<K>(acc, a, weight, base, first);
}

// キーとバリューは 2 ステップずつ繰り返して命令列を短くする。
template <int K, int kColumns, int Rows, int Stride>
__device__ __forceinline__ void project(f32x8 (&acc)[Rows / 16][kColumns], const uint16_t (&a)[Rows][Stride],
                                        device::Buffer weight, const int (&base)[kColumns]) {
  const int column = threadIdx.x % 16;
  constexpr int kRowTiles = Rows / 16;
  constexpr int kSteps = K / 16;
  static_assert(kSteps % 2 == 0, "the loop covers the steps in pairs");
  auto first = prefetch(weight, base);
  auto& even = first.values;
  bf16x16 odd[kColumns];
  bf16x16 fragments[kRowTiles];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    fragments[m] = fragment(&a[m * 16 + column][0]);
  }
#pragma unroll 1
  for (int k = 0; k < kSteps; k += 2) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      odd[j] = fragmentAt(weight, base[j] + (k + 1) * tile::kFragmentBytes);
    }
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        acc[m][j] = mma(fragments[m], even[j], acc[m][j]);
      }
      fragments[m] = fragment(&a[m * 16 + column][(k + 1) * 16]);
      device::scheduleLoads();
    }
    const int next = min(k + 2, kSteps - 1);
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      even[j] = fragmentAt(weight, base[j] + next * tile::kFragmentBytes);
    }
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        acc[m][j] = mma(fragments[m], odd[j], acc[m][j]);
      }
      fragments[m] = fragment(&a[m * 16 + column][next * 16]);
      device::scheduleLoads();
    }
  }
}

template <int RowTiles>
struct FfnActivation {
  uint16_t values[RowTiles][8];
  template <int Rows, int Stride>
  __device__ __forceinline__ void store(uint16_t (&inner)[Rows][Stride], int wave) const {
    const int lane = threadIdx.x % kWave;
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
      for (int v = 0; v < 8; ++v) inner[m * 16 + 2 * v + lane / 16][wave * 16 + lane % 16] = values[m][v];
    }
  }
};

template <int RowTiles, class Activate>
__device__ __forceinline__ FfnActivation<RowTiles> activateFfn(const FfnAccumulator (&up)[RowTiles][1], float bias,
                                                               Activate activate) {
  FfnActivation<RowTiles> result;
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
    for (int v = 0; v < 8; ++v) result.values[m][v] = activate(up[m][0][v], bias);
  }
  return result;
}

__device__ __forceinline__ f32x8 finishFfn(FfnAccumulator down) { return down; }

}  // namespace prism::packed_mlp_product
