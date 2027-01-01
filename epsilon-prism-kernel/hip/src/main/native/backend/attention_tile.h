#pragma once

#include "backend/device.h"
#include "inference/width.h"

namespace prism::attention_tile {

constexpr int kFragmentBytes = 512;                 // フラグメント 1 つ（K の下の 8 要素が 16 行、上の 8 要素が 16 行）
constexpr int kStepBytes = 2 * 3 * kFragmentBytes;  // 1 ステップ（2 ヘッド × q・k・v）

// ウェーブの前後半をつなぎ、16 個の確率を上位と残りの 2 組に分ける。
__device__ __forceinline__ bf16x16 joinHalves(u32x4 own) {
  u32x4 first;
  u32x4 second;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    first[w] = device::lowerHalfWord(own[w]);
    second[w] = device::upperHalfWord(own[w]);
  }
  return device::joinWords(first, second);
}

__device__ __forceinline__ void probabilityFragments(const float (&e)[8], bf16x16& high, bf16x16& low) {
  u32x4 ownHigh;
  u32x4 ownLow;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t a = device::bits<uint32_t>(e[2 * w]);
    const uint32_t b = device::bits<uint32_t>(e[2 * w + 1]);
    ownHigh[w] = device::upperPair(a, b);
    const uint32_t ra = device::bits<uint32_t>(e[2 * w] - device::bits<float>(a & 0xffff0000u));
    const uint32_t rb = device::bits<uint32_t>(e[2 * w + 1] - device::bits<float>(b & 0xffff0000u));
    ownLow[w] = device::upperPair(ra, rb);
  }
  high = joinHalves(ownHigh);
  low = joinHalves(ownLow);
}

__device__ __forceinline__ bf16x16 bufferFragment(device::Buffer resource, uint32_t offset, int low, int high) {
  const u32x4 lo = device::loadWords(resource, offset, low);
  const u32x4 hi = device::loadWords(resource, offset, high);
  return device::joinWords(lo, hi);
}

// 入力の各タイルで同じ重みを使う。クエリだけは転置した向きで積む。
template <int kBlocks, int kQueries>
struct ProjectionStep {
  static_assert(0 <= kQueries && kQueries <= kBlocks, "the blocks with a query come first");
  bf16x16 weight[3];
  bf16x16 input[kBlocks];

  __device__ __forceinline__ void load(device::Buffer weights, uint32_t fragmentRow, int h, device::Buffer inputs,
                                       const uint32_t (&inputRow)[kBlocks], int k) {
#pragma unroll
    for (int j = kQueries > 0 ? 0 : 1; j < 3; ++j) {
      const int at = k * kStepBytes + (3 * h + j) * kFragmentBytes;
      weight[j] = bufferFragment(weights, fragmentRow, at, at + kFragmentBytes / 2);
    }
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      input[b] = bufferFragment(inputs, inputRow[b], 32 * k, 32 * k + 16);
    }
  }

  // タイル b について acc[b][0] += W_q·nᵀ（転置の q）、acc[b][1]・acc[b][2] += n·W_k,vᵀ。
  __device__ __forceinline__ void multiply(f32x8 (&acc)[kBlocks][3]) const {
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      if (b < kQueries) {
        acc[b][0] = mma(weight[0], input[b], acc[b][0]);
      }
#pragma unroll
      for (int j = 1; j < 3; ++j) {
        acc[b][j] = mma(input[b], weight[j], acc[b][j]);
      }
    }
  }
};

// 2 タイルのクエリを持つときは 2 組、それ以外は 4 組を先読みする。
template <int kBlocks, int kQueries>
__device__ __forceinline__ void project(f32x8 (&acc)[kBlocks][3], device::Buffer weights, int h, device::Buffer inputs,
                                        const uint32_t (&inputRow)[kBlocks]) {
  const uint32_t fragmentRow = (threadIdx.x % 16) * 16;
  constexpr int kSteps = kHidden / 16;
#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      acc[b][j] = f32x8{};
    }
  }
  ProjectionStep<kBlocks, kQueries> a;
  ProjectionStep<kBlocks, kQueries> b;
  a.load(weights, fragmentRow, h, inputs, inputRow, 0);

  if constexpr (kBlocks == 2 && kQueries > 0) {
    static_assert(kSteps % 2 == 0, "the rolled loop covers the steps in twos");
#pragma unroll 1
    for (int k = 0; k + 2 < kSteps; k += 2) {
      b.load(weights, fragmentRow, h, inputs, inputRow, k + 1);
      a.multiply(acc);
      device::scheduleLoads();
      a.load(weights, fragmentRow, h, inputs, inputRow, k + 2);
      b.multiply(acc);
      device::scheduleLoads();
    }
    b.load(weights, fragmentRow, h, inputs, inputRow, kSteps - 1);
    a.multiply(acc);
    device::scheduleLoads();
    b.multiply(acc);
  } else {
    static_assert(kSteps % 4 == 0, "the rolled loop covers the steps in fours");
    ProjectionStep<kBlocks, kQueries> c;
    ProjectionStep<kBlocks, kQueries> d;
    b.load(weights, fragmentRow, h, inputs, inputRow, 1);
    c.load(weights, fragmentRow, h, inputs, inputRow, 2);
#pragma unroll 1
    for (int k = 0; k + 4 < kSteps; k += 4) {
      d.load(weights, fragmentRow, h, inputs, inputRow, k + 3);
      a.multiply(acc);
      device::scheduleLoads();
      a.load(weights, fragmentRow, h, inputs, inputRow, k + 4);
      b.multiply(acc);
      device::scheduleLoads();
      b.load(weights, fragmentRow, h, inputs, inputRow, k + 5);
      c.multiply(acc);
      device::scheduleLoads();
      c.load(weights, fragmentRow, h, inputs, inputRow, k + 6);
      d.multiply(acc);
      device::scheduleLoads();
    }
    d.load(weights, fragmentRow, h, inputs, inputRow, kSteps - 1);
    a.multiply(acc);
    device::scheduleLoads();
    b.multiply(acc);
    device::scheduleLoads();
    c.multiply(acc);
    device::scheduleLoads();
    d.multiply(acc);
  }
}

__device__ __forceinline__ f32x8 score(const uint16_t (*keys)[32], int firstKey, int head, const bf16x16& query) {
  const int row = firstKey + threadIdx.x % 16;
  const int swizzle = (row >> 1) & 3;
  const auto lo = *reinterpret_cast<const u32x4*>(&keys[row][8 * ((2 * head) ^ swizzle)]);
  const auto hi = *reinterpret_cast<const u32x4*>(&keys[row][8 * ((2 * head + 1) ^ swizzle)]);
  return mma(device::joinWords(lo, hi), query, f32x8{});
}

__device__ __forceinline__ f32x8 accumulate(const uint16_t* value, const float (&e)[8], const f32x8& out) {
  bf16x16 high, low;
  probabilityFragments(e, high, low);
  const bf16x16 values = fragment(value);
  return mma(values, low, mma(values, high, out));
}

}  // namespace prism::attention_tile
