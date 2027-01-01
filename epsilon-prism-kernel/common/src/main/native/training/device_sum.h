#pragma once

#include "backend/training_vectors.h"

namespace prism::PRISM_RULE::training {

// 値を 2^-bits の刻みで数えた、最も近い整数。
__device__ __forceinline__ int fixedPoint(float value, int bits) { return __float2int_rn(ldexpf(value, bits)); }

// 値を 2^-(bits + 32) の刻みで数えた、64 bit の整数。値·2^bits は INT32 に収まる事。
__device__ __forceinline__ int64_t wideFixedPoint(float value, int bits) {
  const float scaled = ldexpf(value, bits);
  const uint32_t low = static_cast<uint32_t>(ldexpf(fraction(scaled), 32));
  const uint32_t high = static_cast<uint32_t>(floorInteger(scaled));
  return static_cast<int64_t>(static_cast<uint64_t>(high) << 32 | low);
}

// 32 lane の値の最大。
__device__ __forceinline__ float waveMaximum(float value) {
  value = fmaxf(value, exchange<8>(value));
  value = fmaxf(value, exchange<4>(value));
  value = fmaxf(value, exchange<2>(value));
  value = fmaxf(value, exchange<1>(value));
  return fmaxf(value, swapHalves(value));
}

// 全 lane で最大を求め、先頭の lane だけが共有メモリに置く。
template <int N>
__device__ __forceinline__ void storeWaveMaxima(float (&target)[N], const float (&values)[N], int lane) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float largest = waveMaximum(values[i]);
    if (lane == 0) target[i] = largest;
  }
}

// 成分を半分に分け、受け持たない側を lane ^ N に渡して足す。2 つの成分は、コンパイラから隠してから選ぶ。隠さないと、選んだ添字で
// 配列を引く形にまとめられ、16 成分との比較の連なりに展開される。
template <int N>
__device__ __forceinline__ void foldColumns(float (&values)[16], int lane) {
  const bool upper = (lane & N) != 0;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float low = values[i];
    float high = values[i + N];
    opaque(low);
    opaque(high);
    values[i] = (upper ? high : low) + exchange<N>(upper ? low : high);
  }
}

// 32 lane が持つ 16 成分ずつの和。lane & 15 番目の成分の和を返す。
__device__ __forceinline__ float sumColumns(float (&values)[16], int lane) {
  foldColumns<8>(values, lane);
  foldColumns<4>(values, lane);
  foldColumns<2>(values, lane);
  foldColumns<1>(values, lane);
  return values[0] + swapHalves(values[0]);
}

}  // namespace prism::PRISM_RULE::training
