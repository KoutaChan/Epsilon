#pragma once

#include "training/bf16_vectors.h"
#include "backend/training_vectors.h"

namespace prism::PRISM_RULE::training {

// FP32 の行列を、F16 の行列積の命令で掛ける時の部品。

// 絶対値がこの値までの FP32 は、F16 の範囲に入る。
constexpr int kHalfExponent = 15;

// 二乗の和が square のベクトルの長さが、2^e より小さくなる e。
__device__ __forceinline__ int lengthExponent(float square) {
  const int exponent = static_cast<int>(__float_as_uint(square) >> 23) - 126;
  return (exponent + 1) >> 1;
}

// 16 個の BF16 の二乗の和。
__device__ __forceinline__ float squareSum(const bf16x16& values) {
  const u32x8 words = device::bits<u32x8>(values);
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) sum = dotPair(asPair(words[w]), asPair(words[w]), sum);
  return sum;
}

// 2^exponent。-126 より小さい指数は、-126 にする。
__device__ __forceinline__ float powerOfTwo(int exponent) {
  return __uint_as_float(static_cast<uint32_t>(max(exponent, -126) + 127) << 23);
}

// 16 個の BF16 に 2 の冪 scale を掛けた値を、BF16 と F16 で返す。その型で表せる値なら、丸めは無い。
__device__ __forceinline__ bf16x16 scaledValues(const bf16x16& values, float scale) {
  u32x8 words = device::bits<u32x8>(values);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const uint32_t word = words[w];
    words[w] = upperHalves(__float_as_uint(lowFloat(word) * scale), __float_as_uint(highFloat(word) * scale));
  }
  return device::bits<bf16x16>(words);
}
__device__ __forceinline__ u32x8 scaledHalves(const bf16x16& values, float scale) {
  u32x8 words = device::bits<u32x8>(values);
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const uint32_t word = words[w];
    words[w] = device::bits<uint32_t>(truncatedPair(lowFloat(word) * scale, highFloat(word) * scale));
  }
  return words;
}

// FP32 の値を F16 の 2 項 high + low（どちらも切り捨てた値）に分け、2 値ずつ詰める。絶対値が 2^kHalfExponent 以下なら、2 項の和と元の値の差は、
// 元の値の 2^-21 倍か 2^-24 の、大きい方より小さい。
template <int Count>
__device__ __forceinline__ void splitHalves(const float (&values)[Count], uint32_t (&terms)[2][Count / 2]) {
  // 定数のままだと、F16 を読む積和が、変換と引き算の 2 命令に分かれる。
  float minus = -1.0f;
  keepFactor(minus);
#pragma unroll
  for (int w = 0; w < Count / 2; ++w) {
    const float a = values[2 * w], b = values[2 * w + 1];
    const f16x2 upper = truncatedPair(a, b);
    const Half first = upper[0], second = upper[1];
    terms[0][w] = device::bits<uint32_t>(upper);
    terms[1][w] = device::bits<uint32_t>(truncatedPair(fusedMultiplyAdd(static_cast<float>(first), minus, a),
                                                       fusedMultiplyAdd(static_cast<float>(second), minus, b)));
  }
}

// FP32 の 16 値に 2 の冪を掛けた値を、F16 の 2 項 high + low（どちらも近い方へ丸めた値）に分けた、行列積のフラグメント。
struct HalfFragments {
  Fp16Fragment high, low;

  __device__ __forceinline__ HalfFragments() {}
  // scaleOf(i) は、i 番目の値に掛ける 2 の冪。掛けた値の絶対値は、2^kHalfExponent を越えない。
  template <class ScaleOf>
  __device__ __forceinline__ HalfFragments(const float (&values)[kMatrixTile], ScaleOf&& scaleOf) {
    u32x8 upper, lower;
#pragma unroll
    for (int w = 0; w < kMatrixTile / 2; ++w) {
      const float first = values[2 * w], second = values[2 * w + 1];
      const float left = scaleOf(2 * w), right = scaleOf(2 * w + 1);
      const uint32_t word = packedHalves(first * left, second * right);
      const f16x2 pair = device::bits<f16x2>(word);
      const Half a = pair[0], b = pair[1];
      upper[w] = word;
      lower[w] = packedHalves(fusedMultiplyAdd(first, left, -static_cast<float>(a)),
                              fusedMultiplyAdd(second, right, -static_cast<float>(b)));
    }
    high = rowFragment<Fp16Fragment>(upper);
    low = rowFragment<Fp16Fragment>(lower);
  }
};

// sum + A·B。小さい項から足す。
__device__ __forceinline__ SumFragment multiplyHalves(const Fp16Fragment& a, const HalfFragments& b,
                                                      const SumFragment& sum) {
  return mma(a, b.high, mma(a, b.low, sum));
}
__device__ __forceinline__ SumFragment multiplyHalves(const HalfFragments& a, const Fp16Fragment& b,
                                                      const SumFragment& sum) {
  return mma(a.high, b, mma(a.low, b, sum));
}
// どちらも 2 項なら、FP32 の丸めと同じくらい小さい、低い項どうしの積を除く。
__device__ __forceinline__ SumFragment multiplyHalves(const HalfFragments& a, const HalfFragments& b,
                                                      const SumFragment& sum) {
  return mma(a.high, b.high, mma(a.high, b.low, mma(a.low, b.high, sum)));
}

}  // namespace prism::PRISM_RULE::training
