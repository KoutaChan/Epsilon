#pragma once

#include "backend/device.h"

namespace prism::PRISM_RULE::training {

// BF16 の値の、丸めと和の部品。

// 1 ワードに詰めた 2 つの BF16 の、下と上の値。
__device__ __forceinline__ float lowFloat(uint32_t word) { return __uint_as_float(word << 16); }
__device__ __forceinline__ float highFloat(uint32_t word) { return __uint_as_float(word & 0xffff0000u); }

// BF16 で表せる値のうち、value に一番近い値（同点は偶数）。絶対値が 2^112 より小さい正規化数で正しい。-0 は +0 に、無限大は NaN になる。
__device__ __forceinline__ float nearestBf16(float value) {
  return fusedMultiplyAdd(value, 65536.0f, fusedMultiplyAdd(value, -65536.0f, value));
}

// 丸めた値の BF16 と、2 つを 1 ワードに詰めた物（low が下）。
__device__ __forceinline__ uint16_t roundedBf16(float value) {
  return static_cast<uint16_t>(__float_as_uint(nearestBf16(value)) >> 16);
}
__device__ __forceinline__ uint32_t roundedPair(float low, float high) {
  return upperHalves(__float_as_uint(nearestBf16(low)), __float_as_uint(nearestBf16(high)));
}

// BF16 に丸めた 8 値。計算や、1 つずつの書き込みに続けて使えるように、FP32 のまま持つ。u32x4 にすると、16 バイトに詰める。
struct RoundedVector {
  float values[8];

  __device__ __forceinline__ RoundedVector() {}
  __device__ __forceinline__ explicit RoundedVector(const float (&exact)[8]) {
#pragma unroll
    for (int v = 0; v < 8; ++v) values[v] = nearestBf16(exact[v]);
  }
  __device__ __forceinline__ explicit RoundedVector(const f32x8& exact) {
#pragma unroll
    for (int v = 0; v < 8; ++v) values[v] = nearestBf16(exact[v]);
  }

  __device__ __forceinline__ uint16_t operator[](int v) const {
    return static_cast<uint16_t>(__float_as_uint(values[v]) >> 16);
  }
  __device__ __forceinline__ operator u32x4() const {
    u32x4 packed;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      packed[w] = upperHalves(__float_as_uint(values[2 * w]), __float_as_uint(values[2 * w + 1]));
    }
    return packed;
  }
};

// BF16 の 8 値どうしの、丸めた和。
__device__ __forceinline__ RoundedVector roundedSum(const u32x4& a, const RoundedVector& b) {
  float sum[8];
  unpack8(a, sum);
#pragma unroll
  for (int v = 0; v < 8; ++v) sum[v] += b.values[v];
  return RoundedVector(sum);
}
__device__ __forceinline__ RoundedVector roundedSum(const u32x4& a, const u32x4& b) {
  RoundedVector values;
  unpack8(b, values.values);
  return roundedSum(a, values);
}

}  // namespace prism::PRISM_RULE::training
