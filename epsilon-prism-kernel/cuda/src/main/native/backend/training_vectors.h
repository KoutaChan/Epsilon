#pragma once

#include "backend/device.h"

namespace prism::cuda_tile {

__device__ __forceinline__ u32x4 operator|(u32x4 a, const u32x4& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] |= b[i];
  return a;
}
__device__ __forceinline__ f32x8 operator*(f32x8 a, float scale) {
#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] *= scale;
  return a;
}

}  // namespace prism::cuda_tile

namespace prism {

template <class T>
using Global = T;

// レジスタの割り当てはコンパイラーに任せる。
template <class T>
__device__ __forceinline__ void opaque(T&) {}
template <class T>
__device__ __forceinline__ void keepUniform(T&) {}
__device__ __forceinline__ void keepFactor(float&) {}

using u32x2 = cuda_tile::TileRegisters<uint32_t, 2, 8>;
using u32x8 = cuda_tile::TileRegisters<uint32_t, 8, 16>;
using Half = __half;
using f16x2 = cuda_tile::TileRegisters<Half, 2, 4>;

__device__ __forceinline__ uint32_t lowerHalves(uint32_t a, uint32_t b) { return (a & 0xffffu) | (b << 16); }
__device__ __forceinline__ uint32_t selectHalves(uint32_t a, uint32_t b, uint32_t select) {
  return select == 0x05040100u ? lowerHalves(a, b) : upperHalves(a, b);
}

// 0 の側へ切り捨てた 2 値と、最近接偶数に丸めて詰めた 2 値。
__device__ __forceinline__ f16x2 truncatedPair(float low, float high) {
  return {__float2half_rz(low), __float2half_rz(high)};
}
__device__ __forceinline__ uint32_t packedHalves(float low, float high) {
  return device::bits<uint32_t>(f16x2{__float2half_rn(low), __float2half_rn(high)});
}
// 行 lane % 16 の 8 要素を、4 要素ずつ 2 回くり返したフラグメント。
__device__ __forceinline__ Fp16Fragment repeatQuads(const u32x4& row) {
  return rowFragment<Fp16Fragment>({row[0], row[1], row[0], row[1]}, {row[2], row[3], row[2], row[3]});
}
__device__ __forceinline__ f32x8 joinFloats(f32x4 first, f32x4 second) {
  return {first[0], first[1], first[2], first[3], second[0], second[1], second[2], second[3]};
}
__device__ __forceinline__ f32x8 leadingFloats(f32x4 four) { return joinFloats(four, {}); }
__device__ __forceinline__ int firstSet(uint32_t bits) { return __ffs(bits) - 1; }

__device__ __forceinline__ void addGlobal(float* target, float value) { atomicAdd(target, value); }
__device__ __forceinline__ void addShared(int* target, int value) { atomicAdd(target, value); }
// 下位と上位の 32 bit に分けて足し、下位の桁上がりを上位に足す。足している途中の値は読めないが、全て足し終えた値は 64 bit の和と同じになる。
// 共有メモリの 64 bit の加算は、比較と交換のくり返しになり、同じ所に足す lane の数だけやり直す。
__device__ __forceinline__ void addShared(int64_t* target, int64_t value) {
  uint32_t* const words = reinterpret_cast<uint32_t*>(target);
  const uint32_t low = static_cast<uint32_t>(value), high = static_cast<uint32_t>(static_cast<uint64_t>(value) >> 32);
  const uint32_t before = atomicAdd(words, low);
  atomicAdd(words + 1, high + (before > ~low ? 1u : 0u));
}

__device__ __forceinline__ int floorInteger(float value) { return __float2int_rd(value); }
// 負の微小な値でも小数部を 1 未満に収める。
__device__ __forceinline__ float fraction(float value) { return fminf(value - floorf(value), 0x1.fffffep-1f); }

template <class T>
__device__ __forceinline__ T loadShorts(const uint16_t* source) {
  T value;
  memcpy(&value, source, sizeof(T));
  return value;
}
__device__ __forceinline__ void storeShorts(uint16_t* target, u32x4 value) { memcpy(target, &value, sizeof(value)); }

}  // namespace prism
