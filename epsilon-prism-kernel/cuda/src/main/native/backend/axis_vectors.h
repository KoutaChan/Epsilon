#pragma once

#include "backend/lane_transpose.h"
#include "backend/training_vectors.h"

namespace prism {

// 奇数列からも 2 要素ずつ読み書きする。
struct f32x2 {
  float x, y;
  __device__ float& operator[](int c) { return c == 0 ? x : y; }
  __device__ float operator[](int c) const { return c == 0 ? x : y; }
  __device__ f32x2 operator-() const { return {-x, -y}; }
  __device__ f32x2 operator*(f32x2 other) const { return {x * other.x, y * other.y}; }
  __device__ void operator*=(f32x2 other) { *this = *this * other; }
  __device__ void operator+=(f32x2 other) {
    x += other.x;
    y += other.y;
  }
};
struct u16x2 {
  uint16_t x, y;
};
using f32x2u = f32x2;
using u16x2u = u16x2;
using f32x4u = cuda_tile::TileRegisters<float, 4, 4>;
using f32x16 = cuda_tile::TileRegisters<float, 16, 4>;
__device__ __forceinline__ f32x16 loadUniform(const float* first) { return *reinterpret_cast<const f32x16*>(first); }
__device__ __forceinline__ float loadScalar(const float* at) { return *at; }
__device__ __forceinline__ void storeFour(float* at, f32x4 value) { memcpy(at, &value, sizeof(value)); }
__device__ __forceinline__ void separateRows(int&, int&) {}

template <int Distance>
__device__ __forceinline__ uint32_t choosePartner(uint32_t other, uint32_t own, uint32_t lanes) {
  return chooseLanes<Distance>(other, own, lanes);
}

}  // namespace prism
