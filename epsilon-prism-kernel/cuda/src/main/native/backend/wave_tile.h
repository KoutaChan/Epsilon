#pragma once

#include <cuda_runtime.h>
#include <cuda/std/bit>
#include <cstdint>
#include <cstring>

namespace prism::cuda_tile {

constexpr int kWave = 32;
constexpr int kMatrixTile = 16;
template <class T, int N, int Alignment>
struct alignas(Alignment) TileRegisters {
  T elements[N];
  __host__ __device__ T& operator[](int index) { return elements[index]; }
  __host__ __device__ const T& operator[](int index) const { return elements[index]; }
};
using u16x4 = TileRegisters<uint16_t, 4, 8>;
using u32x4 = TileRegisters<uint32_t, 4, 16>;
using f32x4 = TileRegisters<float, 4, 16>;
using f32x8 = TileRegisters<float, 8, 16>;
__device__ __forceinline__ f32x4& operator+=(f32x4& a, const f32x4& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = __fadd_rn(a[i], b[i]);
  return a;
}
__device__ __forceinline__ f32x4 operator+(f32x4 a, const f32x4& b) { return a += b; }
__device__ __forceinline__ f32x4 operator*(f32x4 a, float b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = __fmul_rn(a[i], b);
  return a;
}
__device__ __forceinline__ u32x4 operator&(u32x4 a, uint32_t b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] &= b;
  return a;
}
using bf16x2 = uint32_t;
using bf16x16 = TileRegisters<uint32_t, 8, 16>;

__device__ __forceinline__ int fragmentColumnOfLane(int lane) { return lane % kMatrixTile; }
__device__ __forceinline__ int fragmentParityOfLane(int lane) { return lane / kMatrixTile; }
__device__ __forceinline__ int accumulatorRow(int element, int parity) { return 2 * element + parity; }
__device__ __forceinline__ unsigned tileLane() {
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}
__device__ __forceinline__ int uniform(int value) { return __shfl_sync(0xffffffffu, value, 0); }
template <class T>
__device__ __forceinline__ T readLane(T value, int lane) {
  return __shfl_sync(0xffffffffu, value, lane);
}
template <class T>
__device__ __forceinline__ T swapHalves(T value) {
  return __shfl_xor_sync(0xffffffffu, value, 16);
}
// 16 lane の組の中で、lane ^ Mask が持つ値を得る。
template <int Mask>
__device__ __forceinline__ float exchange(float value) {
  static_assert(Mask > 0 && Mask < kMatrixTile, "the partner is in the same group of 16 lanes");
  return __shfl_xor_sync(0xffffffffu, value, Mask);
}
// 16 lane の組の中で、Lane 番目の lane が持つ値を全ての lane に配る。
template <int Lane>
__device__ __forceinline__ float shareLane(float value) {
  static_assert(Lane >= 0 && Lane < kMatrixTile, "the source is in the same group of 16 lanes");
  return __shfl_sync(0xffffffffu, value, Lane, kMatrixTile);
}
// 16 lane の組の中で、lanes の 4 ビットずつが指す lane の値を得る（lanes は組の中で一様）。
__device__ __forceinline__ float pickLane(float value, uint64_t lanes) {
  const int source = static_cast<int>(lanes >> 4 * (tileLane() % kMatrixTile)) & 15;
  return __shfl_sync(0xffffffffu, value, source, kMatrixTile);
}
// 命令の並べ替えを区切る位置。NVIDIA ではコンパイラーに任せる。
__device__ __forceinline__ void scheduleBoundary() {}
__device__ __forceinline__ uint32_t vote(bool predicate) { return __ballot_sync(0xffffffffu, predicate); }
__device__ __forceinline__ uint32_t upperHalves(uint32_t lo, uint32_t hi) { return __byte_perm(lo, hi, 0x7632); }
__device__ __forceinline__ void waveSync() { __syncwarp(); }
template <int Width>
__device__ __forceinline__ float descendingSum(float value) {
#pragma unroll
  for (int stride = Width / 2; stride; stride /= 2)
    value = __fadd_rn(value, __shfl_xor_sync(0xffffffffu, value, stride, Width));
  return value;
}
__device__ __forceinline__ float waveSum(float value) { return descendingSum<32>(value); }
__device__ __forceinline__ float halfSum(float value) { return descendingSum<16>(value); }
__device__ __forceinline__ float fastExp2(float value) {
  float result;
  asm("ex2.approx.f32 %0,%1;" : "=f"(result) : "f"(value));
  return result;
}
__device__ __forceinline__ float fastReciprocal(float value) {
  float result;
  asm("rcp.approx.f32 %0,%1;" : "=f"(result) : "f"(value));
  return result;
}
__device__ __forceinline__ float dotPair(bf16x2 a, bf16x2 b, float sum) {
  sum = __fmaf_rn(__uint_as_float(a << 16), __uint_as_float(b << 16), sum);
  return __fmaf_rn(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), sum);
}
__device__ __forceinline__ u32x4 loadUnaligned16(const uint8_t* bytes) {
  u32x4 value;
  memcpy(&value, bytes, sizeof(value));
  return value;
}
struct BufferResource {
  const uint8_t* data;
#if PRISM_CHECKED
  size_t bytes;
#endif
};

template <class T>
__device__ __forceinline__ BufferResource bufferResource(const T* ptr, size_t elements) {
#if PRISM_CHECKED
  if (elements > SIZE_MAX / sizeof(T)) __trap();
  return {reinterpret_cast<const uint8_t*>(ptr), elements * sizeof(T)};
#else
  return {reinterpret_cast<const uint8_t*>(ptr)};
#endif
}

template <class T>
__device__ __forceinline__ T bufferLoad(BufferResource base, uint32_t lane, int displacement) {
  const int64_t offset = int64_t(lane) + displacement;
#if PRISM_CHECKED
  if (offset < 0 || size_t(offset) > base.bytes || sizeof(T) > base.bytes - size_t(offset)) __trap();
#endif
  return *reinterpret_cast<const T*>(base.data + offset);
}

__device__ __forceinline__ u32x4 bufferLoad16(BufferResource base, uint32_t lane, int displacement) {
  return bufferLoad<u32x4>(base, lane, displacement);
}
__device__ __forceinline__ uint32_t bufferLoad4(BufferResource base, uint32_t lane, int displacement) {
  return bufferLoad<uint32_t>(base, lane, displacement);
}
__device__ __forceinline__ bf16x16 combineHalves(u32x4 lo, u32x4 hi) {
  return {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}
__device__ __forceinline__ bf16x16 fragment(const uint16_t* row) {
  auto buffer = bufferResource(row, kMatrixTile);
  return combineHalves(bufferLoad16(buffer, 0, 0), bufferLoad16(buffer, 0, 16));
}

// NVIDIA のフラグメント配置で 16 行 8 列の積（BF16。Half なら FP16）を FP32 の累積値に加える。
template <bool Half = false>
__device__ __forceinline__ void mma16x8(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                        float (&accum)[4]) {
  if constexpr (Half) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
}
}  // namespace prism::cuda_tile
