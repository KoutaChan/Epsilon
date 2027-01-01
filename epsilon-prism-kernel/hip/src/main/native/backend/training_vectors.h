#pragma once

#include "backend/device.h"
#include "inference/half_precision.h"

namespace prism {

template <class T>
using Global = __attribute__((address_space(1))) T;

template <class T>
__device__ __forceinline__ void keepUniform(T& value) {
  asm volatile("" : "+s"(value));
}
__device__ __forceinline__ void keepFactor(float& value) { asm("" : "+s"(value)); }

using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using Half = _Float16;
using u32x8 = uint32_t __attribute__((ext_vector_type(8)));

// 2 つのワードの下位 16 bit を 1 ワードに詰める（a が下、b が上）。
__device__ __forceinline__ uint32_t lowerHalves(uint32_t a, uint32_t b) {
  return __builtin_amdgcn_perm(b, a, 0x05040100u);
}

// 2 つの FP32 を、0 の側へ切り捨てた F16 にして詰める。
__device__ __forceinline__ f16x2 truncatedPair(float low, float high) {
  return __builtin_bit_cast(f16x2, __builtin_amdgcn_cvt_pkrtz(low, high));
}

// 2 つの FP32 を、近い方へ丸めた F16 にして詰める。
__device__ __forceinline__ uint32_t packedHalves(float low, float high) {
  _Float16 first = static_cast<_Float16>(low), second = static_cast<_Float16>(high);
  opaque(first);  // 変換の結果のまま並べると、詰め直しの命令が残る
  opaque(second);
  f16x2 pair = {first, second};
  opaque(pair);
  return __builtin_bit_cast(uint32_t, pair);
}

__device__ __forceinline__ uint32_t selectHalves(uint32_t a, uint32_t b, uint32_t select) {
  return __builtin_amdgcn_perm(b, a, select);
}
__device__ __forceinline__ f16x16 repeatQuads(u32x4 lo) {
  return __builtin_bit_cast(f16x16, __builtin_shufflevector(lo, lo, 0, 1, 0, 1, 2, 3, 2, 3));
}
__device__ __forceinline__ f32x8 joinFloats(f32x4 first, f32x4 second) {
  return __builtin_shufflevector(first, second, 0, 1, 2, 3, 4, 5, 6, 7);
}
__device__ __forceinline__ f32x8 leadingFloats(f32x4 four) {
  return __builtin_shufflevector(four, four, 0, 1, 2, 3, -1, -1, -1, -1);
}
__device__ __forceinline__ int firstSet(uint32_t bits) { return __builtin_ctz(bits); }

// デバイスのメモリの値へ、ハードウェアの 1 命令で足す（ホストと共有する配列には使えない）。
__device__ __forceinline__ void addGlobal(float* target, float value) { unsafeAtomicAdd(target, value); }

// 共有メモリの整数に、ハードウェアの 1 命令で足す。
__device__ __forceinline__ void addShared(int* target, int value) {
  __hip_atomic_fetch_add((__attribute__((address_space(3))) int*)target, value, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_WORKGROUP);
}

__device__ __forceinline__ void addShared(int64_t* target, int64_t value) {
  __hip_atomic_fetch_add((__attribute__((address_space(3))) int64_t*)target, value, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_WORKGROUP);
}

// 切り下げた整数。
__device__ __forceinline__ int floorInteger(float value) {
  int result;
  asm("v_cvt_floor_i32_f32_e32 %0, %1" : "=v"(result) : "v"(value));
  return result;
}

__device__ __forceinline__ float fraction(float value) { return __builtin_amdgcn_fractf(value); }

template <class T>
__device__ __forceinline__ T loadShorts(const uint16_t* source) {
  return *reinterpret_cast<const T*>(source);
}
__device__ __forceinline__ void storeShorts(uint16_t* target, u32x4 value) {
  *reinterpret_cast<u32x4*>(target) = value;
}

}  // namespace prism
