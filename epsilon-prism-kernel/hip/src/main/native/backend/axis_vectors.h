#pragma once

#include "backend/lane_transpose.h"
#include "backend/training_vectors.h"

namespace prism {

using f32x2 = float __attribute__((ext_vector_type(2)));
using f32x16 = float __attribute__((ext_vector_type(16)));
using u16x2 = uint16_t __attribute__((ext_vector_type(2)));

// 要素の境界から続けて読み書きする値。
using f32x2u __attribute__((aligned(4))) = f32x2;
using f32x4u __attribute__((aligned(4))) = f32x4;
using f32x16u __attribute__((aligned(4))) = f32x16;
using u16x2u __attribute__((aligned(2))) = u16x2;

// ウェーブで一様な番地から続く 16 要素。
__device__ __forceinline__ f32x16 loadUniform(const float* first) {
  return *(const __attribute__((address_space(4))) f32x16u*)first;
}

__device__ __forceinline__ float loadScalar(const float* at) {
  return *(const __attribute__((address_space(4))) float*)at;
}
__device__ __forceinline__ void storeFour(Global<float>* at, f32x4 value) { *(Global<f32x4u>*)at = value; }

// 行の数との比較を、ほかのループと共有させない（全ての行の結果は SGPR に載り切らない）。
__device__ __forceinline__ void separateRows(int& rows, int& stride) { asm volatile("" : "+s"(rows), "+s"(stride)); }

// lanes の lane には own を、ほかの lane には、相方（lane ^ Distance）の other を渡す。
template <int Distance>
__device__ __forceinline__ uint32_t choosePartner(uint32_t other, uint32_t own, uint32_t lanes) {
  if constexpr (Distance > 1) {
    return chooseLanes<Distance>(other, own, lanes);
  } else {
    uint32_t value;
    asm("v_cndmask_b32_e64_dpp %0, %1, %2, %3 dpp8:[1,0,3,2,5,4,7,6]" : "=v"(value) : "v"(other), "v"(own), "s"(lanes));
    return value;
  }
}

}  // namespace prism
