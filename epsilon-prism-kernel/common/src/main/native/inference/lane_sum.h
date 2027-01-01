#pragma once

#include "backend/device.h"

namespace prism {

// 16 lane の組（C のフラグメントの同じ行）の中の和。
__device__ __forceinline__ float tileSum(float value) {
  value += exchange<8>(value);
  value += exchange<4>(value);
  value += exchange<2>(value);
  return value + exchange<1>(value);
}

// ウェーブの 32 lane の和。全ての lane が同じ値を得る（どの段も、足す 2 つの値の組が同じになる）。
__device__ __forceinline__ float laneSum(float value) {
  value = tileSum(value);
  return value + swapHalves(value);
}

}  // namespace prism
