#pragma once

#include "backend/device.h"

namespace prism::PRISM_RULE::training {

// Adam の 1 歩の係数。勾配には inverseRows を掛けて平均にする。firstScale・secondScale は、モーメントの偏りを直す倍率。
struct AdamStep {
  float inverseRows, beta1, firstWeight, beta2, secondWeight, firstScale, secondScale, epsilon, scale;
};

// Adam の 1 歩。モーメントを進め、足す歩を返す。
__device__ __forceinline__ float adamMove(const AdamStep& s, float total, float& first, float& second, float rate) {
  const float gradient = total * s.inverseRows;
  const float mean = fusedMultiplyAdd(s.beta1, first, s.firstWeight * gradient);
  const float square = fusedMultiplyAdd(s.beta2, second, s.secondWeight * gradient * gradient);
  first = mean;
  second = square;
  return mean * s.firstScale / (sqrtf(square * s.secondScale) + s.epsilon) * (rate * s.scale);
}

}  // namespace prism::PRISM_RULE::training
