#pragma once

#include <cstdint>

#include "backend/runtime.h"

namespace prism::PRISM_RULE::training {

// 幹の最後の正規化。ゲインの勾配はこの行数ごとに部分和を作る。
constexpr int kNormGainRows = 128;

struct NormShape {
  int rows;
  float epsilon;
};

// 順伝播の配列。input・out は [rows, 256]（BF16）。inverseRms [rows] は逆伝播で使う r = rsqrt(mean(x²) + ε)（FP32）。
struct NormForward {
  const uint16_t* input;
  const float* gain;
  uint16_t* out;
  float* inverseRms;
};

// 逆伝播の配列。gradInput は FP32 で作り、BF16 に最近接偶数で 1 回丸める。gradGain [⌈rows / kNormGainRows⌉, 256] は FP32 で、
// kNormGainRows 行ごとの部分和。ブロック内で決まった順に足し、呼び出し元がブロック間の和を取る。
struct NormBackward {
  const uint16_t* input;
  const float* gain;
  const float* inverseRms;
  const uint16_t* gradOut;
  uint16_t* gradInput;
  float* gradGain;
};

void normForward(const NormShape& shape, const NormForward& arrays, gpu::Stream stream);
void normBackward(const NormShape& shape, const NormBackward& arrays, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
