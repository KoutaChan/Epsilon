#pragma once

#include <cstdint>

#include "backend/runtime.h"

namespace prism::PRISM_RULE::training {

// 線形層の重みの勾配を求める計算の形。span はワークグループが受け持つ、続きのトークンの数。averaged は、入力の平均を取る時の行の数で、0 なら rows。
struct LinearGradientShape {
  int rows;
  int outputs;
  int inputs;
  int span;
  int averaged = 0;
};

// 線形層の出力の勾配 gradient [rows, outputs]・入力 input [rows, inputs]（BF16）と、求める重みの勾配 weight [outputs, inputs]・バイアスの
// 勾配 bias [outputs]（FP32。バイアスが無ければ null）。center [inputs] があれば、入力の平均も足す。入力・出力の勾配の行の幅が inputs・outputs より
// 広ければ、inputWidth・outputWidth で渡す。averaged は LinearGradientShape と同じ。
struct LinearGradientArrays {
  const uint16_t* gradient;
  const uint16_t* input;
  float* weight;
  float* bias;
  float* center;
  int inputWidth = 0;
  int outputWidth = 0;
  int averaged = 0;
};

// 正規化した行 n = x·r·gain の射影の、重みとゲインの勾配の仕上げ。partial [outputs, 256] は、射影の勾配に r を掛けた物と、正規化の前の入力 x の積の和で、
// 重みの勾配は partial·gain、ゲインの勾配は partial と重みの積の、出力についての和になる。weight はフラグメントの順の写し。始めの first 行には、重みが無い。
// 勾配は、書き先の値に足す。
struct NormedGradient {
  const float* partial;
  const uint16_t* weight;
  const float* gain;
  float *gradWeight, *gradGain;
  int first, outputs;
};

// 線形層の重みとバイアスの勾配と、入力の平均を、書き先の値に足す。
void linearGradient(int rows, int outputs, int inputs, const LinearGradientArrays& arrays, gpu::Stream stream);
// 正規化した行の射影の、重みとゲインの勾配を仕上げる。
constexpr int kMaxNormedGradients = 12;
void normedGradients(const NormedGradient* gradients, int count, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
