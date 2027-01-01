#pragma once

#include <cstddef>
#include <cstdint>

#include "inference/rule.h"

namespace prism::PRISM_RULE::training {

// 行の先頭の局と席のトークン。
constexpr int kLeadingTokens = 1 + kSeats;

// 線形層の重みの、フラグメントの順の写し weight と、転置した行列の写し turned。勾配と入力の平均は書き先の値に足す。バイアスの無い層では bias と
// gradBias が、入力の平均を測らなければ center が null。
struct LinearLayer {
  const uint16_t *weight, *turned;
  const float* bias;
  float *gradWeight, *gradBias, *center;
};

// FP32 のまま読むパラメーターと、勾配の書き先。
struct ParameterArray {
  const float* value;
  float* gradient;
};

// 河の盤（river_layout.h）の値と、候補の層が書くその勾配の置き場 [rows, 牌, kRiverRow]（BF16）。
struct RiverCells {
  uint16_t *values, *gradient;
};

// 逆伝播のために残す値と、逆伝播の途中の値の置き場の大きさ（バイト）。
struct LayerMemory {
  size_t saved, scratch;
};

}  // namespace prism::PRISM_RULE::training
