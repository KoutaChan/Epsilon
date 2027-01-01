#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "training/adam_step.h"

namespace prism::PRISM_RULE::training {

// Actor の逆伝播の配列。transitions は対象の遷移の番号 [count]、seeds はその価値の勾配、shares は入力の平均を取る時の重み。gradInput
// [遷移, 256] と gradWeights には足し込み、centers があれば、層ごとの入力に shares を掛けた和も足す。
struct ActorGradients {
  const int32_t* transitions;
  const uint16_t* input;
  const float *weights, *seeds, *shares;
  float *gradInput, *gradWeights, *centers;
};

// Actor の 1 歩の配列。means は、層ごとの入力の平均を層の順に並べた列。
struct ActorState {
  float *weights, *gradient, *first, *second;
  const float* means;
};

// 打つ価値の、一覧の遷移の逆伝播。scratch は actorMemory の大きさの領域。
size_t actorMemory(int count);
void actorGradient(int count, const ActorGradients& arrays, void* scratch, gpu::Stream stream);

// Actor の Adam の 1 歩。勾配は 0 に戻す。行列の重みは、入力の平均の分を除いた勾配で進め、出力の平均がずれる分を偏りの項の歩から引く。rate は
// 学習率、offset は偏りの項の学習率の倍率。
void actorStep(const AdamStep& step, float rate, float offset, const ActorState& state, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
