// 遷移ごとの打つ価値 v と表現 z から作る、手ごとの価値と表現。i は手の遷移:
//
//   価値 = Σ_i p_i·v_i、表現 = scale·Σ_i p_i·z_i、p = softmax(v/τ)
//
// 手の遷移は、表の代表の手が指す続きの範囲。
#pragma once

#include "inference/input_batch.h"
#include "inference/rule.h"

namespace prism::PRISM_RULE::transition {

struct ActionArgs {
  ActionTable actions;
  Span<const float> value;          // v [遷移]
  Span<const uint16_t> transition;  // z [遷移, H]
  float temperature;                // τ
  float scale;
};

// 先頭の actions 個の手の価値を values [手] に書く。
void launchActionValues(const ActionArgs& args, int actions, Span<float> values, gpu::Stream stream);

// 先頭の actions 個の手の表現を vectors に書く。projection [H, kProjected] があれば、二乗平均を 1 に直した表現をそれで縮めた
// [手, kProjected]、無ければ [手, H]。
void launchActionVectors(const ActionArgs& args, int actions, const float* projection, Span<float> vectors,
                         gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
