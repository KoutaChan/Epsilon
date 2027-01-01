#pragma once

#include "training/encoder_layer.h"
#include "training/layer_launch.h"
#include "training/table_attention.h"
#include "training/transition_layer.h"
#include "inference/transition/state_product.h"

namespace prism::PRISM_RULE::training {

using transition::kGateSlots;
using transition::kOwnTokens;

// 遷移の表現 z に、行の先頭のトークンの状態との積を足す段。
//
// 順伝播が残し、逆伝播が読む値。gates [rows, width, kGateSlots] は状態の射影の表、normalized [transitions, 256] は n = N(z)、mixed
// [transitions, width] は出口の射影に渡す積で、どれも BF16。residual（z）と raised（a と b を並べた 2·width 列）は、積の結果のフラグメントの
// 並びで、束の切り上げまでの行を持つ。
struct ProductValues {
  uint16_t *gates, *residual, *normalized, *raised, *mixed;
  float* inverseRms;
};

// 逆伝播の途中の値。raised は a と b の勾配 [transitions, 2·width]、partial は遷移の束と行の組ごとの、p・q の勾配の和 [組, width,
// kGateSlots]（FP32）、gates は g の勾配 [rows, width]、seats は p と q の勾配 [rows, 相手, 2·width]、input は段の入力の勾配
// [transitions, 256]、leading は先頭のトークンの状態の勾配 [rows, kLeadingTokens, 256]（FP32）。
struct ProductGradients {
  uint16_t *raised, *gates, *seats, *input;
  float *partial, *leading;
};

// z を、積を足した値に書き換える。states [rows, fixed, 256] は固定のトークンの状態、groups は遷移ごとの行。
void productForward(const TransitionShape& shape, float epsilon, const ProductParameters& parameters,
                    const uint16_t* states, const int32_t* groups, const ProductValues& values, uint16_t* transitions,
                    gpu::Stream stream);

// 出力の勾配 gradOutput から、入力の勾配 gradients.input と、gradLeading（無ければ null）も足した先頭のトークンの勾配 gradients.leading を
// 書く。パラメーターの勾配は、書き先の値に足す。
void productBackward(const TransitionShape& shape, const ProductParameters& parameters, const uint16_t* states,
                     const int32_t* groups, const RowRanges& ranges, const ProductValues& values,
                     const ProductGradients& gradients, const uint16_t* gradOutput, const float* gradLeading,
                     gpu::Stream stream);

namespace {

// 段の値の置き場を切り分ける。whole は、遷移の数を束の切り上げまで増やした物。
inline ProductValues productValues(const TransitionShape& s, size_t whole, Slices& slices) {
  const size_t transitions = s.transitions, width = s.product.width, hidden = kHidden;
  ProductValues v{};
  v.gates = slices.take<uint16_t>(s.rows * width * kGateSlots);
  v.residual = slices.take<uint16_t>(whole * hidden);
  v.normalized = slices.take<uint16_t>(transitions * hidden);
  v.raised = slices.take<uint16_t>(whole * 2 * width);
  v.mixed = slices.take<uint16_t>(transitions * width);
  v.inverseRms = slices.take<float>(transitions);
  return v;
}

// 遷移の束と行の組の数の上限。行の順に並ぶ遷移を束に区切るので、束の番号と行の番号の和が、組ごとに違う番号になる。
inline size_t productRuns(const TransitionShape& s) {
  return static_cast<size_t>(s.rows) + blocks(s.transitions, kFeedForwardRows);
}

inline ProductGradients productGradients(const TransitionShape& s, Slices& slices) {
  const size_t transitions = s.transitions, rows = s.rows, width = s.product.width, hidden = kHidden;
  ProductGradients g{};
  g.raised = slices.take<uint16_t>(transitions * 2 * width);
  g.gates = slices.take<uint16_t>(rows * width);
  g.seats = slices.take<uint16_t>(rows * kOpponents * 2 * width);
  g.input = slices.take<uint16_t>(transitions * hidden);
  g.partial = slices.take<float>(productRuns(s) * width * kGateSlots);
  g.leading = slices.take<float>(rows * kLeadingTokens * hidden);
  return g;
}

}  // namespace
}  // namespace prism::PRISM_RULE::training
