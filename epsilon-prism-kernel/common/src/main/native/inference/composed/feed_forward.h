#pragma once

#include "backend/runtime.h"
#include "inference/composed/limits.h"
#include "inference/tokens.h"

namespace prism::composed {

// 行列 W [N, K] は [N/16, K/16, 2, 16, 8] の順の写しを渡す。
struct MlpWeights {
  Span<const uint16_t> outWeight;   // W_o [H, A] の写し
  Span<const float> outBias;        // [H]
  Span<const float> normGain;       // [H]
  Span<const uint16_t> upWeight;    // W1 [F, H] の写し
  Span<const float> upBias;         // [F]
  Span<const uint16_t> downWeight;  // W2 [H, F] の写し
  Span<const float> downBias;       // [H]
};

struct MlpSegment {
  MlpWeights weights;
  Span<const float> finalNorm;  // 最後の層のゲイン [H]
  int ffn;
  int firstToken;
  int tokens;
};

struct MlpFragmentArgs {
  Span<const uint16_t> weight;  // W [rows, columns]
  Span<uint16_t> fragments;     // 写し [rows/16, columns/16, 2, 16, 8]（MlpWeights）
  int rows;
  int columns;
};

struct EventKeyValue {
  Span<const float> gain;       // [H]
  Span<const uint16_t> weight;  // W_kv [2A, H] をフラグメントの順に並べた写し
  Span<const float> bias;       // [2A]
  Span<uint16_t> destination;   // [イベント, 2A]
};

// 区間は 1 つか、局・席と牌の 2 つ。区間ごとにタイルを切る。
struct MlpLayer {
  Span<uint16_t> x;        // 残差 [トークン, H]
  Span<const uint16_t> o;  // Attention の出力 [トークン, A]
  MlpSegment segment[2];
  float epsilon;
};

struct MlpArgs {
  MlpLayer layer;
  Span<uint16_t> normalized;  // [トークン, H]
  Span<const float> nextNorm;
  int fixedTokens;     // 残差を書き戻す行数 F·R
  bool projectEvents;  // V3 の層 0 だけ
  EventKeyValue eventKeyValue[kEventKeyValues];
};

struct KeyValueArgs {
  Span<const uint16_t> state;
  Span<const uint16_t> weight;  // W_kv [2A, H] の写し
  Span<const float> bias;
  Span<uint16_t> memory;  // [R, F, 2A]
  TokenLayout layout;
};

struct MlpKvArgs {
  MlpLayer layer;
  Span<uint16_t> state;  // [F·R, H]
  Span<const uint16_t> weight;
  Span<const float> bias;
  Span<uint16_t> memory;
  TokenLayout layout;
};

void launchMlpFragments(const MlpFragmentArgs& args, gpu::Stream stream);
void launchMlp(const MlpArgs& args, gpu::Stream stream);
void launchMlpKv(const MlpKvArgs& args, gpu::Stream stream);
void launchKeyValue(const KeyValueArgs& args, gpu::Stream stream);

}  // namespace prism::composed
