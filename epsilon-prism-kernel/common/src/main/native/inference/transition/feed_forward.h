// 局・席・牌のトークンの FFN と、層 1 から先が読むイベントのキーとバリュー。
#pragma once

#include "inference/rule.h"
#include "inference/transition/event_table.h"
#include "inference/transition/fp16_tiles.h"

namespace prism::PRISM_RULE::transition {

// x ← x に、Attention の出力 o の射影と FFN を足した物（fp16::mlpStage）。
struct FeedForwardArgs {
  Span<uint16_t> x;        // 残差 [トークン, H]
  Span<const uint16_t> o;  // [トークン, A]
  fp16::MlpWeights weights;
  int tokens;
  int ffn;
  float epsilon;
};

// [K V] = ⌊⌊x·⌊r⌉⌉·⌊W_kv·g⌉ᵀ + b_kv⌉。x はイベントの残差、r = 1/rms(x)。
struct EventKeyValueArgs {
  Span<const uint16_t> x;       // [イベント, H]。missing の並びの順
  Span<const uint16_t> weight;  // W_kv·g [2A, H] の写し
  Span<const float> bias;       // [2A]
  Span<uint16_t> keyValues;     // 層の表 [行, 2A]
  MissingEvents missing;
  int events;  // 入力のイベントの数
  float epsilon;
};

void launchFeedForward(const FeedForwardArgs& args, gpu::Stream stream);
void launchEventKeyValues(const EventKeyValueArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
