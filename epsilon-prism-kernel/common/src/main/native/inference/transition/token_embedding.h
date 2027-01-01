// 局・席・牌・イベント・遷移の埋め込み。
//
//   x = ⌊Σ_表 T[行] + Σ_k W_d[k]·特徴_k + b⌉                          ⌊⌉ は FP16 への最近接偶数の丸め
//   [K V] = ⌊r·(Σ_表 T'[行] + Σ_k W'_d[k]·特徴_k + b') + b_kv⌉        r = 1/rms(丸める前の x)
//
// [K V] はイベントだけが持つ、層 0 のキーとバリュー。イベントは、表（event_table.h）になかった物だけを並びの順に計算する。
#pragma once

#include "inference/embedding_reader.h"
#include "inference/transition/event_table.h"

namespace prism::PRISM_RULE::transition {

struct EmbedArgs {
  const EmbeddingSpec* spec;    // [kEmbeddingSlots]（デバイス）
  Span<const uint8_t> weights;  // 重みのバイト列
  embedding::InputBytes input;
  int count[kEmbeddingSlots];           // 種類ごとのトークンの数
  Span<uint16_t> out[kEmbeddingSlots];  // x [トークン, H]。イベントは missing の並びの順
  MissingEvents missing;
  Span<uint16_t> eventKeyValues;  // 層 0 のキーとバリューの表 [行, 2A]
  float epsilon;
};

void launchEmbedding(const EmbedArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
