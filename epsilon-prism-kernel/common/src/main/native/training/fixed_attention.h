#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "inference/relation_layout.h"
#include "inference/rule.h"
#include "training/event_groups.h"

namespace prism::PRISM_RULE::training {

// 固定のトークンの数を、8 の倍数に切り上げた数。
constexpr int kAttentionFloors = (kFixed + 7) / 8 * 8;

// 順伝播が残す、行とヘッドごとの、長さの二乗の最大の数（クエリ、キー、バリューと、0）。
constexpr int kAttentionSquares = 4;

// 固定のトークン（局・席・牌）だけを更新する、関係つき Attention の形。events はイベントの数の合計、contents は違う中身の数、repeated は、そのうち
// 2 つ以上のイベントが持つ物の数。
struct FixedAttention {
  int rows, events, contents, repeated, heads;
  int rowWidth, firstEvent, eventCount;  // 行の列の幅と、イベントの始まり・イベントの数の列
  float scale;
};

// query [固定のトークン, heads·16]・keyValue [固定のトークンと中身, 2·heads·16]（キーの後にバリュー）は BF16 で、全ての行の固定のトークンの後に、
// イベントの中身が続く。notes [トークン] は keyNotes が作るキーの印で、全ての行の固定のトークンの後に、全ての行のイベントが続く。table [関係の行, heads] は
// 関係の表、rows は行の列 [rows, rowWidth]、tileRelations は牌どうしの関係の種類 [tiles, tiles]。
struct FixedAttentionArrays {
  const uint16_t *query, *keyValue;
  const uint32_t* notes;
  const int32_t *rows, *tileRelations;
  const float* table;
  EventGroups groups;
};

// 順伝播が書き、逆伝播が読む値。values は丸める前の出力、floors [rows, heads, kAttentionFloors] はクエリごとの −log Σ exp / scale（クエリの無い所は
// −∞）、squares [rows, heads, kAttentionSquares] は行のベクトルの長さの二乗の最大。
struct FixedAttentionValues {
  float *values, *floors, *squares;
};

// 逆伝播の配列。gradKeyValue は、全ての行の固定のトークンの後に、EventGroups の places の行が続く。関係の表の勾配は、書き先の値に足す。
struct FixedAttentionBackward {
  const uint16_t* gradAttended;
  FixedAttentionValues saved;
  uint16_t *gradQuery, *gradKeyValue;
  float* gradTable;
};

// 固定のトークンだけを更新する層の Attention。keyNotes は、トークンの関係の属性 relation [トークン, attributes.width] から、キーの印を作る。
// 順伝播は、出力 attended（BF16）と、逆伝播が読む saved を書く。
void keyNotes(const FixedAttention& shape, const RelationColumns& attributes, const uint8_t* relation,
              const int32_t* rows, uint32_t* notes, gpu::Stream stream);
void fixedAttentionForward(const FixedAttention& shape, const FixedAttentionArrays& arrays, uint16_t* attended,
                           const FixedAttentionValues& saved, gpu::Stream stream);
void fixedAttentionBackward(const FixedAttention& shape, const FixedAttentionArrays& arrays,
                            const FixedAttentionBackward& gradients, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
