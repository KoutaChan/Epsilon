#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "inference/rule.h"
#include "inference/transition/segment_layout.h"
#include "inference/width.h"

namespace prism::PRISM_RULE::training {

// 牌のキーに付く区分の数。河とドラに 1 つずつと、席ごとに 1 つ。
constexpr int kKeySegments = 2 + kSeats;
static_assert(kKeySegments <= kMaxSegments);

// コードで引く表の補正付きの Attention の形。layout.count が 0 なら区分の表はない。
struct TableAttention {
  int transitions, rows, keys, tiles, heads, baseCodes, width, codeWidth;
  SegmentLayout layout;
  float scale;
};

// 行ごとの、続いて並ぶ遷移の範囲。columns [行, width] の first 列目に始まり、count 列目に数がある。
struct RowRanges {
  const int32_t* columns;
  int width, first, count;
};

// query [transitions, width / 2]・memory [rows, keys, width]（キーの後にバリュー）は BF16、表は FP32。基本の表は keys・values [行, width / 2]
// に分かれ、区分の表 segments [行, width] は前半がキー、後半がバリュー。groups は遷移ごとの行、ranges は行ごとの遷移の範囲。
struct TableAttentionArrays {
  const uint16_t *query, *memory;
  const float *keys, *values, *segments;
  const uint8_t* codes;
  const int32_t* groups;
  RowRanges ranges;
};

// probs は順伝播の確率 [transitions, heads, keys]、score は同じ形の作業領域。表の勾配は、書き先の値に足す。
struct TableAttentionBackward {
  const float* probs;
  const uint16_t* upstream;
  uint16_t *query, *memory;
  float *keys, *values, *segments, *score;
};

void tableAttentionForward(const TableAttention& shape, const TableAttentionArrays& arrays, uint16_t* output,
                           float* probs, gpu::Stream stream);
void tableAttentionBackward(const TableAttention& shape, const TableAttentionArrays& arrays,
                            const TableAttentionBackward& gradients, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
