// 候補の Attention と読み直しのキーに足す補正の表。
//
// 補正は、局・席のキーなら基本のコードの行、牌のキーなら基本のコードの行に区分のコードの行を順に足した物で、コードの組だけで決まる。組ごとに
// 1 回だけ足して、提出をまたいで使い回す。find が全てのキーの行の番号を決め、表になかった組の行を作る。同じ組の行はいつ作ってもビットまで
// 同じなので、答えは使い回しに依らない。
//
// 表の先頭は基本のコードの行で、その後ろが組の行。組の行は空きに足すだけで、kPeriod 回の提出ごとに全て空ける。近くに空きがなかった組の
// キーは番号が kNoOffsetRow になり、Attention が同じ式（offsetWords）で補正を作る。
//
// 読み直しの補正は基本のコードの行だけなので、別の重みから作った行を、組の行の後ろに置く。
#pragma once

#include "inference/device_memory.h"
#include "inference/half_precision.h"
#include "inference/rule.h"
#include "inference/transition/segment_layout.h"
#include "inference/width.h"

namespace prism::PRISM_RULE::transition {

// 補正の元の重み。
struct OffsetWeights {
  Span<const float> keys;      // [基本のコード, A]
  Span<const float> values;    // [基本のコード, A]
  Span<const float> segments;  // [区分のコード, 2A]（キーの補正、次にバリューの補正）
  SegmentLayout layout;
};

inline constexpr int kOffsetStride = (kFixed + 7) / 8 * 8;  // 遷移 1 つの、行の番号の数。余りの欄は 0
inline constexpr uint32_t kNoOffsetRow = 1u << 15;

// 候補の Attention に渡す補正。
struct CandidateOffsets {
  OffsetWeights weights;
  Span<const uint8_t> codes;   // [遷移, codeWidth]
  Span<const uint16_t> table;  // FP16 [行, 2A]（キーの補正、次にバリューの補正。列の並びは head_rows.h）
  Span<const uint16_t> rows;   // キーごとの行の番号 [遷移, kOffsetStride]
};

// 遷移 transition の牌 tile のキーのコードの組。下位の 8 bit が基本のコードで、区分のコードが 8 bit ずつ続く。
__device__ __forceinline__ unsigned long long offsetCodes(const Span<const uint8_t>& codes, const SegmentLayout& layout,
                                                          int transition, int tile, Bounds& bounds) {
  const size_t at = static_cast<size_t>(transition) * layout.codeWidth + tile;
  uint32_t words[2] = {codes.data[bounds.index(at + 1 + kSeats, 1, codes.limit)], 0u};
#pragma unroll
  for (int i = 0; i < kMaxSegments; ++i) {
    if (i >= layout.count) break;
    const uint32_t code = codes.data[bounds.index(at + layout.spans[i].column, 1, codes.limit)];
    words[(i + 1) / 4] |= code << (8 * ((i + 1) % 4));
  }
  return static_cast<unsigned long long>(words[1]) << 32 | words[0];
}

// 組の補正のうち、列 column から続く 8 列。基本の行に、先頭から count 個の区分の行を順に足し、最後に 1 回 FP16 に丸める。
__device__ __forceinline__ u32x4 offsetWords(const OffsetWeights& weights, unsigned long long codes, int count,
                                             bool value, int column, Bounds& bounds) {
  const Span<const float>& base = value ? weights.values : weights.keys;
  const auto* first = reinterpret_cast<const f32x4*>(
      base.data + bounds.index(static_cast<size_t>(codes & 0xffu) * kAttention + column, 8, base.limit));
  f32x4 low = first[0];
  f32x4 high = first[1];
#pragma unroll
  for (int i = 0; i < kMaxSegments; ++i) {
    if (i >= count) break;
    const SegmentSpan& span = weights.layout.spans[i];
    const int code = static_cast<int>(codes >> (8 * (i + 1)) & 0xffu);
    const size_t row = span.firstRow + bounds.index(code, 1, span.rows);
    const auto* term = reinterpret_cast<const f32x4*>(
        weights.segments.data +
        bounds.index((2 * row + (value ? 1 : 0)) * kAttention + column, 8, weights.segments.limit));
    low += term[0];
    high += term[1];
  }
  const float sums[8] = {low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3]};
  return half::pack8(sums);
}

class OffsetTable {
 public:
  // transitions は 1 回の提出の遷移の上限。
  OffsetTable(int baseCodes, int transitions);

  // 重みを替えた時に、基本のコードの行と読み直しの行を作り、組の行を全て空ける。
  void publish(const OffsetWeights& weights, const OffsetWeights& reread, gpu::Stream stream);
  // 遷移の全てのキーの行を決める。codes は [遷移, codeWidth]。
  CandidateOffsets find(const OffsetWeights& weights, Span<const uint8_t> codes, int transitions, gpu::Stream stream);
  // 読み直しの行 [コード, 2A]。
  Span<const uint16_t> reread() const;

 private:
  int baseCodes_;
  unsigned submissions_ = 0;     // 組の行を空けてからの提出の数
  DeviceArray<uint16_t> table_;  // [行, 2A]
  DeviceArray<unsigned long long> tags_;
  DeviceArray<uint16_t> rows_;
};

}  // namespace prism::PRISM_RULE::transition
