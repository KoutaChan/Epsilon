// 埋め込みの組の表。
//
// カテゴリの列をいくつかずつの組にまとめ、値の組ごとの埋め込みの和を前もって足した表を、1 回で引く。数値の特徴は行列 W_d を掛けて足す。
//
//   x = Σ_表 T[Σ_i 値(列_i)·ストライド_i] + Σ_k W_d[k]·特徴_k + b
//
// 層 0 の Attention が読む射影を折り込んだ型は、正規化の倍率 r だけを掛ければ済むように、射影 W と正規化のゲイン g を掛けた表も持つ。
//
//   ⌊N(x)⌉·Wᵀ + b_w ≈ r·(Σ_表 T'[行] + Σ_k W'_d[k]·特徴_k + b') + b_w        T' = T·diag(g)·Wᵀ、W'_d と b' も同じ
#pragma once

#include "inference/int_reader.h"
#include "inference/weight_reader.h"
#include "inference/width.h"

namespace prism {

inline constexpr int kMaxTables = 8;
inline constexpr int kMaxMembers = 8;
inline constexpr int kMaxDense = 24;

// 埋め込みを持つトークンの種類。
enum class EmbeddingSlot : int { kRound, kSeat, kTile, kEvent, kTransition, kCount };
inline constexpr int kEmbeddingSlots = static_cast<int>(EmbeddingSlot::kCount);

// 数値の特徴の出どころ。2 値のフィールドはカテゴリの領域のバイト、数値は BF16、厳密な値は FP32。
enum class DenseSource : int { kFlag, kScalar, kExact };

struct EmbeddingTable {
  int32_t rows;
  int32_t members;
  int32_t column[kMaxMembers];
  int32_t stride[kMaxMembers];
  uint32_t offset;      // T [rows, H] FP32 の、重みの中のバイト位置
  uint32_t foldOffset;  // T' [rows, 折り込む幅] FP32
};

// トークンの種類 1 つの埋め込み。
struct EmbeddingSpec {
  int32_t category;  // Section
  int32_t scalar;    // Section か −1
  int32_t exact;     // Section か −1
  int32_t tables;
  int32_t dense;
  EmbeddingTable table[kMaxTables];
  int32_t source[kMaxDense];  // DenseSource << 16 | 列
  uint32_t denseOffset;       // W_dᵀ [dense, H] BF16
  uint32_t biasOffset;        // b [H] FP32
  uint32_t foldOffset;        // W'_d・b'・b_w [dense + 2, 折り込む幅] FP32
};

// 形の宣言を読む。
inline EmbeddingSpec readEmbedding(IntReader& declaration) {
  EmbeddingSpec spec{};
  spec.category = declaration.read();
  spec.scalar = declaration.read();
  spec.exact = declaration.read();
  spec.tables = declaration.read(1, kMaxTables, "the number of embedding tables");
  for (int t = 0; t < spec.tables; ++t) {
    EmbeddingTable& table = spec.table[t];
    table.rows = declaration.read();
    table.members = declaration.read(1, kMaxMembers, "the number of columns of an embedding table");
    for (int m = 0; m < table.members; ++m) {
      table.column[m] = declaration.read();
      table.stride[m] = declaration.read();
    }
  }
  spec.dense = declaration.read(0, kMaxDense, "the number of dense features");
  for (int k = 0; k < spec.dense; ++k) spec.source[k] = declaration.read();
  return spec;
}

// 重みの位置を決める。foldWidth が 0 でなければ、その幅の射影を折り込んだ表も続く。
inline void placeEmbedding(EmbeddingSpec& spec, WeightReader& weights, int foldWidth = 0) {
  const auto place = [&](uint32_t& offset, int rows, int width) {
    offset = static_cast<uint32_t>(weights.position());
    if (width > 0) weights.vector(static_cast<size_t>(rows) * width);
  };
  for (int t = 0; t < spec.tables; ++t) {
    EmbeddingTable& table = spec.table[t];
    place(table.offset, table.rows, kHidden);
    place(table.foldOffset, table.rows, foldWidth);
  }
  spec.denseOffset = static_cast<uint32_t>(weights.position());
  weights.matrix(static_cast<size_t>(spec.dense) * kHidden);
  place(spec.biasOffset, 1, kHidden);
  place(spec.foldOffset, spec.dense + 2, foldWidth);
}

}  // namespace prism
