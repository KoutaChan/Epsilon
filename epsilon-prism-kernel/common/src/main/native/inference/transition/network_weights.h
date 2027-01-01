// V4 の 1 本のネットワークの、宣言された形と、公開された重み。
#pragma once

#include <array>
#include <vector>

#include "inference/transition/board.h"
#include "inference/transition/candidate_attention.h"
#include "inference/transition/reread.h"
#include "inference/transition/river_board.h"
#include "inference/transition/state_product.h"

namespace prism::PRISM_RULE::transition {

inline constexpr int kEntryBoards = 2;  // 最初の層の前に置く、盤の段の数

// 宣言された形。メンバーの順に読む。
struct NetworkShape {
  BoardColumns board;
  std::array<EmbeddingSpec, kEmbeddingSlots> embedding;
  int codes;  // 遷移の、キーごとの基本のコードの種類の数
  SegmentLayout segments;
  int depth;
  int ffn;
  int candidate;  // 候補の層の FFN の隠れ層の幅
  int product;    // 状態との積の幅
  float epsilon;
  float temperature;  // 手の遷移を混ぜる softmax の τ

  NetworkShape(const InputSchema& input, IntReader& declaration);
};

// 行列の、カーネルが読む順に並べた写しを、1 つの領域に続けて作る。領域が無ければ、要る大きさだけを数える。
class MatrixCopies {
 public:
  MatrixCopies(Span<uint16_t> area, gpu::Stream stream) : area_(area), stream_(stream) {}

  // [rows, columns] の行列に、列ごとの gain（null なら 1）と scale を掛けた写し。
  Span<const uint16_t> add(Span<const uint16_t> matrix, int rows, int columns, const float* gain = nullptr,
                           float scale = 1.0f) {
    return add(0, matrix, rows, columns, gain, scale);
  }
  // 始めの zeros 行が 0 で、続く行が matrix の [rows, columns] の行列の写し。
  Span<const uint16_t> add(int zeros, Span<const uint16_t> matrix, int rows, int columns, const float* gain,
                           float scale);

  size_t count() const { return count_; }

 private:
  Span<uint16_t> area_;
  gpu::Stream stream_;
  size_t count_ = 0;
};

// キーとバリューの射影。
struct MemoryWeights {
  Span<const uint16_t> weight;  // W_kv [2A, H] の写し
  Span<const float> bias;       // [2A]
};

struct LayerWeights {
  Span<const float> relation;        // 関係のバイアス ρ [区分·コード, ヘッド]
  Span<const uint16_t> projection;   // W_qkv·g [3A, H] の写し。g は正規化のゲイン
  Span<const float> projectionBias;  // [3A]
  fp16::MlpWeights feedForward;
  BoardWeights board;  // 層の後の段
};

// 公開された重み。行列は写しを指し、ほかは届いたバイト列の写しを指す。
struct NetworkWeights {
  std::array<EmbeddingSpec, kEmbeddingSlots> embedding;  // 重みの位置を決めた宣言
  Span<const uint8_t> tileRelation;                      // 牌どうしの関係の種類 [牌, 牌]
  RiverWeights river;
  BoardWeights entry[kEntryBoards];
  std::vector<LayerWeights> layers;
  Span<const float> finalNorm;  // [H]
  MemoryWeights memory;
  CandidateWeights candidate;
  OffsetWeights offsets;
  MemoryWeights rereadMemory;
  RereadWeights reread;
  OffsetWeights rereadOffsets;
  ProductWeights product;
  Span<const float> actor;  // actor_layout.h

  // 重みを、順伝播で使う順に読む。
  NetworkWeights(const NetworkShape& shape, WeightReader& in, MatrixCopies& copies);
};

}  // namespace prism::PRISM_RULE::transition
