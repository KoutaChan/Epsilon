// 配布済みの V2・V3 の形と、1 本のネットワークの重み。
#pragma once

#include <array>

#include "inference/composed/action_value.h"
#include "inference/composed/candidate_attention.h"
#include "inference/composed/event_reread.h"
#include "inference/composed/feed_forward.h"
#include "inference/embedding.h"
#include "inference/int_reader.h"
#include "inference/weight_reader.h"

namespace prism::composed {

struct NetworkShape {
  std::array<EmbeddingSpec, kEmbeddingSlots> embedding;
  int codes;
  bool typed;  // V3 は層 1 以降の FFN を局・席と牌に分ける
  int ffn;     // 層 0。V2 は全層で共通
  int context;
  int tile;
  int candidate;
  int gate;
  int tileRelations;
  Roles roles{};
  int gateKinds;
  float epsilon;
  float temperature;
  int tiles;
  int discardFeatures;
  int gateFeatures;

  NetworkShape(const InputSchema& schema, IntReader& declaration);

  int depth() const { return typed ? 3 : 2; }
  int segments(int layer) const { return typed && layer > 0 ? 2 : 1; }
  int width(int layer, int segment) const {
    if (segments(layer) == 1) return ffn;
    return segment == 0 ? context : tile;
  }
};

// 行列の写しを 1 つの領域に続けて置く。領域がないときは要素数を数える。
class MatrixCopies {
 public:
  MatrixCopies(Span<uint16_t> area, gpu::Stream stream) : area_(area), stream_(stream) {}
  Span<const uint16_t> add(Span<const uint16_t> matrix, int rows, int columns);
  Span<const uint16_t> qkv(Span<const uint16_t> matrix);
  size_t count() const { return count_; }

 private:
  Span<uint16_t> reserve(size_t elements);
  Span<uint16_t> area_;
  gpu::Stream stream_;
  size_t count_ = 0;
};

struct MemoryWeights {
  Span<const uint16_t> weight;  // [2A,H] の写し
  Span<const float> bias;
};

struct LayerWeights {
  Span<const float> relation;       // ρ [区分·コード, ヘッド]
  Span<const float> attentionNorm;  // 層 0 は正規化と射影を埋め込みに折り込む
  Span<const uint16_t> qkv;
  Span<const float> qkvBias;
  MlpWeights mlp[2];  // W_o と b_o は区間に共通
};

struct NetworkWeights {
  std::array<EmbeddingSpec, kEmbeddingSlots> embedding;
  Span<const uint8_t> tileRelation;
  LayerWeights layers[3]{};
  MemoryWeights eventMemory{};  // 層 2 の W_qkv とバイアスの K・V の行
  Span<const float> finalNorm[2]{};
  MemoryWeights memory;
  CandidateWeights candidate;
  Span<const float> rereadEventNorm{};
  MemoryWeights rereadMemory{};
  RereadWeights reread{};
  DiscardValueWeights discard;
  GateWeights gates;

  NetworkWeights(const NetworkShape& shape, WeightReader& in, MatrixCopies& copies);
};

}  // namespace prism::composed
