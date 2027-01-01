// 局・席・牌・イベントは残差と層 0 の射影、遷移は静的な部分だけを BF16 で書く。
#pragma once

#include "inference/embedding_reader.h"
#include "inference/width.h"

namespace prism::composed {

// 重みと出力はヘッド 2 本ずつ、q・k・v の各 32 列が続く。
__host__ __device__ constexpr int foldColumn(int column) {
  return 96 * ((column % kAttention) / 32) + 32 * (column / kAttention) + column % 32;
}

struct EmbedArgs {
  const EmbeddingSpec* spec;  // [kEmbeddingSlots]（デバイス）
  Span<const uint8_t> weights;
  embedding::InputBytes input;
  int count[kEmbeddingSlots];
  Span<uint16_t> out[kEmbeddingSlots];      // [トークン, H]
  Span<uint16_t> qkv[kEmbeddingSlots - 1];  // [トークン, 3A]
  float epsilon;
};

void launchEmbedding(const EmbedArgs& args, gpu::Stream stream);

}  // namespace prism::composed
