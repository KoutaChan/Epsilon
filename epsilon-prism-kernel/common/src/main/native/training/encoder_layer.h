#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "inference/width.h"

namespace prism::PRISM_RULE::training {

// 層の後半（Attention の出力の射影と残差、正規化、FFN と残差）の形。1 つの束は kFeedForwardRows トークン。
constexpr int kFeedForwardRows = 48;
struct FeedForwardShape {
  int tokens;
  int hidden;
  int ffn;
  float epsilon;
};

// 順伝播の配列。x・y・x₁・n は [tokens, hidden]、o は [tokens, hidden/2]、u・h は [tokens, ffn]（BF16）、r は [tokens]（FP32）。x₁ と u は逆伝播だけが
// 読み、積の結果のフラグメントの並びで、束の切り上げまでの行を持つ。行列の重みはフラグメントの順の写し Wo [hidden, hidden/2]・W1 [ffn, hidden]・
// W2 [hidden, ffn]。
struct FeedForwardArrays {
  const uint16_t *input, *attended;
  const uint16_t *outWeight, *upWeight, *downWeight;
  const float *outBias, *gain, *upBias, *downBias;
  uint16_t *output, *residual, *normalized, *raised, *activated;
  float* inverseRms;
};

// 逆伝播の配列。行列の重みは、転置した行列の写し。gradInput [tokens, hidden]・gradAttended [tokens, hidden/2] に x・o の勾配を書き、
// gradResidual があれば（なければ nullptr）、x の勾配を x₁ と同じ並びでも書く。gradRaised [tokens, ffn] は途中の勾配の置き場。
// 重み・バイアス・ゲインの勾配と、線形層の入力の平均（centerOut・centerUp・centerDown。測らなければ null）は、書き先の値に足す。
struct FeedForwardGradients {
  const uint16_t *gradOutput, *attended, *residual, *normalized, *raised, *activated;
  const float *inverseRms, *gain;
  const uint16_t *outWeight, *upWeight, *downWeight;
  uint16_t *gradInput, *gradResidual, *gradAttended, *gradRaised;
  float *gradOut, *gradOutBias, *gradGain, *gradUp, *gradUpBias, *gradDown, *gradDownBias;
  float *centerOut, *centerUp, *centerDown;
};

// 層の前半（正規化と q・k・v の射影）の形。q は先頭の queries トークンだけに要る。束の分け方は層の後半と同じ。
struct ProjectionShape {
  int tokens;
  int queries;
  int hidden;
  float epsilon;
};

// 順伝播の配列。x・n・[k v] は [tokens, hidden]、q は [queries, hidden/2]（BF16）、r は [tokens]（FP32）。重み [3·hidden/2, hidden] は
// フラグメントの順の写しで、行は q・k・v の順。keyValue が null なら q だけを作り、重みは [hidden/2, hidden]。
struct ProjectionArrays {
  const uint16_t *input, *weight;
  const float *gain, *bias;
  uint16_t *normalized, *query, *keyValue;
  float* inverseRms;
};

// 逆伝播の配列。gradResidual は、層の後半が書いた、先頭の queries トークンの残差の側の勾配（FeedForwardGradients）。weight は転置した行列の写し。
// gradInput [tokens, hidden] に x の勾配を書き、ゲイン・重み・バイアスの勾配と、n の平均（q の側の centerQuery と、k・v の側の centerKeyValue。
// 測らなければ null）は書き先の値に足す。q だけの射影では gradKeyValue が null。queries より後のトークンを次の層もそのまま読むなら、次の層の
// 入力の勾配 gradLater [tokens, hidden] を、gradInput のそのトークンの分に足す。averaged は、k・v の側の平均を取る時のトークンの数で、0 なら tokens。
struct ProjectionGradients {
  const uint16_t *gradQuery, *gradKeyValue, *input, *gradResidual, *normalized;
  const float *inverseRms, *gain;
  const uint16_t* weight;
  uint16_t* gradInput;
  float *gradGain, *gradWeight, *gradBias;
  float *centerQuery, *centerKeyValue;
  const uint16_t* gradLater = nullptr;
  int averaged = 0;
};

constexpr int kMaxFragmentMatrices = 56;

// 重み source を、タイルの積和の B のフラグメントの順に並べた写し [outputs, groups·run]。行と列の数は 16 の倍数に切り上げる。組の場所 p の i 番目の列の
// 値は source[first + 行·output + 組·group + i·input] で、番号が負の所と、i が inputs 以上の所と、切り上げた分は 0。牌の組に分かれた重み（groups が
// kTileGroups）では、場所 p に組 groupAt(p) を置き、ほかでは組 p を置く。
struct FragmentMatrix {
  const uint16_t* source;
  uint16_t* target;
  int outputs, groups, run, inputs;
  int first, output, group, input;
};

// 層の、Attention の前後の計算。重みの勾配は、書き先の値に足す。
void projection(const ProjectionShape& shape, const ProjectionArrays& arrays, gpu::Stream stream);
void projectionGradient(const ProjectionShape& shape, const ProjectionGradients& arrays, gpu::Stream stream);
void feedForward(const FeedForwardShape& shape, const FeedForwardArrays& arrays, gpu::Stream stream);
void feedForwardGradient(const FeedForwardShape& shape, const FeedForwardGradients& arrays, gpu::Stream stream);
void fragmentMatrices(const FragmentMatrix* matrices, int count, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
