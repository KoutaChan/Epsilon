#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "inference/transition/segment_layout.h"
#include "training/tensors.h"

namespace prism::PRISM_RULE::training {

// 河の盤の、捨てる牌の所を候補の残差へ足す段のパラメーター。
struct RiverCostParameters {
  LinearLayer board, seat, output;
};

// 積を足す段の形。width は積の幅。
struct ProductShape {
  int32_t width;
};

// 積を足す段のパラメーター。up は遷移の表現、state は局と自分の席の状態を並べた物、seat は相手の席の状態の射影、down は出口。
struct ProductParameters {
  LinearLayer up, state, seat, down;
  ParameterArray norm;
};

// 遷移の表現を作る 2 段の層のパラメーター。区分の表は、続いて並ぶ 1 つの配列。
struct TransitionParameters {
  LinearLayer project, tileEntry, query, keyValue, output, up, down;
  LinearLayer rereadQuery, rereadKeyValue, rereadOutput;
  ParameterArray fields, queryNorm, codeKey, codeValue, segments, ffnNorm;
  ParameterArray rereadNorm, rereadKey, rereadValue;
  ProductParameters product;
  RiverCostParameters river;
};

// 遷移の入力のフィールドの数の上限。
constexpr int kMaxTransitionFields = 20;

// 遷移の表現を作る 2 段の層の形。
struct TransitionShape {
  int transitions, rows;
  int fixed, tiles;  // 行ごとの固定のトークンの数と、その終わりに並ぶ牌の数
  int heads, ffn;
  int codes;                             // コードの種類の数
  int rowWidth, firstTransition, count;  // 行の列の幅と、遷移の始まり・遷移の数の列
  int fieldWidth, scalars, exact;        // 遷移のフィールドと、2 つの数値の配列の幅
  int mainTile, callDiscard;             // 捨てる牌を決めるフィールドの列
  int tableRows, embedded, flags;        // 埋め込みの表の行の数と、埋め込む列・2 値のまま使う列の数
  int embeddedColumns[kMaxTransitionFields], offsets[kMaxTransitionFields], flagColumns[kMaxTransitionFields];
  SegmentLayout layout;
  ProductShape product;
  int river;  // 河の盤を読む幅
};

// states [rows, fixed, 256] は BF16、fields [transitions, fieldWidth]・codes [transitions, layout.codeWidth] は U8。
// scalars は BF16、exact は FP32。ranges は行の列 [rows, rowWidth]。
struct TransitionInputs {
  const uint16_t* states;
  const uint8_t* fields;
  const uint16_t* scalars;
  const float* exact;
  const uint8_t* codes;
  const int32_t* ranges;
  RiverCells river;
};

// 遷移の表現 [transitions, 256]（BF16）を作る 2 段の層。saved と scratch は transitionMemory の大きさの領域。逆伝播は、出力の勾配から
// 固定のトークンの勾配 gradStates [rows, fixed, 256]（BF16）を書き、パラメーターの勾配を書き先の値に足す。gradLeading があれば、行の先頭の
// トークンの勾配 [rows, kLeadingTokens, 256]（FP32）も gradStates に含める。
LayerMemory transitionMemory(const TransitionShape& shape);
void transitionForward(const TransitionShape& shape, float epsilon, float scale, const TransitionParameters& parameters,
                       const TransitionInputs& inputs, void* saved, uint16_t* output, gpu::Stream stream);
void transitionBackward(const TransitionShape& shape, float epsilon, float scale,
                        const TransitionParameters& parameters, const TransitionInputs& inputs, void* saved,
                        void* scratch, const uint16_t* gradOutput, const float* gradLeading, uint16_t* gradStates,
                        gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
