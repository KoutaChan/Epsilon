// 読み直し: 候補の Attention の出力 z1 で、行の局・席・牌をもう一度読む。
//
//   o = Attention(z1)               head_attention.h。補正の行は、遷移の基本のコード
//   z = ⌊z1 + (o·W_Oᵀ + b_O)⌉
//
// 和は全て遷移の中で閉じるので、同じ遷移の z はバッチの組み方に依らずビットまで同じ。W_O と b_O が 0 なら、z は z1 とビットまで同じ。
#pragma once

#include "inference/input_batch.h"
#include "inference/rule.h"

namespace prism::PRISM_RULE::transition {

// 行列は、フラグメントの順に並べた写し。
struct RereadWeights {
  Span<const uint16_t> query;    // W_q·g_q·σ [A, H]
  Span<const float> queryBias;   // [A]
  Span<const uint16_t> output;   // W_O [H, A]
  Span<const float> outputBias;  // [H]
};

struct RereadArgs {
  Span<uint16_t> transition;     // z1 を読み z を書く [遷移, H]
  Span<const uint16_t> memory;   // キーとバリュー [R, F, 2A]
  Span<const uint16_t> offsets;  // 補正 [コード, 2A]
  Span<const uint8_t> codes;     // 遷移のコード [遷移, codeWidth]
  RereadWeights weights;
  RowTable rows;
  TokenLayout layout;
  int transitions;
  int codeWidth;
  float epsilon;
  float queryScale;  // σ
};

void launchReread(const RereadArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
