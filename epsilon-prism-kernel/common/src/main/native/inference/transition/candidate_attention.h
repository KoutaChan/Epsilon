// 候補の Attention: 遷移が、行の局・席・牌を読む層。
//
//   t0 = ⌊t_s + ⌊y_T[τ]·W_Eᵀ⌉⌉                  t_s は遷移の埋め込み。τ は鳴いた後に捨てる牌、なければ主牌、なければ項なし
//   o  = Attention(t0)                          head_attention.h。補正 E の行は、キーのコードの組で決まる（offset_table.h）
//   z  = mlpStage(t0, o)                        fp16_tiles.h。O 射影の和に、河の盤（river_board.h）が作った遷移ごとの W_h·h も足す
//
// ⌊⌉ は FP16 への最近接偶数の丸め。和は全て遷移の中で閉じるので、同じ遷移の z は、バッチの組み方に依らずビットで同じ。
#pragma once

#include "inference/input_batch.h"
#include "inference/transition/fp16_tiles.h"
#include "inference/transition/offset_table.h"
#include "inference/transition/river_board.h"

namespace prism::PRISM_RULE::transition {

// 行列は、フラグメントの順に並べた写し。
struct CandidateWeights {
  Span<const uint16_t> tileEntry;  // W_E [H, H]
  Span<const uint16_t> query;      // W_q·g_q·σ [A, H]
  Span<const float> queryBias;     // [A]
  fp16::MlpWeights mlp;
};

struct CandidateArgs {
  Span<const uint16_t> statics;  // t_s [遷移, H]
  Span<const uint16_t> state;    // y [トークン, H]
  Span<const uint16_t> memory;   // キーとバリュー [R, F, 2A]
  Span<uint16_t> attention;      // q と o の途中の値 [遷移, A]
  Span<uint16_t> transition;     // z [遷移, H]
  CandidateWeights weights;
  CandidateOffsets offsets;
  RiverCosts river;
  RowTable rows;
  TransitionTable tiles;
  TokenLayout layout;
  int transitions;
  int ffn;
  float epsilon;
  float queryScale;  // σ
};

void launchCandidate(const CandidateArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
