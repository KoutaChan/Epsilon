// 牌の盤の段: 牌の状態を近傍の組（tile_groups.h）ごとに足し、元の牌へ戻す。
//
//   u_t = [事実; ⌊W_d·N(y_t)⌉]                        事実は、牌の入力から作る値（board_facts.h）。入口の段だけが読む
//   y_t ← ⌊y_t + W_u·⌊relu(W_m·[Σ_{s∈G_1(t)} u_s; Σ_{s∈G_2(t)} u_s; …])⌉⌉
//
// N は RMSNorm、⌊⌉ は FP16 への最近接偶数の丸め。和は全て局面の中で閉じるので、同じ局面の y は、バッチの組み方に依らずビットで同じ。
#pragma once

#include "inference/transition/board_facts.h"
#include "inference/transition/board_plan.h"
#include "inference/width.h"

namespace prism::PRISM_RULE::transition {

// 1 段の重み。どれも、フラグメントの順に並べた写し。
struct BoardWeights {
  Span<const uint16_t> down;  // W_d·g [kBoardChannels, H]。g は正規化のゲイン。事実の行は 0
  Span<const uint16_t> mix;   // W_m [kBoardChannels, 組·kBoardChannels]
  Span<const uint16_t> up;    // W_u [H, kBoardChannels]
};

struct BoardArgs {
  BoardWeights weights;
  BoardTables tables;
  Span<uint16_t> residual;  // y [行, 牌, H]
  BoardFacts facts;         // 入口の段でなければ、cells の data が null
  int rows;
  float epsilon;
};

void launchBoard(const BoardArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
