// 相手ごとの河の盤。相手が起こしたイベントの表現を牌ごとに集め、近くの牌と合わせて、どの相手も同じ重みで読む。盤の段の前に、牌と相手の席の残差へ
// 足し、捨てる牌の所の値は、候補の層の FFN の前の残差へ足す。N は RMSNorm、⌊⌉ は FP16 への丸め、k は相手、t は牌、g は牌の近傍の組
// （tile_groups.h）、|g| はその牌の数、τ は遷移の捨てる牌（無ければ h = 0）、s は幹の出力の相手の席:
//
//   u_e = ⌊silu(W_e·N(x_e) + b_e)⌉、s_t = ⌊W_t·N(y_t)⌉
//   v_kt = ⌊silu(Σ_g W_g·[Σ_e u_e; Σ_t' s_t']/√|g| + ⌊W_k·N(y_k)⌉ + ⌊W_r·N(y_局) + b⌉)⌉
//     e は、組 g の牌の、相手 k のイベント。t' は組 g の牌
//   y_t ← y_t + W_o·[v_kt]_k、y_k ← y_k + W_p·⌊Σ_t v_kt/√牌の種類の数⌉
//   h = ⌊Σ_k silu(W_b·v_kτ + b_b) ⊙ ⌊W_c·s_k + b_c⌉⌉、候補の残差 ← 候補の残差 + W_h·h
//
// 1 つのイベントが足す値 W_g·u_e/√|g| は、イベントの表現だけで決まる。組ごとに求めた値を、キーとバリューの表（event_table.h）と同じ番号の行に置き、
// 表にあるイベントの分は計算し直さない。リダクションは全て行か遷移の中で、決まった順に閉じるので、答えはバッチの組み方に依らずビットまで同じ。
#pragma once

#include "inference/transition/event_table.h"
#include "inference/transition/fixed_attention.h"
#include "inference/transition/river_layout.h"

namespace prism::PRISM_RULE::transition {

// 重み。行列は [出力, 入力] の行の順。
struct RiverWeights {
  Span<const float> eventNorm;      // [H]
  Span<const uint16_t> entry;       // W_e [kRiverEvent, H]
  Span<const float> entryBias;      // [kRiverEvent]
  Span<const float> tileNorm;       // [H]
  Span<const uint16_t> shared;      // W_t [kRiverTile, H]
  Span<const uint16_t> near;        // W_g を組の順に続けた物 [kRiverCell, 組·(kRiverEvent + kRiverTile)]
  Span<const float> nearBias;       // [kRiverCell]
  Span<const float> seatNorm;       // [H]
  Span<const uint16_t> seat;        // W_k [kRiverCell, H]
  Span<const float> roundNorm;      // [H]
  Span<const uint16_t> round;       // W_r [kRiverCell, H]
  Span<const uint16_t> tileOutput;  // W_o [H, kOpponents·kRiverCell]
  Span<const uint16_t> seatOutput;  // W_p [H, kRiverCell]
  Span<const uint16_t> board;       // W_b [kRiverWidth, kRiverCell]
  Span<const float> boardBias;      // [kRiverWidth]
  Span<const uint16_t> threat;      // W_c [kRiverWidth, H]
  Span<const float> threatBias;     // [kRiverWidth]
  Span<const uint16_t> output;      // W_h [H, kRiverWidth]
};

// 候補の層が残差に足す値。
struct RiverCosts {
  Span<const uint16_t> costs;   // h [遷移, kRiverWidth]
  Span<const uint16_t> output;  // W_h の、フラグメントの順に並べた写し
};

struct RiverMix {
  Span<uint16_t> residual;     // 埋め込みの残差 [トークン, H]
  Span<const RowNotes> notes;  // 行のキーの印 [行]
  MissingEvents missing;       // 表に無かったイベント。残差は、イベントの始まりからこの並びの順
  TokenLayout layout;
  int events;
  float epsilon;
};

struct RiverRead {
  Span<const uint16_t> state;  // 幹の出力 [トークン, H]
  RowTable rows;
  TransitionTable tiles;
  TokenLayout layout;
  int transitions;
};

struct RiverTables;

// 重みの写しと、提出ごとの表の置き場を持つ。
class RiverBoard {
 public:
  // rows と transitions は、1 回の提出の上限。eventRows は、キーとバリューの表の、イベントの行の数。
  RiverBoard(int rows, int transitions, int eventRows);

  // 重みの写しを作る。
  void publish(const RiverWeights& weights, gpu::Stream stream);
  // 盤を作り、牌と相手の席の残差へ足す。
  void mix(const RiverMix& args, gpu::Stream stream);
  // 遷移ごとの h を作る。
  RiverCosts read(const RiverRead& args, gpu::Stream stream);

 private:
  DeviceArray<unsigned char> tables_;  // RiverTables
  DeviceArray<uint16_t> parts_;        // イベントの値の表
  DeviceArray<uint16_t> tiles_;        // s [行, 牌]
  DeviceArray<uint16_t> seats_;        // ⌊W_k·N(y_k)⌉ [行, 相手]
  DeviceArray<uint16_t> rounds_;       // ⌊W_r·N(y_局) + b⌉ [行]
  DeviceArray<uint16_t> values_;       // v [行, 牌, kRiverRow]
  DeviceArray<uint16_t> threats_;      // ⌊W_c·s_k + b_c⌉ [行, 相手]
  DeviceArray<uint16_t> costs_;        // h [遷移]

  const RiverTables* tables() const { return reinterpret_cast<const RiverTables*>(tables_.data()); }
};

}  // namespace prism::PRISM_RULE::transition
