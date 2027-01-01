// 遷移の表現 z に、局と席の状態との積を足す段。s は相手の席、N は RMSNorm:
//
//   g = [局; 自分の席]·W_sᵀ、[p_s q_s] = 席_s·W_oᵀ
//   [a b] = N(z)·W_uᵀ + b_u、h = ⌊kRoom·Σ_s silu(a + p_s) ⊙ (b + g + q_s)/√kOpponents⌉
//   z ← ⌊kRoom·z + h·W_dᵀ⌉
//
// ⌊⌉ は FP16 への最近接偶数の丸め。g・p・q は行ごとに 1 度だけ求め、表に ⌊log₂e·p_s⌉ と ⌊g + q_s⌉ を置く。和は全て行か遷移の中で閉じるので、
// 同じ遷移の z は、バッチの組み方に依らずビットで同じ。
#pragma once

#include "inference/input_batch.h"
#include "inference/rule.h"
#include "inference/width.h"

namespace prism::PRISM_RULE::transition {

// 積を足した後の z に掛けて残す倍率。学習で育つ値を FP16 の範囲に収める。z を読む側は z の大きさで割るので、答えは変わらない。
inline constexpr float kRoom = 0.0625f;
inline constexpr int kOwnTokens = 2;  // 局と自分の席
inline constexpr int kGateSlots =
    8;  // 表の、行と積の列ごとの値の数。相手 s の [log₂e·p_s, g + q_s] を順に置き、残りは 0

// 行列は、フラグメントの順に並べた写し。W は積の幅。
struct ProductWeights {
  Span<const uint16_t> up;     // W_u·g [2W, H]。g は正規化のゲイン。a の側には log₂e も掛ける
  Span<const float> upBias;    // [2W]
  Span<const uint16_t> state;  // W_s [W, 2H]
  Span<const uint16_t> seat;   // W_o [2W, H]。p の側には log₂e を掛ける
  Span<const uint16_t> down;   // W_d·kOpponentScale/log₂e [H, W]
};

struct ProductArgs {
  int width;  // W
  ProductWeights weights;
  Span<const uint16_t> state;  // 局・席・牌の状態 [トークン, H]
  Span<uint16_t> gates;        // 行ごとの表 [行, W, kGateSlots]
  Span<uint16_t> transition;   // z [遷移, H]
  RowTable rows;
  TokenLayout layout;
  int transitions;
  float epsilon;
};

void launchStateProduct(const ProductArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
