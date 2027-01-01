#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "training/tensors.h"

namespace prism::PRISM_RULE::training {

// 順位ごとの基準と、手の 3 軸から各順位への係数。
constexpr int kAxes = 3;
constexpr int kRankCoefficients = (1 + kAxes) * kSeats;
// 打牌とゲートの残差の列幅。第 2・第 3 軸が先頭 2 列を使い、四麻では末尾の 1 列を飛ばす。
constexpr int kResiduals = kSeats - 1;
static_assert(kResiduals >= kAxes - 1);

// InputBlob.Composition の順。
enum class Composition : int32_t { kDiscardValue, kRiichiGate, kResponseGate, kTurnGate, kZero };

// 局の終わり方の問いの数の上限。
constexpr int kFinishQuestions = 3;

// 遷移を混ぜる区画 1 つの種類。ゲインの選び方を兼ねる。kStateCopy は、固定のトークンの状態をそのまま写す。
enum SectionKind : int32_t { kDiscardSection, kGateSection, kFinishSection, kStateCopy };

// 頭の入力の区画。混ぜる区画では first から続く count 個の遷移で、member は、比べた手なら遷移の一覧の中の始まり、ほかは -1。写す区画では
// first が固定のトークンの番号、count が先頭のトークンの勾配の番号。
struct HeadSection {
  int32_t kind, first, count, member;
};

// 合法手。composition は Composition の番号、unit は、打牌とゲートのそれぞれの中の番号、base は立直の基準の打牌の、行の中の番号、compared は
// 比べた手の番号か -1。
struct HeadAction {
  int32_t composition, kind, unit, base, compared, transition;
};

// 局面。手・比べた手・遷移の、始まりと数。比べた手の先頭は、収集で選んだ手。tally は、成績を足す組の番号。
struct HeadRow {
  int32_t action, actions, compared, comparisons, transition, transitions, tally;
};

// 頭の形。区画は、打牌・ゲートの 3 つ組・順位の係数の kLeadingTokens 個の組・終わり方の 2 つ組の順に並ぶ。moved は比べた手の遷移の数、kinds はゲートの種類の
// 数。classes は終わり方の問いごとの区分の数で、頭が無ければ全て 0。
struct HeadShape {
  int rows, transitions, actions, fixed;
  int discards, gates, compared, moved;
  int kinds, transitionFacts, actionFacts;
  int classes[kFinishQuestions];
};

// 目的関数の係数。rank と finish は、順位と終わり方の対数尤度に掛ける。share は終わり方の勾配のうち幹へ流す割合、temperature は 1 つの手の
// 中の遷移の混ぜ方の温度。start は、順位の係数の初めの値。
struct HeadObjective {
  float lambda, center, rank, finish, share, temperature;
  float start[kRankCoefficients];
};

// 学習の頭のパラメーター。
struct HeadParameters {
  LinearLayer discard, gates, placement, finish;
  ParameterArray discardNorm, discardOutput, discardExact, discardResidual, discardResidualExact;
  ParameterArray gateNorm, gateOffset, gateProjection, gateOutput, gateBias, gateExact;
  ParameterArray gateResidual, gateResidualBias, gateResidualExact;
  ParameterArray placementProjection, placementOffset, finishNorm;
};

// 頭の入力。states [rows, fixed, 256] と transitions [transitions, 256] は BF16、数値の配列は FP32。moved は比べた手の遷移の番号、weights は
// 行ごとの価値の重みと、選び方の補正。比べた手ごとに、効用 utilities、順位の分布 outcomes [compared, kSeats]、終わり方 finishes
// [compared, kFinishQuestions]。
struct HeadInputs {
  const uint16_t *states, *transitions;
  const float *transitionFacts, *actionFacts;
  const HeadSection* sections;
  const HeadAction* actions;
  const HeadRow* rows;
  const int32_t *moved, *finishes;
  const float *weights, *utilities, *outcomes;
  const float* actor;
};

// 頭の出力。transitions は遷移の表現の勾配（BF16）、leading は先頭のトークンの勾配 [rows, kLeadingTokens, 256]（FP32）。ほかは足し込む。stats は、行の組ごとの
// 成績の合計 [組, kHeadStats] で、価値の目的関数・順位の交差エントロピー・選び直しの得・終わり方の問いごとの対数尤度の順。
constexpr int kHeadStats = 3 + kFinishQuestions;
struct HeadOutputs {
  uint16_t* transitions;
  float *leading, *actor, *centers, *stats;
};

// 学習の頭の順伝播、目的関数、逆伝播。scratch は valueHeadsMemory の大きさの領域。パラメーターの勾配は、書き先の値に足す。
size_t valueHeadsMemory(const HeadShape& shape);
void valueHeads(const HeadShape& shape, float epsilon, const HeadObjective& objective, const HeadParameters& parameters,
                const HeadInputs& inputs, void* scratch, const HeadOutputs& outputs, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
