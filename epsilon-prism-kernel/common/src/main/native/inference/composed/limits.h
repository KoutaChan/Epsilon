// カーネルが受け持てる大きさ。計画が、開く時と提出の前に確かめる。
#pragma once

#include "inference/tokens.h"

namespace prism::composed {

inline constexpr int kMaxTiles = 34;   // 牌のトークンの種類
inline constexpr int kMaxFixed = 48;   // 1 行の局・席・牌のトークン
inline constexpr int kTokenTile = 16;  // Attention が 1 度に計算するトークン
inline constexpr int kRowTiles = kMaxRowTokens / kTokenTile;

inline constexpr int kRows = 48;        // MLP・候補・キーの射影の 1 タイルの行数
inline constexpr int kMaxActions = 32;  // 1 行の合法手
inline constexpr int kMaxDiscardFeatures = 8;
inline constexpr int kMaxGateFeatures = 16;
inline constexpr int kMaxRoles = 16;
inline constexpr int kEventKeyValues = 2;  // 層 2 と 2 段目

}  // namespace prism::composed
