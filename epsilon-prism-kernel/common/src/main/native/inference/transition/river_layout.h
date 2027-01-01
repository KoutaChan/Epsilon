// 相手ごとの河の盤の形。
//
// 盤のマスは、相手と牌の組。その相手のその牌のイベントの値の和 kRiverEvent 個と、牌のトークンの値 kRiverTile 個を並べ、近傍の組ごとに集めた列から、
// マスの値 kRiverCell 個を作る。
#pragma once

#include "inference/transition/tile_groups.h"

namespace prism::PRISM_RULE {

inline constexpr int kFirstRiver = 2;  // 最初の相手の席の、行の固定のトークンの中の番号
inline constexpr int kRiverEvent = 24;
inline constexpr int kRiverTile = 14;
inline constexpr int kRiverCell = 40;
inline constexpr int kRiverWidth = 48;  // 候補の層が、マスの値と相手の席の状態を掛ける幅
// 牌 1 つの、相手の順に続けて置くマスの値の幅。余りの 8 列以上は 0。
inline constexpr int kRiverRow = (kOpponents * kRiverCell + 8 + 15) / 16 * 16;

// 近傍の組の和に掛ける 1/√|g|（|g| は組の牌の数）。牌の数が牌ごとに違う組は、残りを familyScale と otherSuitsScale が掛ける。
__host__ __device__ constexpr float groupScale(int group) {
  switch (group) {
    case kOtherSuits:
      return kFullSuits ? 0.70710678118654752f : 1.0f;
    case kWholeSuit:
      return 0.33333333333333333f;
    case kEveryTile:
      return kTiles == 34 ? 0.17149858514250882f : 0.19245008972987526f;
    default:
      return 1.0f;
  }
}

__host__ __device__ constexpr float familyScale(int family) {
  if (family == kSuits) return 0.5f;
  if (family == kSuits + 1) return 0.57735026918962576f;
  return kFullSuits || family > 0 ? 1.0f : 2.1213203435596426f;  // 1 と 9 だけの萬子は 1/√2
}

// 1 と 9 だけの萬子があると、他の色の同じ数字の牌は、1 と 9 では 2 つ、ほかの数字では 1 つ。
__host__ __device__ constexpr float otherSuitsScale(int rank) {
  return kFullSuits || (rank > 0 && rank < kRanks - 1) ? 1.0f : 0.70710678118654752f;
}

}  // namespace prism::PRISM_RULE
