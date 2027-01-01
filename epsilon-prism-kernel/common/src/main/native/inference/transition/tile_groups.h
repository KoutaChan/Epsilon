// 牌のトークンの色と数字と、牌の近傍の組。盤の段と河の盤が、組ごとに和を取る。
#pragma once

#include "backend/device.h"
#include "inference/rule.h"

namespace prism::PRISM_RULE {

inline constexpr int kSuits = 3;
inline constexpr int kRanks = 9;
inline constexpr int kHonors = 7;
inline constexpr int kSuited = kTiles - kHonors;  // 数牌のトークンの数。その後に、風、三元の順で字牌が続く
inline constexpr int kFamilies = kSuits + 2;      // 同じ色か、同じ字牌の牌の組。3 色、風、三元の順
inline constexpr bool kFullSuits = kSuited == kSuits * kRanks;  // 偽なら、萬子は 1 と 9 だけ

// 牌の組と、その中の番号。数牌の番号は、数字 − 1。
struct TileFace {
  int family;
  int rank;
};

__host__ __device__ constexpr TileFace faceOf(int tile) {
  constexpr int kWinds = 4;
  const int honor = tile - kSuited;
  if (honor >= 0) return honor < kWinds ? TileFace{kSuits, honor} : TileFace{kSuits + 1, honor - kWinds};
  if (kFullSuits) return {tile / kRanks, tile % kRanks};
  return tile < 2 ? TileFace{0, tile * (kRanks - 1)} : TileFace{(tile - 2) / kRanks + 1, (tile - 2) % kRanks};
}

// 数牌のトークン。ルールに無い牌なら −1。
__host__ __device__ constexpr int suitedToken(int suit, int rank) {
  if (kFullSuits) return suit * kRanks + rank;
  if (suit > 0) return 2 + (suit - 1) * kRanks + rank;
  return rank == 0 ? 0 : rank == kRanks - 1 ? 1 : -1;
}

// 牌の近傍の組。
enum TileGroup {
  kSelf,
  kLeftOne,  // 同じ色で、数字が 1 つ小さい牌
  kRightOne,
  kLeftTwo,
  kRightTwo,
  kOtherSuits,   // 他の色の、同じ数字の牌
  kWholeSuit,    // 同じ色の数牌
  kHonorFamily,  // 風どうし、三元どうし
  kEveryTile,
  kLeftThree,
  kRightThree,
  kTileGroups
};

// 牌 tile の組のうち、牌 other が入る組のビット。
constexpr int groupsOf(int tile, int other) {
  const TileFace own = faceOf(tile);
  const TileFace face = faceOf(other);
  int groups = 1 << kEveryTile;
  if (tile == other) groups |= 1 << kSelf;
  if (own.family != face.family) {
    const bool sameRank = tile < kSuited && other < kSuited && own.rank == face.rank;
    return sameRank ? groups | 1 << kOtherSuits : groups;
  }
  if (tile >= kSuited) return groups | 1 << kHonorFamily;
  groups |= 1 << kWholeSuit;
  switch (face.rank - own.rank) {
    case -3:
      return groups | 1 << kLeftThree;
    case -2:
      return groups | 1 << kLeftTwo;
    case -1:
      return groups | 1 << kLeftOne;
    case 1:
      return groups | 1 << kRightOne;
    case 2:
      return groups | 1 << kRightTwo;
    case 3:
      return groups | 1 << kRightThree;
    default:
      return groups;
  }
}

}  // namespace prism::PRISM_RULE
