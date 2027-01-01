// 盤の入口の段が、牌の状態と並べて読む事実。学習しない値で、牌ごとに次の順に並ぶ。
//
//   手牌の枚数 ≥ 1, 2, 3, 4   見えていない枚数 ≥ 1, 2, 3, 4   ドラの枚数/4   手牌の赤   緑一色の牌
//   席ごとの、副露の種類ごとの数。抜きドラは 4 で割る
#pragma once

#include "inference/half_precision.h"
#include "inference/transition/tile_groups.h"
#include "inference/tokens.h"

namespace prism::PRISM_RULE {

// 牌のカテゴリの列。melds からは、席ごとの副露が続く。
struct BoardColumns {
  int hand;
  int unseen;
  int dora;
  int red;
  int green;
  int melds;
};

struct BoardFacts {
  // 副露の種類。番号は、入力の列のビットの位置でもある。抜いた牌の数は、一番上のビットから続けて持つ。
  enum Meld { kChi, kPon, kKan, kNuki, kMelds };
  static constexpr bool kHasNuki = kSeats == 3;
  static constexpr int kFirstMeld = kHasNuki ? kPon : kChi;
  static constexpr int kLastMeld = kHasNuki ? kNuki : kKan;
  static constexpr int kOwn = 11;  // 副露より前の事実の数
  static constexpr int kCount = kOwn + kSeats * (kLastMeld - kFirstMeld + 1);
  static constexpr int kNukiTile = kHasNuki ? kSuited + 3 : -1;  // 北。ドラの枚数から、抜きドラとしての 1 枚を除く

  Span<const uint8_t> cells;  // [牌, width]
  int width;
  BoardColumns column;

  // 局面の並びでの番号 at の牌 tile の事実を、put(番号, 値) へ渡す。
  template <class Put>
  __device__ __forceinline__ void read(size_t at, int tile, Bounds& bounds, const Put& put) const {
    const uint8_t* own = cells.data + bounds.index(at * width, width, cells.limit);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      put(i, own[column.hand] > i ? 1.0f : 0.0f);
      put(4 + i, own[column.unseen] > i ? 1.0f : 0.0f);
    }
    put(8, (static_cast<int>(own[column.dora]) - (tile == kNukiTile ? 1 : 0)) * 0.25f);
    put(9, own[column.red]);
    put(10, own[column.green]);
    int next = kOwn;
#pragma unroll
    for (int seat = 0; seat < kSeats; ++seat) {
      const int melds = own[column.melds + seat];
#pragma unroll
      for (int kind = kFirstMeld; kind <= kLastMeld; ++kind) {
        put(next++, kind == kNuki ? (melds >> kind) * 0.25f : static_cast<float>(melds >> kind & 1));
      }
    }
  }
};

}  // namespace prism::PRISM_RULE
