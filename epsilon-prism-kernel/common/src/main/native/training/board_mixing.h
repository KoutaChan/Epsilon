#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "inference/transition/tile_groups.h"
#include "inference/width.h"
#include "training/tensors.h"

namespace prism::PRISM_RULE::training {

constexpr int kBoardChannels = 64;

// 空、牌 1 枚ずつ、他の 2 色の同じ数字、5 家族、全牌の順に数える。
// 三麻では 2〜8 の同じ数字の他色は 1 枚だけで、単独の牌の集合を再利用する。
constexpr int kTripleRanks = kFullSuits ? kRanks : 2;
constexpr int kBoardSetCount = 1 + kTiles + kTripleRanks * kSuits + kFamilies + 1;
constexpr int kBoardSets = (kBoardSetCount + 7) / 8 * 8;
static_assert(kBoardSetCount == (kFullSuits ? 68 : 40));
static_assert(kBoardSets == (kFullSuits ? 72 : 40));

// 盤の段の形。行ごとに固定のトークンが fixed 個並び、牌はその first 番目から続く。raw は和を取る成分のうち、入力の列から作る先頭の数（入口の
// 段だけ）。
struct BoardShape {
  int rows, fixed, first, sets, raw;
  float epsilon;
};

// 生の値の元になる、牌の入力の列（U8）の番号。melds からは席ごとに 1 列で、meldKinds のビットの種類の有無を読む。
struct BoardColumns {
  int width, hand, unseen, dora, red, green, melds, seats, meldKinds;
};

// 和の集合 sets と、[牌, 組] ごとの集合の番号 indices。mirrored は、その牌を和に含む牌の集合の番号（左右の組を入れ替えた物）。
struct BoardNeighbors {
  const uint64_t* sets;
  const uint16_t* indices;
  const uint16_t* mirrored;
};

// 順伝播の配列。input・output は [rows, fixed, 256]（牌のほかは写す）。逆伝播で使う値として、集合ごとの和 channels [rows, sets, 64]、活性化した成分
// hidden [rows·kTiles, 64]、牌の 1/rms inverseRms [rows·kTiles] を残す。重みはフラグメントの順の写しで、down [64, 256]（始めの raw 行は 0）・
// mix [64, 11·64]・up [256, 64]。
struct BoardForward {
  const uint16_t* input;
  const uint8_t* categories;
  const float* gain;
  const uint16_t *down, *mix, *up;
  uint16_t *output, *channels, *hidden;
  float* inverseRms;
};

// 逆伝播の配列。gradient [rows, fixed, 256] は、出力の勾配を受け取り、入力の勾配に書き換える。重みは、転置した行列の写し。gradHidden
// [rows·kTiles, 64] と gradLearned [rows·kTiles, 64]（後に kGradientTile 個の余白が要る）は、途中の勾配の置き場。mix と up の重みの勾配は、書き先の値に足す。
// partial [64, 256] には、down の重みとゲインの勾配を仕上げる元の和を足す（NormedGradient）。
struct BoardBackward {
  const uint16_t *input, *channels, *hidden;
  const float *inverseRms, *gain;
  const uint16_t *down, *mix, *up;
  uint16_t *gradient, *gradHidden, *gradLearned;
  float *partial, *gradMix, *gradUp;
};

void boardForward(const BoardShape& shape, const BoardColumns& columns, const BoardNeighbors& neighbors,
                  const BoardForward& arrays, gpu::Stream stream);
void boardBackward(const BoardShape& shape, const BoardNeighbors& neighbors, const BoardBackward& arrays,
                   gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
