// 盤の段の、牌の並べ方と、近傍の組の和の取り方。
//
// 4 局面の牌を 16 行ずつのタイルに詰める。1 つのタイルは 4 種類の牌を持ち、行は種類・局面の順に並ぶ。タイルは 3 つずつの帯に分け、帯ごとに
// kSides 本のウェーブが列を分け持つ。
//
// 集合が 3 枚以上になる組（同じ色の全て・字牌の全て・全ての牌）は、同じ集合を読む牌の答えが同じになる。これらの組の集合が全て同じ牌を系列と呼び、積は
// 帯が持つ系列ごとに 1 度だけ取って、牌の行に配る。
#pragma once

#include <cstdint>
#include <vector>

#include "backend/device.h"
#include "inference/device_memory.h"
#include "inference/rule.h"

namespace prism::PRISM_RULE::transition {

inline constexpr int kBoardChannels = 64;  // 盤の段が、牌ごとに足す値の数
inline constexpr int kBlockPositions = 4;
inline constexpr int kKindsPerTile = 16 / kBlockPositions;
inline constexpr int kBands = 3;
inline constexpr int kBandTiles = 3;
inline constexpr int kBlockTiles = kBands * kBandTiles;
inline constexpr int kBlockSlots = 16 * kBlockTiles;
inline constexpr int kSides = device::kBoardSides;  // 帯の列を分け持つウェーブの数
inline constexpr int kBlockWaves = kSides * kBands;
inline constexpr int kSumSteps = 64;  // 1 本のウェーブが受け持つ、和を取る行の並びの長さの上限（2 行ずつ）

// 共有メモリに置く、牌ごとの値の行。空の集合、牌の枠、3 枚以上の集合の和の順。
inline constexpr int kFirstSlot = 1;
inline constexpr int kFirstSum = kFirstSlot + kBlockSlots;
inline constexpr int kSums = 24;
inline constexpr int kChannelStride = kBoardChannels + 8;
inline constexpr int kChannelBytes = kChannelStride * sizeof(uint16_t);

// 帯が積を取る組のビット。牌の行に掛ける組は、行が読む牌の数（1 枚・2 枚）で分ける。
struct BandGroups {
  uint32_t all[2] = {};   // 3 つのタイルに掛ける組
  uint32_t lead[2] = {};  // 前の 2 つのタイルだけに掛ける組
  uint32_t shared = 0;    // 系列ごとに 1 度だけ掛ける組
};

// カーネルが読む計画。
struct BoardTables {
  const uint16_t* slots;
  const uint32_t* reads;
  const uint32_t* sums;
  int steps[kBlockWaves];
  int firstSum[kBlockWaves];
  BandGroups bands[kBands];
  uint64_t familyRows[kBlockTiles];
};

// 近傍の組の決まりから、ホストで 1 度だけ作る。
struct BoardPlan {
  std::vector<uint16_t> slots;  // [行の枠] → 4 局面の中の牌の番号（局面 × 牌の数 + 牌）。余りの枠は 4 局面の牌の数
  // [タイル, 組, 16] → その行が読む行の位置（共有メモリの中のバイト）。2 枚の集合は、上位 16 ビットに 2 枚目の行を持つ。牌のタイルの後に、帯ごとの
  // 系列のタイル（行は系列・局面の順）が続く。
  std::vector<uint32_t> reads;
  std::vector<uint32_t> sums;   // [ウェーブ, kSumSteps] → 足す 2 行の位置。最下位のビットが立てば、そこで集合が終わる
  int steps[kBlockWaves] = {};  // ウェーブごとの sums の長さ
  int firstSum[kBlockWaves] = {};  // ウェーブが作る和の、最初の行
  BandGroups bands[kBands];
  uint64_t familyRows[kBlockTiles] = {};  // タイルの行ごとの、配る系列のタイルの行（4 ビットずつ）

  BoardPlan();
};

// デバイスに写した計画。
class BoardPlanTables {
 public:
  explicit BoardPlanTables(gpu::Stream stream);
  const BoardTables& view() const { return view_; }

 private:
  DeviceArray<uint16_t> slots_;
  DeviceArray<uint32_t> reads_;
  DeviceArray<uint32_t> sums_;
  BoardTables view_{};
};

}  // namespace prism::PRISM_RULE::transition
