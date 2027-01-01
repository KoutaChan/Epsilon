#pragma once

#include "training/device_lines.h"
#include "training/board_mixing.h"
#include "backend/device.h"

namespace prism::PRISM_RULE::training {
namespace {

// 配列は 2 バイトの境界にしかそろっていないことがある。
__device__ __forceinline__ u32x4 loadVector(const uint16_t* source) { return loadShorts<u32x4>(source); }
__device__ __forceinline__ void storeVector(uint16_t* target, u32x4 value) { storeShorts(target, value); }
// 全体メモリの配列の、要素 at から続く 8 値。
__device__ __forceinline__ u32x4 loadVector(const uint16_t* array, uint32_t at) { return *placeOf<u32x4>(array, at); }
__device__ __forceinline__ void storeVector(uint16_t* array, uint32_t at, u32x4 value) {
  *placeOf<u32x4>(array, at) = value;
}

// 牌の家族と、家族の始めの牌・牌の数。kFamilies 番目の家族は、全部の牌。
constexpr int kWinds = 4;
__host__ __device__ constexpr int familyOf(int tile) {
  if constexpr (kFullSuits) return tile / kRanks + (tile >= kSuited + kWinds);
  return faceOf(tile).family;
}
__host__ __device__ constexpr int familyStart(int family) {
  if constexpr (kFullSuits) {
    return family <= kSuits ? family * kRanks : family < kFamilies ? kSuited + kWinds : 0;
  }
  if (family < kSuits) return suitedToken(family, 0);
  return family == kSuits ? kSuited : family < kFamilies ? kSuited + kWinds : 0;
}
__host__ __device__ constexpr int familySize(int family) {
  if (family < kSuits) return family == 0 ? kTripleRanks : kRanks;
  return family == kSuits ? kWinds : family < kFamilies ? kHonors - kWinds : kTiles;
}

constexpr bool validFamilies() {
  int next = 0;
  for (int f = 0; f < kFamilies; ++f) {
    if (familyStart(f) != next) return false;
    for (int i = 0; i < familySize(f); ++i) {
      if (next >= kTiles || familyOf(next) != f) return false;
      if (f < kSuits && suitedToken(f, faceOf(next).rank) != next) return false;
      ++next;
    }
  }
  return next == kTiles && kLeadingTokens + next == kFixed;
}
static_assert(validFamilies());

// 牌の組の、重みの写しに並べる順。始めの kNearGroups 個の集合は 2 枚までで、牌ごとに違う。残りの集合は、同じ家族のどの牌でも同じ。
constexpr int kNearGroups = 8;
constexpr int kFamilyGroups = kTileGroups - kNearGroups;  // 家族の組の数
constexpr int kFirstUnion = 1 + kTiles;                   // 2 枚以上の集合の、最初の番号
__host__ __device__ constexpr int groupAt(int place) { return static_cast<int>(0x876a9543210ull >> (4 * place) & 15u); }

// 牌 1 枚の、組ごとの集合の番号。
struct TileGroups {
  static constexpr int kSecond = kTileGroups - 4;  // 後ろの 4 個の先頭
  u32x4 low;
  uint64_t high;

  __device__ __forceinline__ TileGroups(const uint16_t* numbers, int tile)
      : low(loadVector(numbers + tile * kTileGroups)),
        high(loadShorts<uint64_t>(numbers + tile * kTileGroups + kSecond)) {}

  __device__ __forceinline__ int operator[](int group) const {
    if (group >= 8) return static_cast<uint16_t>(high >> (16 * (group - kSecond)));
    const uint32_t pair = low[group / 2];
    return group % 2 == 0 ? pair & 0xffffu : pair >> 16;
  }
};

// 家族の和が入る集合の番号。家族の組のうち、空でない物。
__device__ __forceinline__ int familySet(const uint16_t* indices, int family) {
  const uint16_t* const numbers = indices + familyStart(family) * kTileGroups;
  int set = 0;
#pragma unroll
  for (int place = kNearGroups; place < kTileGroups; ++place) {
    const int number = numbers[groupAt(place)];
    if ((place == kTileGroups - 1) == (family >= kFamilies)) set = max(set, number);
  }
  return set;
}

}  // namespace
}  // namespace prism::PRISM_RULE::training
