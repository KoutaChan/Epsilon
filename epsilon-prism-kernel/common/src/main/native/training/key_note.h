#pragma once

#include "inference/relation_layout.h"
#include "training/tensors.h"
#include "backend/device.h"

namespace prism::PRISM_RULE::training {
namespace {

// 関係つき Attention の、イベントのキーの種類は、起こした席（0 は無し）× 立直との前後 × 時間の段。その前に、項の無い行と、牌の行が並ぶ。
constexpr int kOwners = kLeadingTokens, kPhases = 4, kAges = 4;
constexpr int kTileKey = 1, kFirstEventKey = 2;
static_assert(kFixed < (1 << 6) && kFirstEventKey + kOwners * kPhases * kAges <= (1 << 7));
static_assert(kSeats <= 4 && kOpponents <= kRelationOpponents);

// キーの印（トークンごとに 1 ワード）: pairs の行、keys の行、各席の最後の打牌より後か、各相手から見た牌の安全度の値（区分 6。無ければ
// kRelationEntries）。
struct KeyNote {
  uint32_t bits;

  __device__ __forceinline__ int pair() const { return bits & 63u; }
  __device__ __forceinline__ int key() const { return (bits >> 6) & 127u; }
  __device__ __forceinline__ int after(int seat) const { return (bits >> (13 + seat)) & 1u; }
  __device__ __forceinline__ int safety(int opponent) const { return (bits >> (17 + 5 * opponent)) & 31u; }

  // イベントの、起こした席（固定のトークンの番号。無ければ 0）と、牌の番号（無ければ -1）。
  __device__ __forceinline__ int owner() const { return (key() - kFirstEventKey) % kOwners; }
  __device__ __forceinline__ int tile() const { return pair() - (kLeadingTokens + 1); }

  // 安全度は最大 3 席の固定長。三麻では末尾に項なしの印を置く。
  __device__ __forceinline__ static uint32_t pack(int pair, int key, uint32_t after,
                                                  const int (&safety)[kRelationOpponents]) {
    return static_cast<uint32_t>(pair) | static_cast<uint32_t>(key) << 6 | after << 13 |
           static_cast<uint32_t>(safety[0]) << 17 | static_cast<uint32_t>(safety[1]) << 22 |
           static_cast<uint32_t>(safety[2]) << 27;
  }
};

}  // namespace
}  // namespace prism::PRISM_RULE::training
