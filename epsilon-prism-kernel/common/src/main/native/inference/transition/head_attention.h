// 遷移のクエリが、行の局・席・牌のキーを読む Attention の部品。候補の Attention と読み直しで使う。
//
//   q = ⌊r·(t·⌊σ·W_q·g_q⌉ᵀ) + σ·b_q⌉              r = 1/rms(t)、σ = scale·log₂e、g_q は正規化のゲイン
//   o = ⌊Σ_j w_j·(V_j + E_v[j]) / Σ_j w_j⌉        w_j = 2^(q·K_j + q·E_k[j])、j は行の局・席・牌の F 個、FP32
//
// q・K・V と補正 E は FP16 で、列の並びは head_rows.h。E は補正の表の行で、キーごとの行の番号は呼ぶ側が渡す。和は遷移の中で、キーの順に足す。
#pragma once

#include "inference/rule.h"
#include "inference/transition/fp16_tiles.h"
#include "inference/transition/head_rows.h"

namespace prism::PRISM_RULE::transition {

inline constexpr int kRing = 4;  // 同時に読み込んでおくキーの数

// キー 1 つ分の、ヘッドの 16 次元。キー（かバリュー）と、その補正。
struct HeadSlot {
  u32x4 key[2];
  u32x4 offset[2];

  // q·K + q·E。
  __device__ __forceinline__ float dot(const u32x4 (&query)[2]) const {
    float keyDot = 0.0f;
    float offsetDot = 0.0f;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        keyDot = half::dot(query[part][w], key[part][w], keyDot);
        offsetDot = half::dot(query[part][w], offset[part][w], offsetDot);
      }
    }
    return keyDot + offsetDot;
  }

  // sum += weight·(V + E)。
  __device__ __forceinline__ void accumulate(float weight, float (&sum)[2][8]) const {
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t own = key[part][w];
        const uint32_t more = offset[part][w];
        const uint32_t pair = half::addPairs(own, more);
        sum[part][2 * w] = fusedMultiplyAdd(weight, half::lower(pair), sum[part][2 * w]);
        sum[part][2 * w + 1] = fusedMultiplyAdd(weight, half::upper(pair), sum[part][2 * w + 1]);
      }
    }
  }
};

// 遷移 1 つのヘッド 1 つが読むキーの場所。
struct HeadKeys {
  static constexpr int kSideBytes = kAttention * sizeof(uint16_t);  // 行の、キーの側とバリューの側の幅
  static constexpr int kPartBytes = kSideBytes / 2;                 // ヘッドの前半と後半の間

  device::Buffer memory;  // K・V
  device::Buffer table;   // 補正の表
  uint32_t memoryLane;    // 行の最初のキーの、ヘッドの前半（バイト）
  uint32_t headLane;      // 表の行の、ヘッドの前半（バイト）

  // キー key と補正の行 row の読み込みを発行する。value ならバリューの側。key・value はウェーブで一様。
  __device__ __forceinline__ void issue(HeadSlot& slot, int key, uint32_t row, bool value) const {
    const int side = value ? kSideBytes : 0;
    const uint32_t offset = row * static_cast<uint32_t>(2 * kSideBytes) + headLane;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      slot.key[part] = device::loadWords(memory, memoryLane + part * kPartBytes, key * (2 * kSideBytes) + side);
      slot.offset[part] = device::loadWords(table, offset + part * kPartBytes, side);
    }
  }
};

// 遷移 1 つのキーの、補正の表の行の番号。キーは kRing 個ずつの組で数え、最後の組の余りは最後のキーを指す。動的な添字の自動配列は、1 つが
// 32 語までで、どの配列を引くかが決まっている時だけレジスタに載るので、組の前半と後半の 2 つずつを別の配列に置く。
struct KeyRows {
  static constexpr int kGroups = (kFixed + kRing - 1) / kRing;
  static_assert(kRing == 4 && kGroups * kRing == kFixed + 1, "the last slot of the last group is the only spare one");

  uint32_t front[kGroups];
  uint32_t back[kGroups];

  __device__ __forceinline__ static int key(int group, int slot) {
    return slot + 1 < kRing ? kRing * group + slot : min(kRing * group + slot, kFixed - 1);
  }
  __device__ __forceinline__ uint32_t row(int group, int slot) const {
    const uint32_t pair = slot < 2 ? front[group] : back[group];
    return slot % 2 != 0 ? pair >> 16 : pair & 0xffffu;
  }
};

// 1 つの遷移のヘッド 1 つについて、w_j = 2^(ℓ_j − max ℓ)、ℓ_j = q·K_j + q·E_k[j] とし、Σ_j w_j·(V_j + E_v[j]) を sum に置いて、
// Σ_j w_j を返す。読み込みは kRing 個先まで発行し、キーの段の終わりに、バリューの段の始めの読み込みを発行する。
__device__ __forceinline__ float attendKeys(const HeadKeys& keys, const KeyRows& rows, const u32x4 (&query)[2],
                                            float (&sum)[2][8]) {
  constexpr int kGroups = KeyRows::kGroups;
  HeadSlot ring[kRing];
  const auto issue = [&](int group, int slot, bool value) {
    keys.issue(ring[slot], KeyRows::key(group, slot), rows.row(group, slot), value);
  };
#pragma unroll
  for (int slot = 0; slot < kRing; ++slot) issue(0, slot, false);
  float first[kGroups];
  float second[kGroups];
  float third[kGroups];
  float fourth[kGroups];
  float* const weights[kRing] = {first, second, third, fourth};
  float maximum = -INFINITY;
#pragma unroll 1
  for (int group = 0; group < kGroups; ++group) {
    const bool last = group + 1 == kGroups;
    const int next = last ? 0 : group + 1;
#pragma unroll
    for (int slot = 0; slot < kRing; ++slot) {
      float logit = ring[slot].dot(query);
      if (slot + 1 == kRing) logit += last ? -INFINITY : 0.0f;  // 余りのキー
      weights[slot][group] = logit;
      maximum = fmaxf(maximum, logit);
      issue(next, slot, last);
      device::scheduleLoads();
    }
  }
  float total = 0.0f;
#pragma unroll
  for (int group = 0; group < kGroups; ++group) {
#pragma unroll
    for (int slot = 0; slot < kRing; ++slot) {
      weights[slot][group] = device::exponent2(weights[slot][group] - maximum);
      total += weights[slot][group];
    }
  }
#pragma unroll 1
  for (int group = 0; group + 1 < kGroups; ++group) {
#pragma unroll
    for (int slot = 0; slot < kRing; ++slot) {
      ring[slot].accumulate(weights[slot][group], sum);
      issue(group + 1, slot, true);
      device::scheduleLoads();
    }
  }
#pragma unroll
  for (int slot = 0; slot < kRing; ++slot) ring[slot].accumulate(weights[slot][kGroups - 1], sum);
  return total;
}

// t [Rows, H] から q を求めて inner に置く。前: t と、行の 1/rms(t) の inverse（同期の前でよい）。inverse は積の後で掛ける。weight は W_q に正規化の
// ゲインと σ を掛けた写しで、b_q には σ を掛けて足す。
template <int Rows, int Stride, int QueryStride>
__device__ __forceinline__ void projectQuery(uint16_t (&inner)[Rows][QueryStride], const uint16_t (&t)[Rows][Stride],
                                             const float (&inverse)[Rows], const Span<const uint16_t>& weight,
                                             const Span<const float>& bias, float scale, Bounds& bounds) {
  static_assert(kAttention / 16 == tile::kWaves, "every wave holds one column tile");
  constexpr int kRowTiles = Rows / 16;
  const fp16::Place at;
  const fp16::Factor<1, kHidden> factor(tile::fragmentWeights(weight, kHidden, at.row), at.wave, 0, bounds);
  f32x8 offset[1][1];
  fp16::startSums(offset, bias, scale, at.wave, at, bounds);
  tile::barrier();
  SumFragment acc[kRowTiles][1]{};
  fp16::multiplyRows(acc, t, factor, at);
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const int row = 16 * m + at.row;
    *reinterpret_cast<u32x4*>(&inner[row][at.column(at.wave)]) =
        half::scaleAdd8(f32x8(acc[m][0]), inverse[row], offset[0][0]);
  }
}

// inner の q を読み、o を同じ場所に書く。(遷移, ヘッド) の項目をスレッドに配るので、1 つの遷移のヘッドは隣り合う lane が受け持ち、キーと補正の行を
// 並んで読む。row は遷移ごとの行の番号。item(i, h, keys, query, sum) は、遷移 i のヘッド h の Σ_j w_j·(V_j + E_v[j]) を sum に置き、Σ_j w_j を返す。
template <int Rows, int Stride, class Item>
__device__ __forceinline__ void attendRows(uint16_t (&inner)[Rows][Stride], const int (&row)[Rows],
                                           const Span<const uint16_t>& memory, const Span<const uint16_t>& table,
                                           int rows, int tid, Bounds& bounds, Item item) {
  constexpr int kItems = kHeads * Rows;
  constexpr int kRounds = (kItems + tile::kThreads - 1) / tile::kThreads;
  constexpr int kKeyElements = kFixed * 2 * kAttention;  // 行のキーとバリュー
  static_assert(kItems % kWave == 0, "a wave either has an item in a round or not");
  HeadKeys keys;
  keys.memory = device::boundedBuffer(memory.data, memory.limit);
  keys.table = device::boundedBuffer(table.data, table.limit);
#pragma unroll 1
  for (int u = 0; u < kRounds; ++u) {
    const int at = tid + tile::kThreads * u;
    const int i = at / kHeads;
    if (at >= kItems || i >= rows) continue;
    const int h = at % kHeads;
    const size_t keyAt = bounds.index(static_cast<size_t>(row[i]) * kKeyElements, kKeyElements, memory.limit);
    keys.headLane = h * heads::kPart * sizeof(uint16_t);
    keys.memoryLane = static_cast<uint32_t>(keyAt * sizeof(uint16_t)) + keys.headLane;
    u32x4* const own = reinterpret_cast<u32x4*>(&inner[i][h * kHeadWidth]);
    const u32x4 query[2] = {own[0], own[1]};
    float sum[2][8]{};
    const float inverse = 1.0f / item(i, h, keys, query, sum);
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int d = 0; d < heads::kPart; ++d) sum[part][d] *= inverse;
      own[part] = half::pack8(sum[part]);
    }
  }
}

}  // namespace prism::PRISM_RULE::transition
