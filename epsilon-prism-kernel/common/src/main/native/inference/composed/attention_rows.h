// 行を、トークンのタイルの数で組に分ける。Attention は、組ごとに、ウェーブの数の違うワークグループで計算する。
#pragma once

#include "inference/composed/limits.h"
#include "inference/input_batch.h"

namespace prism::composed {

inline constexpr int kAttentionGroups = 4;

// 組 group の行が持つタイルの数の上限。
__host__ __device__ constexpr int attentionWaves(int group) { return 4 + 2 * group; }
static_assert(attentionWaves(kAttentionGroups - 1) == kRowTiles, "the last group holds the longest row");

// tokens 個のトークンを持つ行の組。
__host__ __device__ constexpr int attentionGroup(int tokens) {
  int group = 0;
  for (int g = 0; g + 1 < kAttentionGroups; ++g) {
    group += tokens > kTokenTile * attentionWaves(g);
  }
  return group;
}

struct RowOrderArgs {
  RowTable rows;
  Span<int32_t> order;                   // 組の順、組の中では行の順に並べた、行の番号 [行]
  int count;                             // 行の数
  int fixed;                             // 1 行の局・席・牌のトークンの数
  int groupStart[kAttentionGroups + 1];  // 組ごとの、order の中の始まり
};

void launchRowOrder(const RowOrderArgs& args, gpu::Stream stream);

}  // namespace prism::composed
