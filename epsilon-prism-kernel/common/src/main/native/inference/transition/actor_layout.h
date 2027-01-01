#pragma once

#include "inference/rule.h"

namespace prism::PRISM_RULE::actor {

// 打つ価値（Actor）の係数の列の並び。直結の重み w [256]、最初の層の W [64, 256 + 1]、残差ブロックの A₀〜A₃ [64, 64 + 1]、出力の重み o [64] の順。行列は、
// 出力ごとに、入力の重みの後に偏りを置く。
inline constexpr int kInput = 256;
inline constexpr int kHidden = 64;  // 隠れ層の幅
inline constexpr int kLayers = 4;
inline constexpr int kLayer = kHidden * (kHidden + 1);
inline constexpr int kProjection = kInput;                            // W の始まり
inline constexpr int kBlocks = kProjection + kHidden * (kInput + 1);  // A₀ の始まり
inline constexpr int kReadout = kBlocks + kLayers * kLayer;           // o の始まり
inline constexpr int kWeights = kReadout + kHidden;

}  // namespace prism::PRISM_RULE::actor
