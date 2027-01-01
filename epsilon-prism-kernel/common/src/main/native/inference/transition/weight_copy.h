// 重みを公開する時に作る、行列の写し。
#pragma once

#include "inference/rule.h"
#include "inference/tokens.h"

namespace prism::PRISM_RULE::transition {

// 0 を zeros 行と、その後に行列 W [rows − zeros, columns]（BF16）を置いた行列に、列ごとの gain と全体の scale を掛け、FP16 で、フラグメントの順
// （fp16_tiles.h）に並べる。rows と columns は 16 の倍数。
struct WeightCopyArgs {
  Span<const uint16_t> weight;
  Span<uint16_t> copy;
  int rows;
  int columns;
  const float* gain;  // [columns]。無ければ null
  float scale;
  int zeros;
};

void launchWeightCopy(const WeightCopyArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
