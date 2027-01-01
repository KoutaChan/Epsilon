#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "inference/tokens.h"

namespace prism::PRISM_RULE::training {

// 遷移の表現 input [transitions, 256]（BF16）から、遷移ごとの打つ価値を求める。weights は actor_layout.h の並びの係数。
void launchActorValues(Span<const uint16_t> input, int transitions, const float* weights, Span<float> value,
                       gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
