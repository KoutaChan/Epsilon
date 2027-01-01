#pragma once

#include "training/transition_layer.h"
#include "backend/device.h"

namespace prism::PRISM_RULE::training {
namespace {

// 遷移が捨てる牌の、行の固定のトークンの中の位置。捨てる牌が無ければ -1。牌のフィールドの値は、牌の番号に 1 を足した数。
__device__ __forceinline__ int heldPosition(const TransitionShape& s, const TransitionInputs& inputs, int transition) {
  const uint8_t* fields = inputs.fields + static_cast<size_t>(transition) * s.fieldWidth;
  const int discarded = fields[s.callDiscard], main = fields[s.mainTile];
  const int tile = discarded > 0 ? discarded : main;
  return tile == 0 ? -1 : s.fixed - s.tiles + tile - 1;
}

}  // namespace
}  // namespace prism::PRISM_RULE::training
