#pragma once

#include "backend/wave_tile.h"

namespace prism {

// 隣の lane（lane ^ 1）の own と自分の own から、select の 4 バイトを取り出す。コンパイラは、lane の間の移動を次の命令にまとめない。
__device__ __forceinline__ uint32_t joinNeighbors(uint32_t own, uint32_t select) {
  uint32_t value;
  asm("v_perm_b32_e64_dpp %0, %1, %1, %2 dpp8:[1,0,3,2,5,4,7,6]" : "=v"(value) : "v"(own), "v"(select));
  return value;
}

// 隣の lane と、同じ番号の要素を持ち寄る時の select。偶数の lane は 2 要素の下を、奇数の lane は上を受け持つ。
__device__ __forceinline__ uint32_t neighborSelect(int lane) { return (lane & 1) == 0 ? 0x05040100u : 0x03020706u; }

// lanes の lane には own を、ほかの lane には、相方（lane ^ Distance）の other を渡す。
template <int Distance>
__device__ __forceinline__ uint32_t chooseLanes(uint32_t other, uint32_t own, uint32_t lanes) {
  static_assert(Distance == 2 || Distance == 4, "the partner is in the same group of 8 lanes");
  uint32_t value;
  if constexpr (Distance == 2) {
    asm("v_cndmask_b32_e64_dpp %0, %1, %2, %3 dpp8:[2,3,0,1,6,7,4,5]" : "=v"(value) : "v"(other), "v"(own), "s"(lanes));
  } else {
    asm("v_cndmask_b32_e64_dpp %0, %1, %2, %3 dpp8:[4,5,6,7,0,1,2,3]" : "=v"(value) : "v"(other), "v"(own), "s"(lanes));
  }
  return value;
}

// 続きの 8 lane が、続きの 8 トークンの同じ 8 成分を 1 トークンずつ持つ時に、成分 lane & 7 の 8 トークンを返す。
__device__ __forceinline__ u32x4 transposeOctet(const u32x4& own, int lane) {
  const uint32_t select = neighborSelect(lane);
  uint32_t pairs[4], quads[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t word = own[w];
    pairs[w] = joinNeighbors(word, select);
  }
#pragma unroll
  for (int w = 0; w < 4; w += 2) {
    quads[w] = chooseLanes<2>(pairs[w + 1], pairs[w], 0x33333333u);
    quads[w + 1] = chooseLanes<2>(pairs[w], pairs[w + 1], 0xccccccccu);
  }
  return u32x4{chooseLanes<4>(quads[2], quads[0], 0x0f0f0f0fu), chooseLanes<4>(quads[3], quads[1], 0x0f0f0f0fu),
               chooseLanes<4>(quads[0], quads[2], 0xf0f0f0f0u), chooseLanes<4>(quads[1], quads[3], 0xf0f0f0f0u)};
}

}  // namespace prism
