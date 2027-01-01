#pragma once

#include "backend/wave_tile.h"

namespace prism {

// 隣の lane（lane ^ 1）の own と自分の own から、select の 4 バイトを取り出す。select は 1 バイトに 1 つずつの番号で、0〜3 が自分の、4〜7 が隣の
// バイト。
__device__ __forceinline__ uint32_t joinNeighbors(uint32_t own, uint32_t select) {
  const uint32_t digits = (select & 0x7u) | (select >> 4 & 0x70u) | (select >> 8 & 0x700u) | (select >> 12 & 0x7000u);
  return __byte_perm(own, __shfl_xor_sync(0xffffffffu, own, 1), digits);
}

// 隣の lane と、同じ番号の要素を持ち寄る時の select。偶数の lane は 2 要素の下を、奇数の lane は上を受け持つ。
__device__ __forceinline__ uint32_t neighborSelect(int lane) { return (lane & 1) == 0 ? 0x05040100u : 0x03020706u; }

// 続きの 8 lane が、続きの 8 トークンの同じ 8 成分を 1 トークンずつ持つ時に、成分 lane & 7 の 8 トークンを返す。lane の番号の下 3 ビットと成分の
// 番号の 3 ビットを、1 ビットずつ入れ替える。
__device__ __forceinline__ cuda_tile::u32x4 transposeOctet(const cuda_tile::u32x4& own, int lane) {
  const uint32_t select = neighborSelect(lane);
  cuda_tile::u32x4 words;
#pragma unroll
  for (int w = 0; w < 4; ++w) words[w] = joinNeighbors(own[w], select);
#pragma unroll
  for (int step = 1; step < 4; step *= 2) {
    const bool last = (lane & 2 * step) != 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if ((w & step) != 0) continue;
      const uint32_t other = __shfl_xor_sync(0xffffffffu, last ? words[w] : words[w + step], 2 * step);
      if (last) {
        words[w] = other;
      } else {
        words[w + step] = other;
      }
    }
  }
  return words;
}

// lanes に含まれない lane は、相方の値を受け取る。
template <int Distance>
__device__ __forceinline__ uint32_t chooseLanes(uint32_t other, uint32_t own, uint32_t lanes) {
  static_assert(Distance == 1 || Distance == 2 || Distance == 4);
  const uint32_t partner = __shfl_xor_sync(0xffffffffu, other, Distance);
  return (lanes >> cuda_tile::tileLane()) & 1u ? own : partner;
}

}  // namespace prism
