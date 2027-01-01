#pragma once

#include "backend/accumulator_layout.h"

namespace prism::cuda_tile {

// 行列積のオペランドのうち、lane が持つ 4 ワード。ワード i は、行 lane / 4 + 8·(i % 2) の、要素 2·(lane % 4) + 8·(i / 2) とその次。
struct Bf16Fragment : u32x4 {};
struct Fp16Fragment : u32x4 {};

// 行列積の和のうち、lane が持つ 8 値。values[h][i] は、行 lane / 4 + 8·(i / 2) の、列 8h + 2·(lane % 4) + i % 2。f32x8（列 lane % 16 の、行
// 2v + lane / 16）との変換では、値を lane の間で 8 回渡すので、積を続けて足す間は変換しない。
struct SumFragment {
  float values[2][4];

  SumFragment() = default;
  __device__ __forceinline__ explicit SumFragment(const f32x8& sums) { loadAccumulator(sums, tileLane(), values); }
  __device__ __forceinline__ explicit operator f32x8() const { return storeAccumulator(values, tileLane()); }
};

// 和の全体に、ウェーブで一様な scale を掛ける。
__device__ __forceinline__ SumFragment operator*(SumFragment sum, float scale) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < 4; ++i) sum.values[h][i] *= scale;
  }
  return sum;
}

// 和の列 lane % 16 に、lane の scale を掛ける。lane と lane ^ 16 の scale は同じであること。
__device__ __forceinline__ void scaleColumns(SumFragment& sum, float scale) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float factor = __shfl_sync(0xffffffffu, scale, 8 * h + 2 * (tileLane() & 3) + i);
      sum.values[h][i] *= factor;
      sum.values[h][i + 2] *= factor;
    }
  }
}

template <bool Half>
__device__ __forceinline__ SumFragment multiplyFragments(const u32x4& a, const u32x4& b, SumFragment sum) {
#pragma unroll
  for (int h = 0; h < 2; ++h) mma16x8<Half>(a[0], a[1], a[2], a[3], b[h], b[h + 2], sum.values[h]);
  return sum;
}
__device__ __forceinline__ SumFragment mma(const Bf16Fragment& a, const Bf16Fragment& b, const SumFragment& c) {
  return multiplyFragments<false>(a, b, c);
}
__device__ __forceinline__ SumFragment mma(const Fp16Fragment& a, const Fp16Fragment& b, const SumFragment& c) {
  return multiplyFragments<true>(a, b, c);
}

// 4 ワードの番号を、coordinate との xor で入れ替える。
__device__ __forceinline__ u32x4 xorWords(const u32x4& words, int coordinate) {
  u32x4 pairs, result;
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = coordinate & 1 ? words[i ^ 1] : words[i];
#pragma unroll
  for (int i = 0; i < 4; ++i) result[i] = coordinate & 2 ? pairs[i ^ 2] : pairs[i];
  return result;
}

// lane が、行 lane % 16 の、始めの 8 要素（下の 16 lane）か次の 8 要素（上の 16 lane）を持つ時のフラグメント。
template <class Fragment>
__device__ __forceinline__ Fragment gatherFragment(const u32x4& own) {
  const int lane = tileLane();
  const u32x4 given = xorWords(own, lane >> 3);
  u32x4 taken;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    taken[i] = __shfl_sync(0xffffffffu, given[i], (lane >> 2) | ((i ^ (lane & 3)) << 3));
  }
  return Fragment{xorWords(taken, lane & 3)};
}

// 全ての lane が、行 lane % 16 の 16 要素（始めの 8 要素 low と次の 8 要素 high）を持つ時のフラグメント。
template <class Fragment>
__device__ __forceinline__ Fragment rowFragment(const u32x4& low, const u32x4& high) {
  const bool later = tileLane() >= 16;
  u32x4 own;
#pragma unroll
  for (int i = 0; i < 4; ++i) own[i] = later ? high[i] : low[i];
  return gatherFragment<Fragment>(own);
}
template <class Fragment>
__device__ __forceinline__ Fragment rowFragment(const bf16x16& row) {
  return rowFragment<Fragment>(u32x4{row[0], row[1], row[2], row[3]}, u32x4{row[4], row[5], row[6], row[7]});
}

// lane の行 lane % 16 の、始めの 8 要素 low と次の 8 要素 high が共有メモリにある時のフラグメント。
template <class Fragment>
__device__ __forceinline__ Fragment sharedFragment(const u32x4& low, const u32x4& high) {
  const u32x4* const own = tileLane() & 16 ? &high : &low;
  Fragment words;
  asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3])
      : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(own)))
      : "memory");
  return words;
}

// 行の並びからフラグメントを読む番地。lane が持つ 2 行の、自分の 2 要素のバイト位置。
struct FragmentPlace {
  uint32_t rows[2];
};
// row は、行 lane % 16 の先頭のバイト位置。
__device__ __forceinline__ FragmentPlace fragmentPlace(uint32_t row) {
  const int lane = tileLane();
  const uint32_t pair = 4 * (lane & 3);
  return {{__shfl_sync(0xffffffffu, row, lane >> 2) + pair, __shfl_sync(0xffffffffu, row, (lane >> 2) + 8) + pair}};
}
__device__ __forceinline__ FragmentPlace operator+(FragmentPlace place, uint32_t bytes) {
  return {{place.rows[0] + bytes, place.rows[1] + bytes}};
}

// 行の始めの 8 要素を low から lowAt、次の 8 要素を high から highAt だけ離れた所に置いた並びの、フラグメント。
template <class Fragment>
__device__ __forceinline__ Fragment loadFragment(BufferResource base, const FragmentPlace& low, int lowAt,
                                                 const FragmentPlace& high, int highAt) {
  return Fragment{u32x4{bufferLoad4(base, low.rows[0], lowAt), bufferLoad4(base, low.rows[1], lowAt),
                        bufferLoad4(base, high.rows[0], highAt), bufferLoad4(base, high.rows[1], highAt)}};
}

}  // namespace prism::cuda_tile
