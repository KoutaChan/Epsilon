#pragma once

#include "inference/feed_forward_tiles.h"

namespace prism::PRISM_RULE::training::matrix {

using tile::FragmentWeights;
using tile::kChunk;
using tile::kFragmentBytes;
using tile::kFragmentHalfBytes;
using tile::kPad;

// 1 回に 16 バイトずつ同じ列を読むスレッドが受け持つ行。
template <int Width, int Rows>
__device__ __forceinline__ int tileRow(int pass, int tid) {
  constexpr int kVectors = Width / 8;
  static_assert(tile::kThreads % kVectors == 0 && Rows * kVectors % tile::kThreads == 0);
  return tid / kVectors + pass * (tile::kThreads / kVectors);
}

__device__ __forceinline__ float load(const float* __restrict__ values, size_t limit, int index, Bounds& bounds) {
  return values[bounds.index(index, 1, limit)];
}

// RMSNorm の分母の二乗。幅が 2 の冪なので、逆数を掛けて ε を足すまで 1 回だけ丸める。
template <int H>
__device__ __forceinline__ float meanPlusEpsilon(float sum, float epsilon) {
  static_assert((H & (H - 1)) == 0);
  return fusedMultiplyAdd(sum, 1.0f / static_cast<float>(H), epsilon);
}

template <int H, int Rows>
struct alignas(16) MlpShared {
  static_assert(H / 2 == kChunk);
  uint16_t stream[Rows][H + kPad];
  uint16_t inner[Rows][kChunk + kPad];
};

// RMSNorm の 1/rms（4 スレッドで 1 行、統計は FP32）。スレッドは行の H/4 列を part に持つ。二乗は (c, w, lo, hi) の順に積和で足し
// （和は −0 から始めるので、最初の二乗はそのまま丸めた値になる）、隣の 2 スレッドとの xor の木で合わせる。順は行の中で固定。
template <int H>
__device__ __forceinline__ float inverseRms(const u32x4 (&part)[H / 32], float epsilon) {
  float sum = -0.0f;
#pragma unroll
  for (int c = 0; c < H / 32; ++c) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lo = bf16Float(static_cast<uint16_t>(part[c][w] & 0xffffu));
      const float hi = bf16Float(static_cast<uint16_t>(part[c][w] >> 16));
      sum = fusedMultiplyAdd(lo, lo, sum);
      sum = fusedMultiplyAdd(hi, hi, sum);
    }
  }
  sum += device::shuffleXor(sum, 1);
  sum += device::shuffleXor(sum, 2);
  return rsqrtf(meanPlusEpsilon<H>(sum, epsilon));
}

// ウェーブで同じ変位 at（バイト）にあるフラグメント（タイル積和の B）。
__device__ __forceinline__ Bf16Fragment fragmentAt(const FragmentWeights& w, int at) {
  return loadFragment<Bf16Fragment>(w.resource, w.lane, at, w.lane, at + kFragmentHalfBytes);
}

// 共有メモリの行にあるフラグメント（タイル積和の A）。row は、行 lane % 16 の 16 要素の先頭。
__device__ __forceinline__ Bf16Fragment fragmentOfRow(const uint16_t* row) {
  return sharedFragment<Bf16Fragment>(*reinterpret_cast<const u32x4*>(row), *reinterpret_cast<const u32x4*>(row + 8));
}

// 列のフラグメント j の最初のステップの B（gemmFragmentsFrom の first）。共有メモリに依らないので、呼ぶ側がバリアや epilogue より前に出せる。
template <int kColumns>
__device__ __forceinline__ void firstFragmentsAt(Bf16Fragment (&first)[kColumns], const FragmentWeights& w,
                                                 const int (&base)[kColumns]) {
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    first[j] = fragmentAt(w, base[j]);
  }
}

// acc[m][j] += A[m·16 + 行, 0:K) · W_j[ステップ 0:K/16)ᵀ。W_j は写しの列のタイルで、base[j] はその最初のステップのバイト（fragmentBase）。
// B は 2 ステップ先までを 3 組のレジスタで回す。A は各行の積の直後に次のステップを読む。
template <int kColumns, int K, int Rows, int Stride>
__device__ __forceinline__ void gemmFragmentsFrom(SumFragment (&acc)[Rows / 16][kColumns],
                                                  const uint16_t (&a)[Rows][Stride], const FragmentWeights& w,
                                                  const int (&base)[kColumns], int column,
                                                  const Bf16Fragment (&first)[kColumns]) {
  constexpr int kRowTiles = Rows / 16;
  constexpr int kSteps = K / 16;
  constexpr int kFragmentAhead = 2;
  constexpr int kRing = kFragmentAhead + 1;
  Bf16Fragment b[kRing][kColumns];
  Bf16Fragment fragments[kRowTiles];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    b[0][j] = first[j];
  }
#pragma unroll
  for (int s = 1; s < kFragmentAhead && s < kSteps; ++s) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      b[s][j] = fragmentAt(w, base[j] + s * kFragmentBytes);
    }
  }
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    fragments[m] = fragmentOfRow(&a[m * 16 + column][0]);
  }
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    if (k + kFragmentAhead < kSteps) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        b[(k + kFragmentAhead) % kRing][j] = fragmentAt(w, base[j] + (k + kFragmentAhead) * kFragmentBytes);
      }
    }
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        acc[m][j] = mma(fragments[m], b[k % kRing][j], acc[m][j]);
      }
      if (k + 1 < kSteps) {
        fragments[m] = fragmentOfRow(&a[m * 16 + column][(k + 1) * 16]);
      }
      device::scheduleLoads();
    }
  }
}

// gemmFragmentsFrom と同じ積を、最初のステップの B もその場で読んで行う。
template <int kColumns, int K, int Rows, int Stride>
__device__ __forceinline__ void gemmFragments(SumFragment (&acc)[Rows / 16][kColumns],
                                              const uint16_t (&a)[Rows][Stride], const FragmentWeights& w,
                                              const int (&base)[kColumns], int column) {
  Bf16Fragment first[kColumns];
  firstFragmentsAt(first, w, base);
  gemmFragmentsFrom<kColumns, K>(acc, a, w, base, column, first);
}

}  // namespace prism::PRISM_RULE::training::matrix
