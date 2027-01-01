#pragma once

#include "backend/axis_vectors.h"

namespace prism {

// FP32 の行列の積 sum += 左·右。ウェーブは出力の kAxisRows 行 × 64 列を、K の kAxisDepth 個ずつ累積する。lane は、右の行列の、隣り合う 2 列を持つ。
//
// 積を足す間は、lane は行 8·(lane / 8)〜 の 8 行と列 8·(lane % 8)〜 の 8 列を受け持ち、sum[4i + c] に、その i 行目の、c 番目の 2 列の和を持つ。
// 読む値の数が、積の数に比べて一番少ない形になる。
constexpr int kAxisDepth = 16;  // 1 度に累積する K の要素の数
constexpr int kAxisRows = 32;   // ウェーブ 1 つが受け持つ、出力の行の数
constexpr int kAxisPart = 4;    // 続けて読む、左の行列の値の数
constexpr int kAxisLines = 8;   // lane が受け持つ、出力の行の数

__device__ __forceinline__ void accumulate(float left, f32x2 right, f32x2& sum) {
  sum.x = fusedMultiplyAdd(left, right.x, sum.x);
  sum.y = fusedMultiplyAdd(left, right.y, sum.y);
}

// first から stride 要素おきの Count 組の、続きの kAxisPart 個の値。aligned は、どの組の番地も 16 の倍数の時に true（ウェーブで一様）。
template <int Count>
__device__ __forceinline__ void loadParts(const float* first, int stride, bool aligned, f32x4 (&parts)[Count]) {
  if (aligned) {
#pragma unroll
    for (int i = 0; i < Count; ++i) parts[i] = *reinterpret_cast<const f32x4*>(first + i * stride);
  } else {
#pragma unroll
    for (int i = 0; i < Count; ++i) {
      const float* const part = first + i * stride;
      parts[i] = f32x4{part[0], part[1], part[2], part[3]};
    }
  }
}
__device__ __forceinline__ bool alignedRows(const float* first, int stride) {
  return ((reinterpret_cast<uintptr_t>(first) | sizeof(float) * stride) & 15) == 0;
}

// K の k 番目から kAxisPart 個の、lane が受け持つ 8 列の値。右の行列の 2 列ずつを、ほかの lane から集める。
__device__ __forceinline__ void gatherColumns(const f32x2 (&right)[kAxisDepth], int k, f32x2 (&wide)[kAxisPart][4]) {
  const int source = cuda_tile::tileLane() % 8 * 4;
#pragma unroll
  for (int i = 0; i < kAxisPart; ++i) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      wide[i][c].x = cuda_tile::readLane(right[k + i].x, source + c);
      wide[i][c].y = cuda_tile::readLane(right[k + i].y, source + c);
    }
  }
}

// sum[i] += Σ_k left[i][k]·right[k]。
__device__ __forceinline__ void accumulateRows(const float* left, int stride, const f32x2 (&right)[kAxisDepth],
                                               f32x2 (&sum)[kAxisRows]) {
  const float* const own = left + cuda_tile::tileLane() / 8 * kAxisLines * stride;
  const bool aligned = alignedRows(left, stride);
#pragma unroll
  for (int k = 0; k < kAxisDepth; k += kAxisPart) {
    f32x4 rows[kAxisLines];
    f32x2 wide[kAxisPart][4];
    loadParts(own + k, stride, aligned, rows);
    gatherColumns(right, k, wide);
#pragma unroll
    for (int j = 0; j < kAxisPart; ++j) {
#pragma unroll
      for (int i = 0; i < kAxisRows; ++i) accumulate(rows[i / 4][j], wide[j][i % 4], sum[i]);
    }
  }
}

// 左の行列の、K の順に並ぶ行の kAxisRows 個ずつ。
struct LeftRows {
  const float* line;
  int stride;

  __device__ __forceinline__ LeftRows(const float* first, int stride) : line(first), stride(stride) {}
};

// sum[i] += Σ_k left[k][i]·right[k]。left は、使った行の次まで進める。
__device__ __forceinline__ void accumulateColumns(LeftRows& left, const f32x2 (&right)[kAxisDepth],
                                                  f32x2 (&sum)[kAxisRows]) {
  const int first = cuda_tile::tileLane() / 8 * kAxisLines;
  const bool aligned = alignedRows(left.line, left.stride);
#pragma unroll
  for (int k = 0; k < kAxisDepth; k += kAxisPart) {
    f32x4 low[kAxisPart], high[kAxisPart];
    f32x2 wide[kAxisPart][4];
    loadParts(left.line + first, left.stride, aligned, low);
    loadParts(left.line + first + 4, left.stride, aligned, high);
    gatherColumns(right, k, wide);
#pragma unroll
    for (int j = 0; j < kAxisPart; ++j) {
#pragma unroll
      for (int i = 0; i < kAxisRows; ++i) {
        accumulate(i < 16 ? low[j][i / 4 % 4] : high[j][i / 4 % 4], wide[j][i % 4], sum[i]);
      }
    }
    left.line += kAxisPart * left.stride;
  }
}

template <int Count>
__device__ __forceinline__ void pairRegisters(f32x2 (&)[Count]) {}

// 4 組の番号を、coordinate との xor で入れ替える。
template <int Count>
__device__ __forceinline__ void xorParts(f32x2 (&values)[4][Count], int coordinate) {
#pragma unroll
  for (int bit = 1; bit < 4; bit *= 2) {
    const bool turned = (coordinate & bit) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if ((i & bit) != 0) continue;
#pragma unroll
      for (int v = 0; v < Count; ++v) {
        const f32x2 low = values[i][v], high = values[i + bit][v];
        values[i][v] = {turned ? high.x : low.x, turned ? high.y : low.y};
        values[i + bit][v] = {turned ? low.x : high.x, turned ? low.y : high.y};
      }
    }
  }
}

// 積を足し終えた和を、lane の 2 列の、行の順に並べる。
__device__ __forceinline__ void finishSums(f32x2 (&sum)[kAxisRows]) {
  const int lane = cuda_tile::tileLane(), part = lane % 4;
  f32x2 parts[4][kAxisLines];
#pragma unroll
  for (int i = 0; i < kAxisRows; ++i) parts[i % 4][i / 4] = sum[i];
  // 行の組 r の lane は、t 回目に、2 列の組 r ^ t を渡す。受け取る lane は、行の組 part ^ t を得る。
  xorParts(parts, lane / 8);
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int source = 8 * (part ^ t) + lane / 4;
#pragma unroll
    for (int i = 0; i < kAxisLines; ++i) {
      parts[t][i].x = cuda_tile::readLane(parts[t][i].x, source);
      parts[t][i].y = cuda_tile::readLane(parts[t][i].y, source);
    }
  }
  xorParts(parts, part);
#pragma unroll
  for (int i = 0; i < kAxisRows; ++i) sum[i] = parts[i / kAxisLines][i % kAxisLines];
}

}  // namespace prism
