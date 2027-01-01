#pragma once

#include "backend/axis_vectors.h"

namespace prism {

// FP32 の行列の積 sum += 左·右。ウェーブは出力の kAxisRows 行 × 64 列を、K の kAxisDepth 個ずつ累積する。lane は、右の行列と出力の、隣り合う 2 列を持つ。
// 左の行列の値は全ての lane で同じなので SGPR に読み、2 列に同時に掛ける（VOPD）。
constexpr int kAxisDepth = 16;  // 1 度に累積する K の要素の数
constexpr int kAxisRows = 32;   // ウェーブ 1 つが受け持つ、出力の行の数

__device__ __forceinline__ void accumulate(float left, f32x2 right, f32x2& sum) {
  sum.x = fusedMultiplyAdd(left, right.x, sum.x);
  sum.y = fusedMultiplyAdd(left, right.y, sum.y);
}

// 左の行列の値は 32 個ずつ使い、次の 32 個は、いまの値を使い始めてから読む（SGPR の読み込みは、頼んだ物が全て届くまで待つ）。2 列の積が隣り合った
// まま 1 つの命令になるように、命令の並べ替えを少しずつ区切る。
//
// sum[i] += Σ_k left[i][k]·right[k]。
__device__ __forceinline__ void accumulateRows(const float* left, int stride, const f32x2 (&right)[kAxisDepth],
                                               f32x2 (&sum)[kAxisRows]) {
  f32x16 part[2] = {loadUniform(left), loadUniform(left + stride)};
#pragma unroll
  for (int i = 0; i < kAxisRows; i += 2) {
    f32x16 next[2] = {};
#pragma unroll
    for (int k = 0; k < kAxisDepth; ++k) {
      accumulate(part[0][k], right[k], sum[i]);
      accumulate(part[1][k], right[k], sum[i + 1]);
      scheduleBoundary();
      if (k == 0 && i + 2 < kAxisRows) {
        left += 2 * stride;
        keepUniform(left);
        next[0] = loadUniform(left);
        next[1] = loadUniform(left + stride);
      }
    }
    part[0] = next[0];
    part[1] = next[1];
  }
}

// 左の行列の、K の順に並ぶ行の kAxisRows 個ずつ。次に使う行を、いつも先に読み始める。
struct LeftRows {
  const float* line;
  int stride;
  f32x16 part[2];

  __device__ __forceinline__ LeftRows(const float* first, int stride) : line(first), stride(stride) { load(part); }

  __device__ __forceinline__ void load(f32x16 (&value)[2]) const {
    value[0] = loadUniform(line);
    value[1] = loadUniform(line + 16);
  }
};

// sum[i] += Σ_k left[k][i]·right[k]。left は、使った行の次まで進める。
__device__ __forceinline__ void accumulateColumns(LeftRows& left, const f32x2 (&right)[kAxisDepth],
                                                  f32x2 (&sum)[kAxisRows]) {
#pragma unroll
  for (int k = 0; k < kAxisDepth; ++k) {
    f32x16 next[2];
#pragma unroll
    for (int i = 0; i < kAxisRows; i += 2) {
      accumulate(left.part[i / 16][i % 16], right[k], sum[i]);
      accumulate(left.part[i / 16][i % 16 + 1], right[k], sum[i + 1]);
      scheduleBoundary();
      if (i == 0) {
        left.line += left.stride;
        keepUniform(left.line);
        left.load(next);
      }
    }
    left.part[0] = next[0];
    left.part[1] = next[1];
  }
}

// 隣り合う 2 列の値を、続きの 2 つのレジスタに置かせる（2 列の積が 1 つの命令になる条件）。
template <int Count>
__device__ __forceinline__ void pairRegisters(f32x2 (&value)[Count]) {
#pragma unroll
  for (int i = 0; i < Count; ++i) opaque(value[i]);
}

// 積を足し終えた和を、lane の 2 列の、行の順に並べる。
__device__ __forceinline__ void finishSums(f32x2 (&sum)[kAxisRows]) { pairRegisters(sum); }

}  // namespace prism
