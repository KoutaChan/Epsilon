#pragma once

#include "training/bf16_vectors.h"
#include "training/device_lines.h"
#include "training/device_sum.h"
#include "training/matrix_tiles.h"
#include "inference/lane_sum.h"
#include "training/encoder_layer.h"

namespace prism::PRISM_RULE::training {
namespace {

// 層の学習の演算の部品。ワークグループは kFeedForwardRows トークンの束を受け持ち、ウェーブは出力の列のタイルを分け合う。
//
// 積の結果（C のフラグメント）の要素ごとに逆伝播が読む値は、フラグメントの並びのまま置く: [束, 列のタイル, 行のタイル, lane, 8]。同じ束と
// 列のタイルを、逆伝播でも同じウェーブが受け持つので、共有メモリを通さずに読み書きできる。
constexpr int kColumnsPerTile = 16;

template <int H>
using FeedForwardTile = matrix::MlpShared<H, kFeedForwardRows>;

template <int H>
struct alignas(16) FeedForwardGradientTile : FeedForwardTile<H> {
  // 行は、C のフラグメントの並び（16 行ごとに、偶数の 8 行、奇数の 8 行）で置く。
  float inverse[kFeedForwardRows];
  float partial[tile::kWaves][kFeedForwardRows];
  float total[kFeedForwardRows];
};

constexpr int kFeedForwardRowTiles = kFeedForwardRows / kMatrixTile;

// タイルごとの値を、ここで計算させる。後の分岐の中だけで使う値は、コンパイラが計算をその分岐まで遅らせ、計算の入力を全て持ち続ける。
template <class Value, int Rows, int Tiles>
__device__ __forceinline__ void materialize(Value (&values)[Rows][Tiles]) {
#pragma unroll
  for (int m = 0; m < Rows; ++m) {
#pragma unroll
    for (int j = 0; j < Tiles; ++j) opaque(values[m][j]);
  }
}

// lane が持つ C のフラグメントの 8 要素の、フラグメントの並びの配列の中の位置。
__device__ __forceinline__ uint32_t resultAt(int block, int columnTiles, int columnTile, int rowTile, int lane) {
  const uint32_t tile = static_cast<uint32_t>(block * columnTiles + columnTile) * kFeedForwardRowTiles + rowTile;
  return (tile * kWave + lane) * 8;
}

__device__ __forceinline__ void storeResult(const Span<uint16_t>& target, uint32_t at, u32x4 value, Bounds& bounds) {
  *placeOf<u32x4>(target, at, bounds) = value;
}

__device__ __forceinline__ u32x4 loadResult(const Span<const uint16_t>& source, uint32_t at, Bounds& bounds) {
  return *placeOf<u32x4>(source, at, bounds);
}

// SiLU の傾き σ(u)·(1 + u·(1 − σ(u)))。
__device__ __forceinline__ float siluSlope(float u) {
  const float gate = fastReciprocal(1.0f + fastExp2(u * -1.4426950408889634f));
  return gate * fusedMultiplyAdd(u, 1.0f - gate, 1.0f);
}

// 行の値 8 つを、共有メモリから読む・書く。
__device__ __forceinline__ void loadRows(const float* source, float (&values)[8]) {
  const f32x4 first = *reinterpret_cast<const f32x4*>(source);
  const f32x4 second = *reinterpret_cast<const f32x4*>(source + 4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = first[i];
    values[4 + i] = second[i];
  }
}

__device__ __forceinline__ void storeRows(float* target, const float (&values)[8]) {
  *reinterpret_cast<f32x4*>(target) = f32x4{values[0], values[1], values[2], values[3]};
  *reinterpret_cast<f32x4*>(target + 4) = f32x4{values[4], values[5], values[6], values[7]};
}

// C のフラグメントの 8 要素を、共有メモリのタイルから読む。
template <int Rows, int Stride>
__device__ __forceinline__ void loadElements(const uint16_t (&lds)[Rows][Stride], int rowTile, int half, int column,
                                             float (&values)[8]) {
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    values[v] = bf16Float(lds[rowTile * kMatrixTile + accumulatorRow(v, half)][column]);
  }
}

// C のフラグメントの 8 要素を、共有メモリのタイルから BF16 のまま読む。
template <int Rows, int Stride>
__device__ __forceinline__ u32x4 loadPacked(const uint16_t (&lds)[Rows][Stride], int rowTile, int half, int column) {
  u32x4 packed{0u, 0u, 0u, 0u};
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    packed[v >> 1] |= static_cast<uint32_t>(lds[rowTile * kMatrixTile + accumulatorRow(v, half)][column])
                      << (16 * (v & 1));
  }
  return packed;
}

// C のフラグメントの 8 要素を、共有メモリのタイルに置く。
template <int Rows, int Stride>
__device__ __forceinline__ void storeElements(uint16_t (&lds)[Rows][Stride], int rowTile, int half, int column,
                                              const u32x4& packed) {
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    lds[rowTile * kMatrixTile + accumulatorRow(v, half)][column] =
        static_cast<uint16_t>(packed[v >> 1] >> (16 * (v & 1)));
  }
}
template <int Rows, int Stride>
__device__ __forceinline__ void storeElements(uint16_t (&lds)[Rows][Stride], int rowTile, int half, int column,
                                              const RoundedVector& rounded) {
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    lds[rowTile * kMatrixTile + accumulatorRow(v, half)][column] = rounded[v];
  }
}

// 積にバイアスを足して BF16 に丸めた 8 要素。
__device__ __forceinline__ RoundedVector roundProduct(const f32x8& product, float bias) {
  float values[8];
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    values[v] = product[v] + bias;
  }
  return RoundedVector(values);
}

// タイルの積和の、スレッドの受け持ち。
struct TileThread {
  int tid, lane, wave, column, half;

  __device__ __forceinline__ explicit TileThread(int index)
      : tid(index),
        lane(index % kWave),
        wave(uniform(index / kWave)),
        column(fragmentColumnOfLane(lane)),
        half(fragmentParityOfLane(lane)) {}
};

template <int H>
struct alignas(16) StreamTile {
  uint16_t stream[kFeedForwardRows][H + tile::kPad];
};

// sum += 共有メモリの行 · 重みの列のタイル first〜first + Columns - 1。重みはフラグメントの順の写しで、K は入力の幅。
template <int Columns, int K, int Rows, int Stride>
__device__ __forceinline__ void multiply(SumFragment (&sum)[Rows / 16][Columns], const uint16_t (&rows)[Rows][Stride],
                                         const Span<const uint16_t>& weight, int first, const TileThread& at,
                                         Bounds& bounds) {
  const tile::FragmentWeights fragments = tile::fragmentWeights(weight, K, at.column);
  int base[Columns];
#pragma unroll
  for (int j = 0; j < Columns; ++j) {
    base[j] = tile::fragmentBase<K / 16>(fragments, first + j, 0, bounds);
  }
  matrix::gemmFragments<Columns, K>(sum, rows, fragments, base, at.column);
}

// 共有メモリの行の射影 ⌊x·Wᵀ + b⌉ の、列のタイル first〜first + Columns - 1。bias が空なら b は無い。
// Vector は RoundedVector か、詰めて持つ u32x4。
template <int Columns, int K, class Vector, int Rows, int Stride>
__device__ __forceinline__ void project(Vector (&result)[Rows / 16][Columns], const uint16_t (&rows)[Rows][Stride],
                                        const Span<const uint16_t>& weight, const Span<const float>& bias, int first,
                                        const TileThread& at, Bounds& bounds) {
  SumFragment product[Rows / 16][Columns] = {};
  multiply<Columns, K>(product, rows, weight, first, at, bounds);
#pragma unroll
  for (int j = 0; j < Columns; ++j) {
    const float offset = bias.data == nullptr
                             ? 0.0f
                             : matrix::load(bias.data, bias.limit, (first + j) * kMatrixTile + at.column, bounds);
#pragma unroll
    for (int m = 0; m < Rows / 16; ++m) {
      result[m][j] = roundProduct(f32x8(product[m][j]), offset);
    }
  }
}

// 射影の結果を、共有メモリの行に置く。
template <int Columns, class Vector, int Rows, int Stride>
__device__ __forceinline__ void storeTiles(uint16_t (&rows)[Rows][Stride], const Vector (&result)[Rows / 16][Columns],
                                           int first, const TileThread& at) {
#pragma unroll
  for (int m = 0; m < Rows / 16; ++m) {
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      storeElements(rows, m, at.half, (first + j) * kMatrixTile + at.column, result[m][j]);
    }
  }
}

// グローバルメモリの、幅 stride の行の列 first から続く Width 列を、共有メモリに写す。束の外の行は 0 にする。
template <int Width, int Rows, int Stride>
__device__ __forceinline__ void stageColumns(uint16_t (&lds)[Rows][Stride], const Span<const uint16_t>& source,
                                             int token0, int rows, int stride, int first, int tid, Bounds& bounds) {
  constexpr int kVectors = Width / 8;
  constexpr int kPasses = Rows * kVectors / tile::kThreads;
  const int column = tid % kVectors * 8;
  u32x4 values[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = min(matrix::tileRow<Width, Rows>(pass, tid), rows - 1);
    values[pass] = loadResult(source, static_cast<uint32_t>(token0 + row) * stride + first + column, bounds);
  }
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = matrix::tileRow<Width, Rows>(pass, tid);
    *reinterpret_cast<u32x4*>(&lds[row][column]) = row < rows ? values[pass] : u32x4{0u, 0u, 0u, 0u};
  }
}

// 共有メモリの Width 列を、幅 stride の行の列 first から書く。束の外の行は書かない。
template <int Width, int Rows, int Stride>
__device__ __forceinline__ void storeColumns(const Span<uint16_t>& target, const uint16_t (&lds)[Rows][Stride],
                                             int token0, int rows, int stride, int first, int tid, Bounds& bounds) {
  constexpr int kVectors = Width / 8;
  constexpr int kPasses = Rows * kVectors / tile::kThreads;
  const int column = tid % kVectors * 8;
  u32x4 values[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    values[pass] = *reinterpret_cast<const u32x4*>(&lds[matrix::tileRow<Width, Rows>(pass, tid)][column]);
  }
  // 行が埋まった束（ワークグループで一様）は、分岐なしで書く。
  const auto store = [&](auto whole) {
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
      const int row = matrix::tileRow<Width, Rows>(pass, tid);
      if (decltype(whole)::value || row < rows) {
        storeResult(target, static_cast<uint32_t>(token0 + row) * stride + first + column, values[pass], bounds);
      }
    }
  };
  if (rows >= Rows) {
    store(std::true_type{});
  } else {
    store(std::false_type{});
  }
}

// 共有メモリの幅 Width の行を、トークン token0 から書く。トークン first から後は、added の同じトークンの行を足した値を書く。束の外の行は書かない。
template <int Width, int Rows, int Stride>
__device__ __forceinline__ void storeSums(const Span<uint16_t>& target, const uint16_t (&lds)[Rows][Stride],
                                          const Span<const uint16_t>& added, int first, int token0, int rows, int tid,
                                          Bounds& bounds) {
  constexpr int kVectors = Width / 8;
  constexpr int kPasses = Rows * kVectors / tile::kThreads;
  const int column = tid % kVectors * 8;
  u32x4 values[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = min(matrix::tileRow<Width, Rows>(pass, tid), rows - 1);
    values[pass] = loadResult(added, static_cast<uint32_t>(token0 + row) * Width + column, bounds);
  }
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = matrix::tileRow<Width, Rows>(pass, tid);
    if (row < rows) {
      const u32x4 own = *reinterpret_cast<const u32x4*>(&lds[row][column]);
      storeResult(target, static_cast<uint32_t>(token0 + row) * Width + column,
                  token0 + row < first ? own : roundedSum(own, values[pass]), bounds);
    }
  }
}

// RMSNorm の、行の列 first からの 8 成分 ⌊(x·r)·g⌉。
__device__ __forceinline__ u32x4 normalizedVector(const u32x4& packed, const Span<const float>& gain, int first,
                                                  float r, Bounds& bounds) {
  float values[8], gains[8];
  unpack8(packed, values);
  loadRows(*placeOf<float[8]>(gain, first, bounds), gains);
#pragma unroll
  for (int v = 0; v < 8; ++v) values[v] = values[v] * r * gains[v];
  return RoundedVector(values);
}

// 共有メモリの正規化の入力を n に置き換え、n と r をグローバルメモリにも書く。4 スレッドで 1 行。
template <int H, class Args>
__device__ __forceinline__ void normalizeRows(FeedForwardTile<H>& shared, const Args& args, int token0, int rows,
                                              int tid, Bounds& bounds) {
  const int row = tid >> 2;
  if (row >= kFeedForwardRows) {
    return;
  }
  const int first = (tid & 3) * (H / 4);
  u32x4 part[H / 32];
#pragma unroll
  for (int c = 0; c < H / 32; ++c) {
    part[c] = *reinterpret_cast<const u32x4*>(&shared.stream[row][first + 8 * c]);
  }
  const float r = matrix::inverseRms<H>(part, args.shape.epsilon);
#pragma unroll
  for (int c = 0; c < H / 32; ++c) {
    part[c] = normalizedVector(part[c], args.gain, first + 8 * c, r, bounds);
    *reinterpret_cast<u32x4*>(&shared.stream[row][first + 8 * c]) = part[c];
  }
  if (row < rows) {
#pragma unroll
    for (int c = 0; c < H / 32; ++c) {
      storeResult(args.normalized, static_cast<uint32_t>(token0 + row) * H + first + 8 * c, part[c], bounds);
    }
    if ((tid & 3) == 0) {
      args.inverseRms.data[bounds.index(token0 + row, 1, args.inverseRms.limit)] = r;
    }
  }
}

// 逆伝播のタイルの行の r を、C のフラグメントの行の並びで共有メモリに置く。束の外の行は最後の行の値にする。
template <int H>
__device__ __forceinline__ void stageInverse(FeedForwardGradientTile<H>& shared, const Span<const float>& inverseRms,
                                             int token0, int rows, int tid, Bounds& bounds) {
  if (tid < kFeedForwardRows) {
    const int row = (tid & ~15) + accumulatorRow(tid & 7, (tid >> 3) & 1);
    shared.inverse[tid] = inverseRms.data[bounds.index(token0 + min(row, rows - 1), 1, inverseRms.limit)];
  }
}

// 正規化の逆伝播。sums は出力の勾配 dn。input(m, j, values) は正規化の入力、residual(m, j, values) は残差の側の勾配の、行のタイル m・列のタイル j の
// 要素を読む。レジスタを空けるために、値は持ち続けず、使う直前に読む。入力の勾配を共有メモリの stream に置き、ゲインの勾配を足す。result があれば、
// 入力の勾配をフラグメントの並びでも書く。行の和 Σ_j dn·g·x̂ は、ウェーブの 16 列、列のタイル、8 ウェーブの順に足す。
template <int H, int RowTiles, int Columns, class Input, class Residual>
__device__ __forceinline__ void normalizeGradient(FeedForwardGradientTile<H>& shared,
                                                  const SumFragment (&sums)[RowTiles][Columns], const Input& input,
                                                  const Residual& residual, const Span<const float>& gains,
                                                  const Span<float>& gradGain, const Span<uint16_t>& result, int block,
                                                  int tid, Bounds& bounds) {
  const int lane = tid % kWave;
  const int wave = uniform(tid / kWave);
  const int column = fragmentColumnOfLane(lane);
  const int half = fragmentParityOfLane(lane);
  int output[Columns];
  float gain[Columns];
  f32x8 lowered[RowTiles][Columns];
#pragma unroll
  for (int j = 0; j < Columns; ++j) {
    output[j] = (wave * Columns + j) * kMatrixTile + column;
    gain[j] = matrix::load(gains.data, gains.limit, output[j], bounds);
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) lowered[m][j] = f32x8(sums[m][j]);
  }
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
    float inverse[8];
    loadRows(&shared.inverse[m * kMatrixTile + 8 * half], inverse);
    float partial[8] = {};
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      float unit[8];
      input(m, j, unit);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        partial[v] = fusedMultiplyAdd(lowered[m][j][v] * gain[j], unit[v] * inverse[v], partial[v]);
      }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      partial[v] = tileSum(partial[v]);
    }
    if (column == 0) {
      storeRows(&shared.partial[wave][m * kMatrixTile + 8 * half], partial);
    }
    device::scheduleLoads();
  }
  tile::barrier();
  if (tid < kFeedForwardRows) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < tile::kWaves; ++w) {
      sum += shared.partial[w][tid];
    }
    shared.total[tid] = sum / static_cast<float>(H);
  }
  tile::barrier();
  float gainSums[Columns] = {};
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
    float inverse[8], mean[8];
    loadRows(&shared.inverse[m * kMatrixTile + 8 * half], inverse);
    loadRows(&shared.total[m * kMatrixTile + 8 * half], mean);
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      float unit[8], values[8];
      input(m, j, unit);
      residual(m, j, values);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const float scaled = unit[v] * inverse[v];
        gainSums[j] = fusedMultiplyAdd(lowered[m][j][v], scaled, gainSums[j]);
        const float centered = lowered[m][j][v] * gain[j] - scaled * mean[v];
        values[v] = fusedMultiplyAdd(inverse[v], centered, values[v]);
      }
      const RoundedVector rounded(values);
      storeElements(shared.stream, m, half, output[j], rounded);
      if (result.data != nullptr) {
        storeResult(result, resultAt(block, H / kColumnsPerTile, wave * Columns + j, m, lane), rounded, bounds);
      }
      device::scheduleLoads();
    }
  }
#pragma unroll
  for (int j = 0; j < Columns; ++j) {
    const float sum = gainSums[j] + swapHalves(gainSums[j]);
    if (half == 0) {
      addGlobal(gradGain.data + bounds.index(output[j], 1, gradGain.limit), sum);
    }
  }
}

}  // namespace
}  // namespace prism::PRISM_RULE::training
