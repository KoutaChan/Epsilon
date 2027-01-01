// 局・席・牌のトークンの行を射影し、バッチの行の順の配列へ直接書く部品（各層の Q・K・V と、候補の Attention・読み直しのキーとバリュー）。
//
//   out = ⌊s·(x·Wᵀ) + b⌉      s は行ごとの倍率（1/rms(x)。正規化の済んだ行なら 1）、⌊⌉ は FP16 への最近接偶数の丸め
//
// ワークグループは kRows 行を受け持ち、x（FP16）を共有メモリに 1 度だけ置く。ウェーブは出力の列のタイルを分け持ち、読んだ重みのフラグメントの
// 1 つを、全ての行のタイルに使う。左に重み、右に行を置く積なので、lane は 1 つの行の続きの 8 出力を持つ。タイルの外の行は最後の行の写し。和は全て
// 行の中で閉じるので、同じ行の結果はバッチの組み方に依らずビットまで同じ。
#pragma once

#include "inference/transition/fp16_tiles.h"
#include "inference/transition/head_rows.h"

namespace prism::projection {

using tile::kThreads;
using tile::kWaves;

inline constexpr int kRows = 64;

struct alignas(16) Tile {
  uint16_t rows[kRows][kHidden + tile::kPad];  // x
  int target[kRows];                           // 行の書く先（バッチの行の順の番号）
};
static_assert(sizeof(Tile) + sizeof(float[kRows]) <= device::kStaticSharedBytes,
              "the tile and the scale of its rows exceed the static shared memory");

// 倍率を掛けない行の、projectRows の scaleOf。
__device__ __forceinline__ float unscaled(int) { return 1.0f; }

// ワークグループの数。
inline dim3 blocks(const TokenLayout& layout) { return dim3((layout.rows * layout.fixed() + kRows - 1) / kRows); }

// ワークグループの先頭から数えた、書き込める行の上限。
__device__ __forceinline__ int remainingRows(int tokens) { return tokens - static_cast<int>(blockIdx.x) * kRows; }

// タイルの行を読んで共有メモリに置く。その前に、prepare(行, トークン, 受け持ち, 値) が、スレッドが受け持つ列（fp16::RowShare）の値を見るか、
// 書き換える。
template <class Prepare>
__device__ __forceinline__ void stageRows(Tile& shared, const Span<const uint16_t>& x, const TokenLayout& layout,
                                          Bounds& bounds, Prepare prepare) {
  constexpr int kShared = 32;  // 1 度に分け持つ行の数
  constexpr int kPasses = kRows / kShared;
  using Share = fp16::RowShare<kHidden, kShared>;
  const int tid = threadIdx.x;
  const int first = static_cast<int>(blockIdx.x) * kRows;
  const int last = min(first + kRows, layout.rows * layout.fixed()) - 1;
  const Share share(tid);
  u32x4 values[kPasses][Share::kParts];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int token = min(first + pass * kShared + share.row, last);
    share.read(values[pass], x.data + bounds.index(static_cast<size_t>(token) * kHidden, kHidden, x.limit));
  }
  if (tid < kRows) shared.target[tid] = layout.rowMajor(min(first + tid, last));
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = pass * kShared + share.row;
    prepare(row, min(first + row, last), share, values[pass]);
#pragma unroll
    for (int c = 0; c < Share::kParts; ++c) {
      *reinterpret_cast<u32x4*>(&shared.rows[row][share.column(c)]) = values[pass][c];
    }
  }
}

// 共有メモリの行を、重みの写し W [Outputs, H] で射影する。scaleOf(行) は行の倍率 s を返す。結果は、始めの rows 行について、続きの 8 列ずつ
// write(タイル内の行, 列のタイル, 8 列の組, 値) へ渡す（列は 16·列のタイル + 8·組 から。列のタイルはウェーブで一様）。
// InPlace なら、全ウェーブが入力を読み終えてから write が shared.rows を使い回す。
template <int Outputs, bool InPlace = false, class Scale, class Write>
__device__ __forceinline__ void projectRows(const Tile& shared, const Span<const uint16_t>& weight,
                                            const Span<const float>& bias, int rows, Bounds& bounds, Scale scaleOf,
                                            Write write) {
  static_assert(Outputs % (16 * kWaves) == 0, "every wave holds whole column tiles");
  constexpr int kColumns = Outputs / 16 / kWaves;
  constexpr int kRowTiles = kRows / 16;
  const fp16::Place at;
  const int own = at.wave * kColumns;
  f32x8 offset[1][kColumns];
  fp16::startSums(offset, bias, 1.0f, own, at, bounds);
  const fp16::Factor<kColumns, kHidden> factor(tile::fragmentWeights(weight, kHidden, at.row), own, 0, bounds);
  tile::barrier();
  SumFragment acc[kRowTiles][kColumns]{};
  fp16::multiplyRows(acc, shared.rows, factor, at);
  if constexpr (InPlace) tile::barrier();
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    f32x8 sums[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j) sums[j] = f32x8(acc[m][j]);
    const int row = 16 * m + at.row;
    if (row >= rows) continue;
    const float scale = scaleOf(row);
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      write(row, own + j, at.part, half::scaleAdd8(sums[j], scale, offset[0][j]));
    }
  }
}

// 正規化の済んだ行から、キーとバリュー（head_rows.h の形）を作り、memory [R, F, 2A] へ書く。同じヘッドの前半と後半が離れているので、積の結果を入力の
// タイルに並べ直し、ウェーブが行を続けて書く。
__device__ __forceinline__ void projectMemory(Tile& shared, const Span<const uint16_t>& weight,
                                              const Span<const float>& bias, const Span<uint16_t>& memory, int tokens,
                                              Bounds& bounds) {
  projectRows<kHidden, true>(shared, weight, bias, kRows, bounds, unscaled,
                             [&](int row, int columnTile, int part, const u32x4& values) {
                               const int column = heads::keyValuePlace(16 * columnTile + 8 * part);
                               tile::line(shared.rows, row, column) = values;
                             });
  tile::barrier();
  constexpr int kVectors = kHidden / 8;
  static_assert(kRows * kVectors % kThreads == 0, "the group covers full rows");
  const int rows = remainingRows(tokens);
#pragma unroll
  for (int pass = 0; pass < kRows * kVectors / kThreads; ++pass) {
    const int at = pass * kThreads + threadIdx.x;
    const int row = at / kVectors;
    if (row < rows) {
      const int column = at % kVectors * 8;
      const size_t target = bounds.index(static_cast<size_t>(shared.target[row]) * kHidden + column, 8, memory.limit);
      *reinterpret_cast<u32x4*>(memory.data + target) = tile::line(shared.rows, row, column);
    }
  }
}

}  // namespace prism::projection
