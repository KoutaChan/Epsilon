// MLP・射影・候補層のカーネルが共有する、タイルの転送と、フラグメントの順に並べた重みの写し。
#pragma once

#include "backend/device.h"
#include "inference/tokens.h"

namespace prism::tile {

inline constexpr int kThreads = 256;  // ワークグループのスレッド数
inline constexpr int kWaves = kThreads / kWave;
inline constexpr int kChunk = 128;  // FFN の隠れ層を区切る幅（共有メモリの列）
inline constexpr int kPad = 8;      // 共有メモリの行の余白（要素の数。行の間のバンクの衝突を避ける）

// 共有メモリのタイルの、行 row の 8 列 [column, column + 8)。共有メモリのバンクは 16 バイトずつ 8 つで、続きの 8 本のスレッドが別々のバンクに
// 当たる時だけ、1 回で読み書きできる。余白（kPad）のある行は、行ごとにバンクが 1 つずれるので、そのまま置く。余白のない行（幅が 64 列の倍数）
// は、8 列の組の番号の下 3 ビットを行の番号と xor した所に置く。どちらの置き方でも、続きのスレッドが、1 つの行の続きの組に当たる時も、続きの行の
// 同じ組に当たる時も、バンクは重ならない。
template <int Rows, int Stride>
__device__ __forceinline__ u32x4& line(uint16_t (&tile)[Rows][Stride], int row, int column) {
  if constexpr (Stride % 64 != 0) {
    return *reinterpret_cast<u32x4*>(&tile[row][column]);
  } else {
    const int group = column / 8;
    return *reinterpret_cast<u32x4*>(&tile[row][group / 8 * 64 + ((group ^ row) & 7) * 8]);
  }
}

template <int Rows, int Stride>
__device__ __forceinline__ const u32x4& line(const uint16_t (&tile)[Rows][Stride], int row, int column) {
  return line(const_cast<uint16_t (&)[Rows][Stride]>(tile), row, column);
}

// ワークグループのバリア（共有メモリの順序だけを守る）。__syncthreads はグローバルメモリのいちばん近いキャッシュも捨てるが、ここのカーネルは
// グローバルメモリの読む領域と書く領域が別なので要らない。書いてから別のウェーブが読む組には __syncthreads を使うこと。
__device__ __forceinline__ void barrier() { device::sharedBarrier(); }

// Rows 行 × Width 列のタイルで、スレッド tid が pass 回目に受け持つ 16 バイトの行（列は (tid % (Width / 8))·8 で pass に依らない）。「tid の行 +
// pass ごとの定数」と書くと、共有メモリとグローバルメモリのアドレスは 1 つの基底に定数を足すだけになる。
template <int Width, int Rows>
__device__ __forceinline__ int tileRow(int pass, int tid) {
  constexpr int kVectors = Width / 8;
  static_assert(kThreads % kVectors == 0 && Rows * kVectors % kThreads == 0,
                "the tile must split evenly over the work group");
  const int row = tid / kVectors;
  return (kVectors % kWave == 0 ? device::firstLane(row) : row) + pass * (kThreads / kVectors);
}

// グローバルメモリの行 [token0, token0 + rows) を、共有メモリの Rows 行へ 16 バイトずつ写す。タイルの外の行には、最後の行を重ねる。
template <int Width, int Rows, int Stride>
__device__ __forceinline__ void stageTile(uint16_t (&shared)[Rows][Stride], const uint16_t* __restrict__ global,
                                          size_t limit, int token0, int rows, int tid, Bounds& bounds) {
  constexpr int kVectors = Width / 8;
  constexpr int kPasses = Rows * kVectors / kThreads;
  const int col = (tid % kVectors) * 8;
  u32x4 values[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = min(tileRow<Width, Rows>(pass, tid), rows - 1);
    const size_t at = bounds.index(static_cast<size_t>(token0 + row) * Width + col, 8, limit);
    values[pass] = *reinterpret_cast<const u32x4*>(global + at);
  }
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) line(shared, tileRow<Width, Rows>(pass, tid), col) = values[pass];
}

// 共有メモリの行 [first, rows) を、グローバルメモリの行 token0 + 行 へ 16 バイトずつ写す（first はワークグループで一様）。共有メモリは先に全て読み、
// 行が埋まったタイルは分岐なしで書く。
template <int Width, int Rows, int Stride>
__device__ __forceinline__ void storeTile(uint16_t* __restrict__ global, size_t limit,
                                          const uint16_t (&shared)[Rows][Stride], int token0, int rows, int tid,
                                          Bounds& bounds, int first = 0) {
  constexpr int kVectors = Width / 8;
  constexpr int kPasses = Rows * kVectors / kThreads;
  const int col = (tid % kVectors) * 8;
  u32x4 values[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) values[pass] = line(shared, tileRow<Width, Rows>(pass, tid), col);
  const auto store = [&](int pass) {
    const size_t row = token0 + tileRow<Width, Rows>(pass, tid);
    *reinterpret_cast<u32x4*>(global + bounds.index(row * Width + col, 8, limit)) = values[pass];
  };
  if (first == 0 && rows == Rows) {
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) store(pass);
  } else {
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
      const int row = tileRow<Width, Rows>(pass, tid);
      if (row >= first && row < rows) store(pass);
    }
  }
}

// 二乗和 sum の平均に ε を足す。1/H は正確な値なので、sum·(1/H) + ε を 1 回で丸める。
template <int H>
__device__ __forceinline__ float meanPlusEpsilon(float sum, float epsilon) {
  static_assert((H & (H - 1)) == 0, "the width is a power of two");
  return fusedMultiplyAdd(sum, 1.0f / static_cast<float>(H), epsilon);
}

// 重みの写しのフラグメント。行列 W [N, K] を 16 × 16 のフラグメントに分け、K の下位・上位の 8 要素ずつに分けて続けて置く。
inline constexpr int kFragmentElements = 256;                 // フラグメント 1 つの要素の数（16 行 × K の 16 要素）
inline constexpr int kFragmentBytes = 2 * kFragmentElements;  // フラグメント 1 つのバイト数
inline constexpr int kFragmentHalfBytes =
    kFragmentBytes / 2;  // フラグメントの中で K の上位 8 要素（16 行ぶん）が始まるバイト

struct FragmentWeights {
  device::Buffer resource;
  FragmentPlace lane;  // lane が読む行の位置。位置 p の行は p·16 バイトから始まる
  int steps;           // K/16
  size_t limit;        // 写しの要素の数（境界検査つきのビルドだけが読む）
};

// 写し fragments（W は [N, k]）の位置 place を lane が読むための記述を作る。
__device__ __forceinline__ FragmentWeights fragmentWeights(const Span<const uint16_t>& fragments, int k, int place) {
  return {device::boundedBuffer(fragments.data, fragments.limit), fragmentPlace(static_cast<uint32_t>(place) * 16u),
          k / 16, fragments.limit};
}

// 列のタイル tile のステップ s0 から kSteps ステップ分のフラグメントの先頭のバイト（tile・s0 がウェーブで同じなら、ウェーブで同じ変位に置ける）。
// 境界検査つきのビルドは、kSteps ステップの範囲を列のタイルごとにここで 1 回だけ照合する（読むステップはこの範囲の中に限る）。
template <int kSteps>
__device__ __forceinline__ int fragmentBase(const FragmentWeights& w, int tile, int s0, Bounds& bounds) {
  const size_t first = (static_cast<size_t>(tile) * w.steps + s0) * kFragmentElements;
  return static_cast<int>(sizeof(uint16_t) * bounds.index(first, kSteps * kFragmentElements, w.limit));
}

}  // namespace prism::tile
