// FP16 のタイルの積・正規化と、MLP の段。
//
// mlpStage は次の式を計算する:
//   x1 = ⌊x + (o·Woᵀ + bo)⌉ → n = ⌊x1·⌊r⌉⌉（r = rsqrt(mean(x1²) + ε)、FP32）
//   → F を 128 か 256 列ずつ h = ⌊λ·silu(n·⌊W1·g⌉ᵀ + b1)⌉（共有メモリ）、acc += h·⌊W2/λ⌉ᵀ（FP32）→ x = ⌊x1 + (acc + b2)⌉
// g は正規化のゲイン、λ = log₂e は 2 の冪で活性を求めるための倍率で、どちらも重みの写しに掛けてある。
// 和は全て行の中で取り、K の向きの順は固定なので、行の結果はタイルの組み方にもタイルの行数にも依らずビットで同じ。
//
// 行列積は、左に重みの写し、右に値の行を置く（multiplyRows）。lane は 1 つの行の続きの 8 出力を持つので（Place）、共有メモリにもグローバルメモリにも
// 16 バイトずつ読み書きできる。共有メモリに依らない読み込み（バイアスと、積の最初のステップの重み）は、バリアの前に出す（Factor）。
#pragma once

#include "inference/exponent.h"
#include "inference/feed_forward_tiles.h"
#include "inference/half_precision.h"

namespace prism::fp16 {

using namespace prism::tile;

// 1 層の MLP の重み（局・席・牌の層と、候補の Attention の後半で共通）。行列は、フラグメントの順に並べた写し（outputLine）。
struct MlpWeights {
  Span<const uint16_t> outWeight;   // W_o [H, A]
  Span<const float> outBias;        // [H]
  Span<const uint16_t> upWeight;    // W1·g·λ [F, H]
  Span<const float> upBias;         // [F]
  Span<const uint16_t> downWeight;  // W2/λ [H, F]
  Span<const float> downBias;       // [H]
};

// 行の和の、ウェーブごとの分。
template <int Rows, bool Held>
struct PartialSums {
  float partial[kWaves][Rows];
};
template <int Rows>
struct PartialSums<Rows, false> {};

// FFN の段の inner の幅。o（H/2 列）と h（Chunks·kChunk 列）を順に置く。
template <int H, int Chunks>
constexpr int kInnerWidth = H / 2 > Chunks* kChunk ? H / 2 : Chunks * kChunk;

// o の右に、行の和の、ウェーブごとの分が入る。
template <int H, int Rows, int Chunks>
constexpr bool kHoldsSums = kInnerWidth<H, Chunks> >= H / 2 + 2 * Rows;

// 共有メモリ。stream は x → n の順に、inner は o → h の順に使い回す。行の和の、ウェーブごとの分（partialSums）は、inner の o の右が空いていれば
// そこに置き、その時は行の余白もなくす（幅 256 の 32 行 × 2 チャンクはちょうど 32 KiB で、演算器の 128 KiB に 4 組入る）。Rows は 16 の倍数で、
// RMSNorm（4 スレッドで 1 行）の受け持ちがウェーブの境界で切れる数。
template <int H, int Rows, int Chunks = 1>
struct alignas(16) MlpShared : PartialSums<Rows, !kHoldsSums<H, Rows, Chunks>> {
  static_assert(Chunks == 1 || Chunks == 2, "unsupported number of FFN chunks per tile");
  static_assert(Rows % 16 == 0 && 4 * Rows <= kThreads && 4 * Rows % kWave == 0, "unsupported tile rows");
  static constexpr bool kDense = kHoldsSums<H, Rows, Chunks>;
  alignas(16) uint16_t stream[Rows][H + (kDense ? 0 : kPad)];
  uint16_t inner[Rows][kInnerWidth<H, Chunks> + (kDense ? 0 : kPad)];

  // ウェーブ wave の分の、行の和の並び。inner に o がある間だけ使える。
  __device__ __forceinline__ float* partialSums(int wave) {
    if constexpr (kDense) {
      return reinterpret_cast<float*>(&inner[wave][H / 2]);
    } else {
      return this->partial[wave];
    }
  }
};

// 左に重み、右に値の行を置く積（multiplyRows）での、lane の受け持ち。行のタイル m の行 16·m + row の、列のタイル t の column(t) から続く 8 列を持つ。
struct Place {
  int wave;  // ウェーブで一様
  int part;
  int row;

  __device__ __forceinline__ Place()
      : wave(device::firstLane(threadIdx.x / kWave)), part(threadIdx.x % kWave >> 4), row(threadIdx.x & 15) {}

  __device__ __forceinline__ int column(int tile) const { return 16 * tile + 8 * part; }
};

// 共有メモリのタイルの、列のタイル first から続く、lane の受け持ちの 8 列ずつ。
template <int RowTiles, int Columns, int Rows, int Stride>
__device__ __forceinline__ void readOwn(u32x4 (&own)[RowTiles][Columns], const uint16_t (&tile)[Rows][Stride],
                                        const Place& at, int first) {
  static_assert(Rows == 16 * RowTiles, "the lanes of a wave cover every row");
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      own[m][j] = line(tile, 16 * m + at.row, at.column(first + j));
    }
  }
}

template <int RowTiles, int Columns, int Rows, int Stride>
__device__ __forceinline__ void writeOwn(uint16_t (&tile)[Rows][Stride], const u32x4 (&own)[RowTiles][Columns],
                                         const Place& at, int first) {
  static_assert(Rows == 16 * RowTiles, "the lanes of a wave cover every row");
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      line(tile, 16 * m + at.row, at.column(first + j)) = own[m][j];
    }
  }
}

// グローバルメモリの行 [row0, row0 + rows)（Width 列、rows ≥ 1）の、受け持ちの 8 列ずつを読む。タイルの外の行は最後の行に寄せる。
template <int Width, int RowTiles, int Columns>
__device__ __forceinline__ void loadOwn(u32x4 (&own)[RowTiles][Columns], const uint16_t* __restrict__ global,
                                        size_t limit, const Place& at, int row0, int rows, Bounds& bounds) {
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
    const size_t row = row0 + min(16 * m + at.row, rows - 1);
    const uint16_t* const line = global + bounds.index(row * Width, Width, limit);
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      own[m][j] = *reinterpret_cast<const u32x4*>(line + at.column(at.wave * Columns + j));
    }
  }
}

// グローバルメモリの行 [row0, row0 + rows)（Width 列）の、受け持ちの 8 列ずつに書く。rows がタイルの行より少なければ、残りは書かない。
template <int Width, int RowTiles, int Columns>
__device__ __forceinline__ void storeOwn(uint16_t* __restrict__ global, size_t limit,
                                         const u32x4 (&own)[RowTiles][Columns], const Place& at, int row0, int rows,
                                         Bounds& bounds) {
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
    const int row = 16 * m + at.row;
    if (row >= rows) continue;
    uint16_t* const line = global + bounds.index(static_cast<size_t>(row0 + row) * Width, Width, limit);
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      *reinterpret_cast<u32x4*>(line + at.column(at.wave * Columns + j)) = own[m][j];
    }
  }
}

// 続きの 8 列の scale 倍。
__device__ __forceinline__ f32x8 loadLine(const Span<const float>& values, float scale, int column, Bounds& bounds) {
  const auto* source = reinterpret_cast<const f32x4*>(values.data + bounds.index(column, 8, values.limit));
  const f32x4 half[2] = {source[0], source[1]};
  f32x8 line;
#pragma unroll
  for (int v = 0; v < 8; ++v) line[v] = roundedMultiply(scale, half[v / 4][v % 4]);
  return line;
}

// RMSNorm の 1/rms（統計は FP32）。行は続きの H / (8·Parts) スレッドが分け持ち、スレッドは FP16 の 8·Parts 列を part に持つ。隣のスレッドとの
// xor の木で合わせるので、行を分け持つスレッドは全て有効であること。
template <int H, int Parts>
__device__ __forceinline__ float inverseRms(const u32x4 (&part)[Parts], float epsilon) {
  constexpr int kShare = H / (8 * Parts);
  static_assert(H == kShare * 8 * Parts && (kShare == 4 || kShare == 8), "four or eight threads share a row");
  float sum = 0.0f;
#pragma unroll
  for (int c = 0; c < Parts; ++c) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t pair = part[c][w];
      sum = half::dot(pair, pair, sum);
    }
  }
  sum += exchange<1>(sum);
  sum += exchange<2>(sum);
  if constexpr (kShare == 8) sum += exchange<4>(sum);
  return rsqrtf(meanPlusEpsilon<H>(sum, epsilon));
}

// Rows 行のタイルの RMSNorm での、スレッドの受け持ち。1 行を続きの kLanes 本で分け持ち、スレッドは 8 列の組を 8·kLanes 列おきに kParts 個持つ。
// 1 回の読み書きでは続きのスレッドが続きの 8 列に当たるので、共有メモリのバンクが重ならず、グローバルメモリの同じ行をまとめて読み書きする。
template <int H, int Rows>
struct RowShare {
  static constexpr int kLanes = 8 * Rows <= kThreads ? 8 : 4;
  static constexpr int kParts = H / 8 / kLanes;  // スレッドが持つ、8 列ずつの組の数

  int row;
  int place;  // 行を分け持つスレッドの中の番号

  __device__ __forceinline__ explicit RowShare(int tid) : row(tid / kLanes), place(tid % kLanes) {}

  // 行を持つか。ウェーブで一様（48 行なら、ウェーブ 6・7 は行を持たない）。
  __device__ __forceinline__ bool held() const { return kLanes * Rows == kThreads || row < Rows; }

  // 組 part の最初の列。
  __device__ __forceinline__ int column(int part) const { return 8 * (place + kLanes * part); }

  // 行の先頭 source から、受け持ちの列を読む。
  __device__ __forceinline__ void read(u32x4 (&part)[kParts], const uint16_t* __restrict__ source) const {
#pragma unroll
    for (int c = 0; c < kParts; ++c) part[c] = *reinterpret_cast<const u32x4*>(source + column(c));
  }

  // 共有メモリのタイルから、受け持ちの列を読む。
  template <int Stride>
  __device__ __forceinline__ void read(u32x4 (&part)[kParts], const uint16_t (&tile)[Rows][Stride]) const {
    static_assert(Stride >= H && Stride % 8 == 0, "MLP rows must hold aligned vectors");
#pragma unroll
    for (int c = 0; c < kParts; ++c) part[c] = line(tile, row, column(c));
  }

  // グローバルメモリの行 [token0, token0 + rows) から、受け持ちの列を読む。タイルの外の行は最後の行に寄せる。
  __device__ __forceinline__ void read(u32x4 (&part)[kParts], const uint16_t* __restrict__ global, size_t limit,
                                       int token0, int rows, Bounds& bounds) const {
    read(part, global + bounds.index(static_cast<size_t>(token0 + min(row, rows - 1)) * H, H, limit));
  }

  // 共有メモリのタイルの、受け持ちの列に書く。
  template <int Stride>
  __device__ __forceinline__ void write(uint16_t (&tile)[Rows][Stride], const u32x4 (&part)[kParts]) const {
    static_assert(Stride >= H && Stride % 8 == 0, "MLP rows must hold aligned vectors");
#pragma unroll
    for (int c = 0; c < kParts; ++c) line(tile, row, column(c)) = part[c];
  }
};

// グローバルメモリの行 [token0, token0 + rows) を読み、行の 1/rms を掛けて共有メモリに置く（FP16）。ゲインは掛けないので、行に掛ける重みの写しに
// 掛けておく。
template <int H, int Rows, int Stride>
__device__ __forceinline__ void stageScaledTile(uint16_t (&shared)[Rows][Stride], const uint16_t* __restrict__ global,
                                                size_t limit, int token0, int rows, float epsilon, int tid,
                                                Bounds& bounds) {
  using Share = RowShare<H, Rows>;
  const Share share(tid);
  if (!share.held()) return;
  u32x4 part[Share::kParts];
  share.read(part, global, limit, token0, rows, bounds);
  const float r = inverseRms<H>(part, epsilon);
#pragma unroll
  for (int c = 0; c < Share::kParts; ++c) part[c] = half::scale8(part[c], r);
  share.write(shared, part);
}

// 写しのフラグメントの中の行の順。位置 place には、列のタイルの outputLine(place) 番目の出力の重みを置く。左に重み、右に値の行を置く積では、
// 結果の要素 v が、値の行 lane & 15 の 8·(lane >> 4) + v 番目の出力になるので、続きの 8 出力をまとめて読み書きできる。
__host__ __device__ constexpr int outputLine(int place) { return place % 2 * 8 + place / 2; }

// 行列 W [N, K] の写しは、行 16·c + outputLine(p) の要素 k を [列のタイル c][ステップ k/16][半分 (k/8) % 2][位置 p][k % 8] に置く。フラグメント
// （列のタイル c、ステップ s）は (c·K/16 + s)·512 バイトから続く 512 バイト。位置 p の、K の下位 8 要素は p·16 バイトから、上位 8 要素は
// 256 + p·16 バイトから始まる。どの lane がどの要素を読むかは、loadFragment が GPU ごとに決める。
//
// ウェーブで同じ変位 at（バイト）から step 番目のフラグメント。先読みは 4 KiB ごとに同じ起点を使い、展開したループの変位を、読み込み命令の 12 ビットの
// 即値に収める。
__device__ __forceinline__ Fp16Fragment fragmentAt(const FragmentWeights& w, int at, int step = 0) {
  constexpr int kPageBytes = 1 << 12;
  constexpr int kStepsPerPage = kPageBytes / kFragmentBytes;
  const int base = at + (step / kStepsPerPage) * kPageBytes;
  const FragmentPlace low = w.lane + (step % kStepsPerPage) * kFragmentBytes;
  return loadFragment<Fp16Fragment>(w.resource, low, base, low + kFragmentHalfBytes, base);
}

// 続けて読む fragmentAt に渡す記述。lane の位置を前の積の物と別の値にして、変位を足した番地が積をまたいで共有され、ステップの数だけのレジスタに残るのを
// 防ぐ（続けて読む命令の即値に入る）。
__device__ __forceinline__ FragmentWeights separateLane(FragmentWeights w) {
  device::recomputeAddress(w.lane);
  return w;
}

// 積 multiplyRows の左に置く重み W の、列のタイル Columns 個（tile から stride おき）と、K の向きのステップ [step, step + K/16)。最初のステップは
// 作る時に読み始めるので、同期の前に作っておくと、届くのを待つ間に同期できる。
template <int Columns, int K>
struct Factor {
  FragmentWeights weights;
  int base[Columns];  // 列のタイルごとの、最初のステップのバイト
  Fp16Fragment first[Columns];

  __device__ __forceinline__ Factor(const FragmentWeights& copy, int tile, int step, Bounds& bounds, int stride = 1)
      : weights(copy) {
    const FragmentWeights own = separateLane(weights);
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      base[j] = fragmentBase<K / 16>(weights, tile + j * stride, step, bounds);
      first[j] = fragmentAt(own, base[j]);
    }
  }
};

// multiplyRows が重みを先に読んでおくステップの数。1 ステップの積 products が多いほど、累積と重みがレジスタを占めるので、浅くする。
__host__ __device__ constexpr int weightsAhead(int products) { return products <= 4 ? 3 : products <= 8 ? 2 : 1; }

// acc[m][j] += W_j·A[m·16 + 行, 0:K)ᵀ。左に重みの写し（列のタイル j）、右に共有メモリの行を置く。acc[m][j] の要素 v は、行 m·16 + at.row の、
// 列のタイル j の 8·part + v 番目の出力になる。K のループは全て展開する。重みは kAhead ステップ先まで読んでおき、行は、使った積の直後に次の
// ステップの分を読む（使うまでに残りの行のタイルの積が入る）。device::scheduleLoads で区切らないと、コンパイラーが読み込みを使う直前へ寄せ、
// ステップごとに全ての読み込みの完了を待って止まる。
template <int Columns, int K, int RowTiles, int Rows, int Stride>
__device__ __forceinline__ void multiplyRows(SumFragment (&acc)[RowTiles][Columns], const uint16_t (&a)[Rows][Stride],
                                             const Factor<Columns, K>& factor, const Place& at) {
  static_assert(Rows == 16 * RowTiles, "the sums cover every row");
  constexpr int kSteps = K / 16;
  constexpr int kAhead = weightsAhead(RowTiles * Columns);
  constexpr int kRing = kAhead + 1;
  const FragmentWeights own = separateLane(factor.weights);
  const auto row = [&](int m, int step) {
    return sharedFragment<Fp16Fragment>(line(a, m * 16 + at.row, step * 16), line(a, m * 16 + at.row, step * 16 + 8));
  };
  Fp16Fragment weights[kRing][Columns];
  Fp16Fragment values[RowTiles];
#pragma unroll
  for (int j = 0; j < Columns; ++j) weights[0][j] = factor.first[j];
#pragma unroll
  for (int s = 1; s < kAhead && s < kSteps; ++s) {
#pragma unroll
    for (int j = 0; j < Columns; ++j) weights[s][j] = fragmentAt(own, factor.base[j], s);
  }
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) values[m] = row(m, 0);
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    if (k + kAhead < kSteps) {
#pragma unroll
      for (int j = 0; j < Columns; ++j) weights[(k + kAhead) % kRing][j] = fragmentAt(own, factor.base[j], k + kAhead);
    }
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
      for (int j = 0; j < Columns; ++j) acc[m][j] = mma(weights[k % kRing][j], values[m], acc[m][j]);
      if (k + 1 < kSteps) values[m] = row(m, k + 1);
      device::scheduleLoads();
    }
  }
}

// 累積を、バイアスの列のタイル [tile, tile + Columns) の scale 倍から始める。
template <class Sum, int RowTiles, int Columns>
__device__ __forceinline__ void startSums(Sum (&acc)[RowTiles][Columns], const Span<const float>& bias, float scale,
                                          int tile, const Place& at, Bounds& bounds) {
#pragma unroll
  for (int j = 0; j < Columns; ++j) {
    const Sum line(loadLine(bias, scale, at.column(tile + j), bounds));
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) acc[m][j] = line;
  }
}

// 射影の列を、そのままの順に置く。
struct ColumnOrder {
  __device__ __forceinline__ static int place(int column) { return column; }
};

// タイルの行 t（FP16、H 列）の射影 ⌊t·Wᵀ + b⌉（Outputs 列）を t の上に書く。続きの 8 列の置き場所は Order が決める。前: stream に t（同期の前で
// よい）。後: stream に射影（同期済み）。重みは、フラグメントの順に並べた写し（W [Outputs, H]）。
template <int H, int Outputs, class Order, int Rows, int Stride>
__device__ __forceinline__ void projectTile(uint16_t (&stream)[Rows][Stride], const Span<const uint16_t>& weight,
                                            const Span<const float>& bias, Bounds& bounds) {
  static_assert(Stride >= H && Stride >= Outputs && Stride % 8 == 0, "MLP rows must hold aligned vectors");
  static_assert(Outputs % (16 * kWaves) == 0, "every wave holds whole column tiles");
  constexpr int kColumns = Outputs / 16 / kWaves;
  constexpr int kRowTiles = Rows / 16;
  const Place at;
  const int own = at.wave * kColumns;
  SumFragment acc[kRowTiles][kColumns];
  startSums(acc, bias, 1.0f, own, at, bounds);
  const Factor<kColumns, H> factor(fragmentWeights(weight, H, at.row), own, 0, bounds);
  barrier();
  multiplyRows(acc, stream, factor, at);
  u32x4 values[kRowTiles][kColumns];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const f32x8 sums(acc[m][j]);
#pragma unroll
      for (int w = 0; w < 4; ++w) values[m][j][w] = half::pack(sums[2 * w], sums[2 * w + 1]);
    }
  }
  barrier();
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      line(stream, m * 16 + at.row, Order::place(at.column(own + j))) = values[m][j];
    }
  }
  barrier();
}

// 隠れ層は log₂e 倍（kLog2e）で持つ。上げ射影の写しに log₂e を掛け、下げ射影の写しを log₂e で割ってあるので、上げ射影の累積は
// t' = t·log₂e で、h' = silu(t)·log₂e = t' / (1 + 2^(−t')) になる。
__device__ __forceinline__ u32x4 activateHidden(const f32x8& scaled) {
  float hidden[8];
#pragma unroll
  for (int v = 0; v < 8; ++v) hidden[v] = scaled[v] * fastReciprocal(1.0f + fastExp2(-scaled[v]));
  return half::pack8(hidden);
}

// FFN の列 [first, first + 128·Tiles)。前: stream に n（同期の前でよい）。inner は、全てのウェーブが同期までに読み終える。後: down に h·W2ᵀ を
// 足してある。
template <int Tiles, int H, int Rows, int Chunks, int RowTiles, int Columns>
__device__ __forceinline__ void ffnColumns(SumFragment (&down)[RowTiles][Columns], MlpShared<H, Rows, Chunks>& shared,
                                           const MlpWeights& w, const FragmentWeights& upWeight,
                                           const FragmentWeights& downWeight, int first, const Place& at,
                                           Bounds& bounds) {
  const int own = first / 16 + at.wave * Tiles;
  SumFragment up[RowTiles][Tiles];
  startSums(up, w.upBias, kLog2e, own, at, bounds);
  const Factor<Tiles, H> raise(upWeight, own, 0, bounds);
  barrier();
  multiplyRows(up, shared.stream, raise, at);
  const Factor<Columns, Tiles * kChunk> lower(downWeight, at.wave * Columns, first / 16, bounds);
  u32x4 hidden[RowTiles][Tiles];
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < Tiles; ++j) hidden[m][j] = activateHidden(f32x8(up[m][j]));
  }
  writeOwn(shared.inner, hidden, at, at.wave * Tiles);
  barrier();
  multiplyRows(down, shared.inner, lower, at);
}

// O 射影の和に、何も足さない。
struct NoResidualTerm {
  template <class Sums>
  __device__ __forceinline__ void operator()(Sums&) const {}
};

// next = ⌊x + (o·Woᵀ + bo)⌉ の、lane の受け持ちの列（列のタイルは wave·Columns から）。前: stream に x、inner に o（同期の前でよい）。term は、O 射影の
// 和に、一緒に x へ足す値を足す。
template <int H, int Rows, int Chunks, int RowTiles, int Columns, class ResidualTerm = NoResidualTerm>
__device__ __forceinline__ void addOutput(u32x4 (&next)[RowTiles][Columns], const MlpShared<H, Rows, Chunks>& shared,
                                          const Span<const uint16_t>& weight, const Span<const float>& bias,
                                          const Place& at, Bounds& bounds, const ResidualTerm& term = {}) {
  constexpr int A = H / 2;  // Attention の出力の幅
  const int own = at.wave * Columns;
  SumFragment sum[RowTiles][Columns];
  startSums(sum, bias, 1.0f, own, at, bounds);
  const Factor<Columns, A> factor(fragmentWeights(weight, A, at.row), own, 0, bounds);
  barrier();
  readOwn(next, shared.stream, at, own);
  multiplyRows(sum, shared.inner, factor, at);
  term(sum);
#pragma unroll
  for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < Columns; ++j) next[m][j] = half::add8(next[m][j], f32x8(sum[m][j]));
  }
}

// 前段 FFN の段（上の式）。前: stream に x、inner に o（同期の前でよい）。後: next に、lane の受け持ちの新しい x（列のタイルは
// wave·Columns から）。stream と inner は、もう読まれない。term は addOutput に渡す。
template <int H, int Rows, int Chunks, class ResidualTerm = NoResidualTerm>
__device__ __forceinline__ void mlpStage(u32x4 (&next)[Rows / 16][H / 16 / kWaves], MlpShared<H, Rows, Chunks>& shared,
                                         const MlpWeights& w, int ffn, float epsilon, Bounds& bounds,
                                         const ResidualTerm& term = {}) {
  constexpr int kColumns = H / 16 / kWaves;  // ウェーブごとの、出力の列のタイル（O 射影と下げ射影で同じ受け持ち）
  constexpr int kRowTiles = Rows / 16;
  static_assert(H % (16 * kWaves) == 0, "every wave holds whole column tiles");
  const Place at;
  const int own = at.wave * kColumns;

  // 1. x1 = ⌊x + (o·Woᵀ + bo)⌉。行の二乗和の、ウェーブの分を partialSums に置く。
  addOutput(next, shared, w.outWeight, w.outBias, at, bounds, term);
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    float square = 0.0f;
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
#pragma unroll
      for (int word = 0; word < 4; ++word) {
        const uint32_t pair = next[m][j][word];
        square = half::dot(pair, pair, square);
      }
    }
    square += swapHalves(square);
    if (at.part == 0) shared.partialSums(at.wave)[16 * m + at.row] = square;
  }
  barrier();

  // 2. RMSNorm の n = ⌊x1·⌊r⌉⌉。ゲインは上げ射影の写しに掛けてある。
  u32x4 scaled[kRowTiles][kColumns];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    float square = 0.0f;
#pragma unroll
    for (int wave = 0; wave < kWaves; ++wave) square += shared.partialSums(wave)[16 * m + at.row];
    const float r = rsqrtf(meanPlusEpsilon<H>(square, epsilon));
#pragma unroll
    for (int j = 0; j < kColumns; ++j) scaled[m][j] = half::scale8(next[m][j], r);
  }
  writeOwn(shared.stream, scaled, at, own);

  // 3. FFN を Chunks 個のチャンクずつ。幅が奇数個のチャンクなら、2 つずつの後に 1 つ残る。
  const FragmentWeights upWeight = fragmentWeights(w.upWeight, H, at.row);
  const FragmentWeights downWeight = fragmentWeights(w.downWeight, ffn, at.row);
  SumFragment down[kRowTiles][kColumns];
  startSums(down, w.downBias, 1.0f, own, at, bounds);
  int column = 0;
  for (; column + Chunks * kChunk <= ffn; column += Chunks * kChunk) {
    ffnColumns<Chunks>(down, shared, w, upWeight, downWeight, column, at, bounds);
  }
  if constexpr (Chunks > 1) {
    if (column < ffn) ffnColumns<1>(down, shared, w, upWeight, downWeight, column, at, bounds);
  }

  // 4. x = ⌊x1 + (h·W2ᵀ + b2)⌉。
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) next[m][j] = half::add8(next[m][j], f32x8(down[m][j]));
  }
}

}  // namespace prism::fp16
