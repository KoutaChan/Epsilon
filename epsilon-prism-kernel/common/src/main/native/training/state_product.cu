#include "training/state_product.h"

#include <stdexcept>
#include <string>

#include "training/layer_tiles.h"
#include "training/gradient_tiles.h"

namespace prism::PRISM_RULE::training {
namespace {

// 遷移の表現に、先頭のトークンの状態との積を足す段の順伝播と逆伝播。z・状態・射影の出力は BF16、積の累積・統計・ゲイン・バイアスは FP32、
// ⌊·⌉ は BF16 への 1 回の丸め。s は相手の席、c = 1/√kOpponents。
//
//   g = ⌊[局; 自分の席]·Wsᵀ⌉、[p_s q_s] = ⌊席_s·Woᵀ⌉（行ごとに 1 つ）、r = rsqrt(mean(z²) + ε)、n = ⌊(z·r)·norm⌉
//   [a b] = ⌊n·Wuᵀ + bu⌉、h = ⌊c·Σ_s silu(a + p_s) ⊙ (b + g + q_s)⌉、z ← ⌊z + ⌊h·Wdᵀ⌉⌉
//
//   dh = c·dz·Wd、dp_s = dh ⊙ silu′(a + p_s) ⊙ (b + g + q_s)、dq_s = dh ⊙ silu(a + p_s)（FP32 のまま）
//   da = ⌊Σ_s dp_s⌉、db = ⌊Σ_s dq_s⌉、dn = [da db]·Wu（FP32 のまま）
//   行ごとの dp_s・dq_s と、dg = Σ_s dq_s は、行の遷移の和を 1 回だけ丸める。先頭のトークンの勾配は dg·Ws と [dp_s dq_s]·Wo（FP32 のまま）
//
// 遷移のカーネルのワークグループは kFeedForwardRows 個の束を受け持ち、積の幅を kChunk 列ずつ進める。
constexpr int kChunk = tile::kChunk;
constexpr int kRowTiles = kFeedForwardRowTiles;
constexpr int kColumns = kHidden / kMatrixTile / tile::kWaves;  // ウェーブが受け持つ、幅 kHidden の側の列のタイル
constexpr int kHiddenTiles = kHidden / kMatrixTile;
constexpr int kPartials = 2 * kOpponents;  // 遷移ごとの、p と q の勾配の数
static_assert(kChunk == kMatrixTile * tile::kWaves, "each wave owns one column tile of a chunk");
constexpr int kOwnSlot = kPartials;  // 相手ごとの p、q の後に g を置く
static_assert(kGateSlots - kOwnSlot == 2 || kGateSlots - kOwnSlot == 4);
static_assert(kOwnTokens + kOpponents == kLeadingTokens);

// 表の 1 列の、p_s、q_s、g。
__device__ __forceinline__ float gateShift(const u32x4& gates, int opponent) {
  return bf16Float(static_cast<uint16_t>(gates[opponent]));
}
__device__ __forceinline__ float gateGain(const u32x4& gates, int opponent) {
  return bf16Float(static_cast<uint16_t>(gates[opponent] >> 16));
}
__device__ __forceinline__ float ownGain(const u32x4& gates) {
  return bf16Float(static_cast<uint16_t>(gates[kOwnSlot / 2]));
}

// 積の 1 要素 Σ_s silu(a + p_s)·(b + g + q_s)/√kOpponents。
__device__ __forceinline__ float opponentProduct(float a, float b, const u32x4& gates) {
  const float gain = b + ownGain(gates);
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < kOpponents; ++s) {
    sum += siluFast(a + gateShift(gates, s)) * (gain + gateGain(gates, s));
  }
  return sum * kOpponentScale;
}

// 共有メモリの行 i に、グローバルメモリの幅 kHidden の行 rowOf(i) を写す。束の外の行は 0 にする。
template <int Rows, int Stride, class RowOf>
__device__ __forceinline__ void stageRows(uint16_t (&lds)[Rows][Stride], const Span<const uint16_t>& source, int rows,
                                          int tid, const RowOf& rowOf, Bounds& bounds) {
  constexpr int kVectors = kHidden / 8;
  constexpr int kPasses = Rows * kVectors / tile::kThreads;
  const int column = tid % kVectors * 8;
  u32x4 values[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const uint32_t row = rowOf(min(matrix::tileRow<kHidden, Rows>(pass, tid), rows - 1));
    values[pass] = loadResult(source, row * kHidden + column, bounds);
  }
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = matrix::tileRow<kHidden, Rows>(pass, tid);
    *reinterpret_cast<u32x4*>(&lds[row][column]) = row < rows ? values[pass] : u32x4{0u, 0u, 0u, 0u};
  }
}

struct GateArgs {
  int rows, fixed, width;
  int own;  // g を受け持つワークグループの数。続きが p と q を受け持つ
  Span<const uint16_t> states, stateWeight, seatWeight;
  Span<uint16_t> gates;
};

// 行ごとの g・p・q の表。ワークグループは、g なら行を、p・q なら行と相手の組を kFeedForwardRows 個と、射影の続きの kChunk 列を受け持つ。
__global__ __launch_bounds__(tile::kThreads) void gateKernel(GateArgs args) {
  __shared__ StreamTile<kHidden> shared;
  const TileThread at(threadIdx.x);
  const bool seats = static_cast<int>(blockIdx.x) >= args.own;
  const int block = blockIdx.x - (seats ? args.own : 0);
  const int chunks = (seats ? 2 : 1) * args.width / kChunk, joined = seats ? 1 : kOwnTokens;
  const int item0 = block / chunks * kFeedForwardRows;
  const int items = min(kFeedForwardRows, (seats ? kOpponents : 1) * args.rows - item0);
  const int outputTile = block % chunks * tile::kWaves + at.wave;
  Bounds bounds;
  const tile::FragmentWeights weight =
      tile::fragmentWeights(seats ? args.seatWeight : args.stateWeight, joined * kHidden, at.column);
  SumFragment sum[kRowTiles][1] = {};
  for (int i = 0; i < joined; ++i) {
    stageRows(
        shared.stream, args.states, items, at.tid,
        [&](int item) {
          const int index = item0 + item, row = seats ? index / kOpponents : index;
          return static_cast<uint32_t>(row * args.fixed + (seats ? kOwnTokens + index - row * kOpponents : i));
        },
        bounds);
    const int base[1] = {tile::fragmentBase<kHiddenTiles>(weight, outputTile, i * kHiddenTiles, bounds)};
    tile::barrier();
    matrix::gemmFragments<1, kHidden>(sum, shared.stream, weight, base, at.column);
    tile::barrier();
  }
  const int output = outputTile * kMatrixTile + at.column;
  const bool gains = output >= args.width;
  const int column = output - (gains ? args.width : 0);
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    const RoundedVector rounded{f32x8(sum[m][0])};
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int item = m * kMatrixTile + accumulatorRow(v, at.half);
      if (item >= items) continue;
      const int index = item0 + item, row = seats ? index / kOpponents : index;
      const int slot = seats ? 2 * (index - row * kOpponents) + gains : kOwnSlot;
      const uint32_t to = static_cast<uint32_t>(row * args.width + column) * kGateSlots + slot;
      // g と後ろの空きをまとめて書く。loadGates は列ごとに 8 要素を読む。
      if (seats) {
        *placeOf<uint16_t>(args.gates, to, bounds) = rounded[v];
      } else if constexpr (kGateSlots - kOwnSlot == 2) {
        *placeOf<uint32_t>(args.gates, to, bounds) = rounded[v];
      } else {
        *placeOf<u32x2>(args.gates, to, bounds) = u32x2{rounded[v], 0u};
      }
    }
  }
  bounds.trap();
}

// 遷移の数と、積の幅と、RMSNorm の ε。
struct ProductStep {
  int transitions, width;
  float epsilon;
};

struct ProductArgs {
  ProductStep shape;
  const int32_t* groups;
  Span<const uint16_t> gates, upWeight, downWeight;
  Span<const float> gain, upBias;
  Span<uint16_t> transitions, residual, normalized, raised, mixed;
  Span<float> inverseRms;
};

struct ProductGradientArgs {
  ProductStep shape;
  const int32_t* groups;
  Span<const uint16_t> gradOutput, gates, residual, raised, upWeight, downWeight;
  Span<const float> inverseRms, gain;
  Span<uint16_t> gradRaised, gradInput;
  Span<float> gradGain, partial;
};

struct alignas(16) ProductTile : FeedForwardTile<kHidden> {
  int owners[kFeedForwardRows];  // 遷移の行
};

struct alignas(16) ProductGradientTile : FeedForwardGradientTile<kHidden> {
  int owners[kFeedForwardRows + 1];  // 遷移の行。束の終わりの次は -1
};

// 遷移の行の番号を共有メモリに写す。束の外は最後の遷移と同じにする。
__device__ __forceinline__ void stageOwners(int* owners, const int32_t* groups, int token0, int rows, int tid) {
  if (tid < kFeedForwardRows) owners[tid] = groups[token0 + min(tid, rows - 1)];
}

// C のフラグメントの 8 要素の遷移の行の、積の 1 列の表。
__device__ __forceinline__ void loadGates(u32x4 (&gates)[8], const Span<const uint16_t>& source, const int* owners,
                                          int rowTile, int half, int width, int column, Bounds& bounds) {
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const uint32_t row = owners[rowTile * kMatrixTile + accumulatorRow(v, half)];
    gates[v] = loadResult(source, (row * width + column) * kGateSlots, bounds);
  }
}

__global__ __launch_bounds__(tile::kThreads) void productKernel(ProductArgs args) {
  __shared__ ProductTile shared;
  const TileThread at(threadIdx.x);
  const int block = blockIdx.x;
  const int token0 = block * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.shape.transitions - token0);
  const int width = args.shape.width;
  const int raisedTiles = 2 * width / kMatrixTile;
  Bounds bounds;
  const tile::FragmentWeights upWeight = tile::fragmentWeights(args.upWeight, kHidden, at.column);
  const tile::FragmentWeights downWeight = tile::fragmentWeights(args.downWeight, width, at.column);
  stageColumns<kHidden>(shared.stream, {args.transitions.data, args.transitions.limit}, token0, rows, kHidden, 0,
                        at.tid, bounds);
  stageOwners(shared.owners, args.groups, token0, rows, at.tid);
  tile::barrier();
  u32x4 residual[kRowTiles][kColumns];
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const int tile = at.wave * kColumns + j;
      residual[m][j] = loadPacked(shared.stream, m, at.half, tile * kMatrixTile + at.column);
      storeResult(args.residual, resultAt(block, kHiddenTiles, tile, m, at.lane), residual[m][j], bounds);
    }
  }
  materialize(residual);
  tile::barrier();
  normalizeRows<kHidden>(shared, args, token0, rows, at.tid, bounds);
  tile::barrier();

  SumFragment down[kRowTiles][kColumns] = {};
  for (int first = 0; first < width; first += kChunk) {
    const int tile = first / kMatrixTile + at.wave, later = tile + width / kMatrixTile;
    const int column = tile * kMatrixTile + at.column;
    const int base[2] = {tile::fragmentBase<kHiddenTiles>(upWeight, tile, 0, bounds),
                         tile::fragmentBase<kHiddenTiles>(upWeight, later, 0, bounds)};
    SumFragment up[kRowTiles][2] = {};
    matrix::gemmFragments<2, kHidden>(up, shared.stream, upWeight, base, at.column);
    const float bias = matrix::load(args.upBias.data, args.upBias.limit, column, bounds);
    const float laterBias = matrix::load(args.upBias.data, args.upBias.limit, width + column, bounds);
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      u32x4 gates[8];
      loadGates(gates, args.gates, shared.owners, m, at.half, width, column, bounds);
      const RoundedVector raised = roundProduct(f32x8(up[m][0]), bias),
                          offset = roundProduct(f32x8(up[m][1]), laterBias);
      storeResult(args.raised, resultAt(block, raisedTiles, tile, m, at.lane), raised, bounds);
      storeResult(args.raised, resultAt(block, raisedTiles, later, m, at.lane), offset, bounds);
      float values[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        values[v] = opponentProduct(raised.values[v], offset.values[v], gates[v]);
      }
      storeElements(shared.inner, m, at.half, column - first, RoundedVector(values));
    }
    int downBase[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      downBase[j] = tile::fragmentBase<kChunk / 16>(downWeight, at.wave * kColumns + j, first / kMatrixTile, bounds);
    }
    tile::barrier();
    storeColumns<kChunk>(args.mixed, shared.inner, token0, rows, width, first, at.tid, bounds);
    matrix::gemmFragments<kColumns, kChunk>(down, shared.inner, downWeight, downBase, at.column);
    tile::barrier();
  }
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      storeElements(shared.stream, m, at.half, (at.wave * kColumns + j) * kMatrixTile + at.column,
                    roundedSum(residual[m][j], RoundedVector(f32x8(down[m][j]))));
    }
  }
  tile::barrier();
  int tid = at.tid;
  device::recomputeAddress(tid);
  storeColumns<kHidden>(args.transitions, shared.stream, token0, rows, kHidden, 0, tid, bounds);
  bounds.trap();
}

// 遷移の 1 要素の、相手ごとの p と q の勾配（dp_s、dq_s の順）。slope は dh。
__device__ __forceinline__ void opponentGradient(float (&parts)[kPartials], float slope, float a, float b,
                                                 const u32x4& gates) {
  const float gain = b + ownGain(gates);
#pragma unroll
  for (int s = 0; s < kOpponents; ++s) {
    const float bent = a + gateShift(gates, s);
    parts[2 * s] = slope * siluSlope(bent) * (gain + gateGain(gates, s));
    parts[2 * s + 1] = slope * siluFast(bent);
  }
}

// 束の中で同じ行が続く遷移の、1 列の p と q の勾配の和。lane は遷移の偶数番目か奇数番目の片方を足し、行が替わる所で、相方の和と合わせて組の
// 書き先に置く。
class RunSums {
 public:
  __device__ __forceinline__ RunSums(const Span<float>& partial, int block, int width, int column, int half)
      : partial_(partial), block_(block), width_(width), column_(column), half_(half) {}

  // 偶数番目の遷移と次の遷移の、片方の勾配を足す。before・own・next は、2 つの遷移と、その次の遷移の行。
  __device__ __forceinline__ void add(const float (&parts)[kPartials], int before, int own, int next, Bounds& bounds) {
    const bool split = before != own;
#pragma unroll
    for (int i = 0; i < kPartials; ++i) sums_[i] += split && half_ != 0 ? 0.0f : parts[i];
    if (split) {
      place(before, bounds);
#pragma unroll
      for (int i = 0; i < kPartials; ++i) sums_[i] = half_ != 0 ? parts[i] : 0.0f;
    }
    if (own != next) {
      place(own, bounds);
#pragma unroll
      for (int i = 0; i < kPartials; ++i) sums_[i] = 0.0f;
    }
  }

 private:
  __device__ __forceinline__ void place(int row, Bounds& bounds) const {
    float both[kGateSlots] = {};
#pragma unroll
    for (int i = 0; i < kPartials; ++i) both[i] = sums_[i] + swapHalves(sums_[i]);
    static_assert(kPartials <= 6 && kGateSlots == 8);
    const f32x4 values = half_ == 0 ? f32x4{both[0], both[1], both[2], both[3]} : f32x4{both[4], both[5], 0.0f, 0.0f};
    const uint32_t to = static_cast<uint32_t>((row + block_) * width_ + column_) * kGateSlots + 4 * half_;
    *placeOf<f32x4>(partial_, to, bounds) = values;
  }

  const Span<float>& partial_;
  int block_, width_, column_, half_;
  float sums_[kPartials] = {};
};

__global__ __launch_bounds__(tile::kThreads) void productGradientKernel(ProductGradientArgs args) {
  __shared__ ProductGradientTile shared;
  const TileThread at(threadIdx.x);
  const int block = blockIdx.x;
  const int token0 = block * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.shape.transitions - token0);
  const int width = args.shape.width, raisedTiles = 2 * width / kMatrixTile;
  Bounds bounds;
  const tile::FragmentWeights upWeight = tile::fragmentWeights(args.upWeight, 2 * width, at.column);
  const tile::FragmentWeights downWeight = tile::fragmentWeights(args.downWeight, kHidden, at.column);
  stageColumns<kHidden>(shared.stream, args.gradOutput, token0, rows, kHidden, 0, at.tid, bounds);
  stageInverse<kHidden>(shared, args.inverseRms, token0, rows, at.tid, bounds);
  stageOwners(shared.owners, args.groups, token0, rows, at.tid);
  if (at.tid == kFeedForwardRows) shared.owners[kFeedForwardRows] = -1;
  tile::barrier();

  // stream には、書き換えるまで dz が残っている。
  SumFragment lowered[kRowTiles][kColumns] = {};  // dn
  for (int first = 0; first < width; first += kChunk) {
    const int tile = first / kMatrixTile + at.wave, later = tile + width / kMatrixTile;
    const int column = tile * kMatrixTile + at.column;
    const int base[1] = {tile::fragmentBase<kHiddenTiles>(downWeight, tile, 0, bounds)};
    SumFragment mixed[kRowTiles][1] = {};
    matrix::gemmFragments<1, kHidden>(mixed, shared.stream, downWeight, base, at.column);
    materialize(mixed);
    RunSums runs(args.partial, block, width, column, at.half);
    u32x4 parts[2][kRowTiles];  // da と db
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      u32x4 gates[8];
      loadGates(gates, args.gates, shared.owners, m, at.half, width, column, bounds);
      const f32x8 slopes(mixed[m][0]);
      float shift[8], gain[8];
      unpack8(loadResult(args.raised, resultAt(block, raisedTiles, tile, m, at.lane), bounds), shift);
      unpack8(loadResult(args.raised, resultAt(block, raisedTiles, later, m, at.lane), bounds), gain);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        float each[kPartials];
        opponentGradient(each, slopes[v] * kOpponentScale, shift[v], gain[v], gates[v]);
        shift[v] = gain[v] = 0.0f;
#pragma unroll
        for (int s = 0; s < kOpponents; ++s) {
          shift[v] += each[2 * s];
          gain[v] += each[2 * s + 1];
        }
        opaque(shift[v]);
        opaque(gain[v]);
        const int even = m * kMatrixTile + accumulatorRow(v, 0);
        runs.add(each, uniform(shared.owners[even]), uniform(shared.owners[even + 1]), uniform(shared.owners[even + 2]),
                 bounds);
      }
      parts[0][m] = RoundedVector(shift);
      parts[1][m] = RoundedVector(gain);
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        storeElements(shared.inner, m, at.half, column - first, parts[part][m]);
      }
      const int from = part * width + first;
      int upBase[kColumns];
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        upBase[j] = tile::fragmentBase<kChunk / 16>(upWeight, at.wave * kColumns + j, from / kMatrixTile, bounds);
      }
      tile::barrier();
      storeColumns<kChunk>(args.gradRaised, shared.inner, token0, rows, 2 * width, from, at.tid, bounds);
      matrix::gemmFragments<kColumns, kChunk>(lowered, shared.inner, upWeight, upBase, at.column);
      materialize(lowered);
      tile::barrier();
    }
  }

  normalizeGradient<kHidden>(
      shared, lowered,
      [&](int m, int j, float (&values)[8]) {
        const uint32_t from = resultAt(block, kHiddenTiles, at.wave * kColumns + j, m, at.lane);
        unpack8(loadResult(args.residual, from, bounds), values);
      },
      [&](int m, int j, float (&values)[8]) {
        loadElements(shared.stream, m, at.half, (at.wave * kColumns + j) * kMatrixTile + at.column, values);
      },
      args.gain, args.gradGain, Span<uint16_t>{}, block, at.tid, bounds);
  tile::barrier();
  storeColumns<kHidden>(args.gradInput, shared.stream, token0, rows, kHidden, 0, at.tid, bounds);
  bounds.trap();
}

struct GateSumArgs {
  int rows, width;
  RowRanges ranges;
  Span<const float> partial;
  Span<uint16_t> gradGates, gradSeats;
};

// 行ごとの g・p・q の勾配。行の遷移がまたがる束の和を足し、1 回だけ丸める。ワークグループは 1 つの行を、スレッドは 1 つの列を受け持つ。
__global__ __launch_bounds__(tile::kThreads) void gateSumKernel(GateSumArgs args) {
  const int row = blockIdx.x;
  const int column = blockIdx.y * tile::kThreads + threadIdx.x;
  if (column >= args.width) return;
  const int32_t* range = args.ranges.columns + static_cast<size_t>(row) * args.ranges.width;
  const int first = uniform(range[args.ranges.first]), count = uniform(range[args.ranges.count]);
  const int end = (first + count + kFeedForwardRows - 1) / kFeedForwardRows;
  Bounds bounds;
  float sums[kGateSlots] = {};
  for (int block = first / kFeedForwardRows; count > 0 && block < end; ++block) {
    const uint32_t from = static_cast<uint32_t>((row + block) * args.width + column) * kGateSlots;
    float values[kGateSlots];
    loadRows(*placeOf<float[kGateSlots]>(args.partial, from, bounds), values);
#pragma unroll
    for (int i = 0; i < kPartials; ++i) sums[i] += values[i];
  }
  float own = 0.0f;
#pragma unroll
  for (int s = 0; s < kOpponents; ++s) {
    const uint32_t to = static_cast<uint32_t>(row * kOpponents + s) * 2 * args.width + column;
    *placeOf<uint16_t>(args.gradSeats, to, bounds) = roundedBf16(sums[2 * s]);
    *placeOf<uint16_t>(args.gradSeats, to + args.width, bounds) = roundedBf16(sums[2 * s + 1]);
    own += sums[2 * s + 1];
  }
  *placeOf<uint16_t>(args.gradGates, row * args.width + column, bounds) = roundedBf16(own);
  bounds.trap();
}

struct LeadingGradientArgs {
  int rows, width;
  Span<const uint16_t> gradGates, gradSeats, stateWeight, seatWeight;
  const float* gradLeading;
  Span<float> leading;
};

struct alignas(16) LeadingGradientShared {
  uint16_t gates[kFeedForwardRows][kChunk + tile::kPad];
};

// 先頭のトークンの状態の勾配。ワークグループは、kFeedForwardRows 行の、1 つのトークンを受け持つ。
__global__ __launch_bounds__(tile::kThreads) void leadingGradientKernel(LeadingGradientArgs args) {
  __shared__ LeadingGradientShared shared;
  const TileThread at(threadIdx.x);
  const int row0 = blockIdx.x * kFeedForwardRows, token = blockIdx.y;
  const int rows = min(kFeedForwardRows, args.rows - row0);
  const bool seat = token >= kOwnTokens;
  const int outputs = (seat ? 2 : 1) * args.width;  // トークンを読む射影の出力の幅
  const int stride = (seat ? kOpponents : 1) * outputs, column = seat ? (token - kOwnTokens) * outputs : 0;
  const int inputTile = (seat ? 0 : token * kHiddenTiles) + at.wave * kColumns;
  Bounds bounds;
  const tile::FragmentWeights weight =
      tile::fragmentWeights(seat ? args.seatWeight : args.stateWeight, outputs, at.column);
  SumFragment sum[kRowTiles][kColumns] = {};
  for (int first = 0; first < outputs; first += kChunk) {
    stageColumns<kChunk>(shared.gates, seat ? args.gradSeats : args.gradGates, row0, rows, stride, column + first,
                         at.tid, bounds);
    int base[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      base[j] = tile::fragmentBase<kChunk / 16>(weight, inputTile + j, first / kMatrixTile, bounds);
    }
    tile::barrier();
    matrix::gemmFragments<kColumns, kChunk>(sum, shared.gates, weight, base, at.column);
    tile::barrier();
  }
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    f32x8 own[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j) own[j] = f32x8(sum[m][j]);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int row = m * kMatrixTile + accumulatorRow(v, at.half);
      if (row >= rows) continue;
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        const auto to =
            static_cast<uint32_t>(bounds.index(static_cast<uint32_t>((row0 + row) * kLeadingTokens + token) * kHidden +
                                                   (at.wave * kColumns + j) * kMatrixTile + at.column,
                                               1, args.leading.limit));
        const float later = args.gradLeading == nullptr ? 0.0f : *placeOf<float>(args.gradLeading, to);
        *placeOf<float>(args.leading.data, to) = own[j][v] + later;
      }
    }
  }
  bounds.trap();
}

void check(const ProductShape& s) {
  if (s.width <= 0 || s.width % kChunk != 0) {
    throw std::invalid_argument("invalid product width " + std::to_string(s.width));
  }
}

// 段の配列の、要素の数。
struct ProductCounts {
  int bundles;
  size_t transitions, whole, states, gates, seats;

  explicit ProductCounts(const TransitionShape& s)
      : bundles(blocks(s.transitions, kFeedForwardRows)),
        transitions(s.transitions),
        whole(static_cast<size_t>(bundles) * kFeedForwardRows),
        states(static_cast<size_t>(s.rows) * s.fixed * kHidden),
        gates(static_cast<size_t>(s.rows) * s.product.width),
        seats(2 * kOpponents * gates) {}
};

}  // namespace

void productForward(const TransitionShape& s, float epsilon, const ProductParameters& p, const uint16_t* states,
                    const int32_t* groups, const ProductValues& v, uint16_t* transitions, gpu::Stream stream) {
  check(s.product);
  const ProductCounts n(s);
  const int width = s.product.width, chunks = width / kChunk;
  const size_t square = static_cast<size_t>(width) * kHidden;
  GateArgs gates{};
  gates.rows = s.rows;
  gates.fixed = s.fixed;
  gates.width = width;
  gates.own = blocks(s.rows, kFeedForwardRows) * chunks;
  gates.states = {states, n.states};
  gates.stateWeight = {p.state.weight, kOwnTokens * square};
  gates.seatWeight = {p.seat.weight, 2 * square};
  gates.gates = {v.gates, n.gates * kGateSlots};
  gateKernel<<<dim3(gates.own + blocks(static_cast<int64_t>(s.rows) * kOpponents, kFeedForwardRows) * 2 * chunks),
               dim3(tile::kThreads), 0, stream>>>(gates);
  ProductArgs args{};
  args.shape = {s.transitions, width, epsilon};
  args.groups = groups;
  args.gates = {v.gates, n.gates * kGateSlots};
  args.upWeight = {p.up.weight, 2 * square};
  args.downWeight = {p.down.weight, square};
  args.gain = {p.norm.value, kHidden};
  args.upBias = {p.up.bias, 2 * static_cast<size_t>(width)};
  args.transitions = {transitions, n.transitions * kHidden};
  args.residual = {v.residual, n.whole * kHidden};
  args.normalized = {v.normalized, n.transitions * kHidden};
  args.raised = {v.raised, n.whole * 2 * width};
  args.mixed = {v.mixed, n.transitions * width};
  args.inverseRms = {v.inverseRms, n.transitions};
  productKernel<<<dim3(n.bundles), dim3(tile::kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void productBackward(const TransitionShape& s, const ProductParameters& p, const uint16_t* states,
                     const int32_t* groups, const RowRanges& ranges, const ProductValues& v, const ProductGradients& g,
                     const uint16_t* gradOutput, const float* gradLeading, gpu::Stream stream) {
  check(s.product);
  const ProductCounts n(s);
  const int width = s.product.width;
  const size_t square = static_cast<size_t>(width) * kHidden, partials = productRuns(s) * width * kGateSlots;
  ProductGradientArgs args{};
  args.shape = {s.transitions, width, 0.0f};
  args.groups = groups;
  args.gradOutput = {gradOutput, n.transitions * kHidden};
  args.gates = {v.gates, n.gates * kGateSlots};
  args.residual = {v.residual, n.whole * kHidden};
  args.raised = {v.raised, n.whole * 2 * width};
  args.upWeight = {p.up.turned, 2 * square};
  args.downWeight = {p.down.turned, square};
  args.inverseRms = {v.inverseRms, n.transitions};
  args.gain = {p.norm.value, kHidden};
  args.gradRaised = {g.raised, n.transitions * 2 * width};
  args.gradInput = {g.input, n.transitions * kHidden};
  args.gradGain = {p.norm.gradient, kHidden};
  args.partial = {g.partial, partials};
  productGradientKernel<<<dim3(n.bundles), dim3(tile::kThreads), 0, stream>>>(args);
  GateSumArgs sum{};
  sum.rows = s.rows;
  sum.width = width;
  sum.ranges = ranges;
  sum.partial = {g.partial, partials};
  sum.gradGates = {g.gates, n.gates};
  sum.gradSeats = {g.seats, n.seats};
  gateSumKernel<<<dim3(s.rows, blocks(width, tile::kThreads)), dim3(tile::kThreads), 0, stream>>>(sum);
  LeadingGradientArgs leading{};
  leading.rows = s.rows;
  leading.width = width;
  leading.gradGates = {g.gates, n.gates};
  leading.gradSeats = {g.seats, n.seats};
  leading.stateWeight = {p.state.turned, kOwnTokens * square};
  leading.seatWeight = {p.seat.turned, 2 * square};
  leading.gradLeading = gradLeading;
  leading.leading = {g.leading, static_cast<size_t>(s.rows) * kLeadingTokens * kHidden};
  leadingGradientKernel<<<dim3(blocks(s.rows, kFeedForwardRows), kLeadingTokens), dim3(tile::kThreads), 0, stream>>>(
      leading);
  PRISM_GPU(gpu::lastError());
  layerGradient(s.transitions, kHidden, width, gradOutput, v.mixed, p.down, stream);
  layerGradient(s.transitions, 2 * width, kHidden, g.raised, v.normalized, p.up, stream);
  linearGradient(s.rows, width, kOwnTokens * kHidden,
                 {g.gates, states, p.state.gradWeight, p.state.gradBias, p.state.center, s.fixed * kHidden}, stream);
  LinearGradientArgs<DenseRows, FixedRows> seats{};
  seats.shape = {s.rows * kOpponents, 2 * width, kHidden, 0};
  seats.gradient = {{g.seats, n.seats}, 2 * width};
  seats.input = {{states, n.states}, s.fixed, kOwnTokens, kOpponents, kHidden};
  seats.weight = {p.seat.gradWeight, 2 * square};
  launchLinearGradient<128, 256, false>(seats, stream);
}

}  // namespace prism::PRISM_RULE::training
