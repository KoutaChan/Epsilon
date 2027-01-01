#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "inference/width.h"
#include "training/encoder_layer.h"
#include "training/held_tile.h"
#include "training/table_attention.h"
#include "training/layer_launch.h"
#include "training/layer_tiles.h"
#include "training/transition_layer.h"
#include "training/river_board.h"
#include "training/state_product.h"
#include "backend/training_shared.h"

namespace prism::PRISM_RULE::training {
namespace {

// 遷移の表現を作る 2 段の層。y は固定のトークンの状態、p は遷移の入力、τ は捨てる牌のトークン（無ければ y[τ] = 0）、N は RMSNorm。状態と
// 途中の表現は BF16、積の累積・統計・表・バイアスは FP32、⌊·⌉ は BF16 への 1 回の丸め。
//
//   t = ⌊⌊p·Wpᵀ + bp⌉ + ⌊y[τ]·Weᵀ⌉⌉
//   1 段目: [k v] = ⌊y·Wkvᵀ + bkv⌉、q = ⌊N(t)·Wqᵀ + bq⌉、o = 基本の表と区分の表を足した Attention(q, k, v)
//           x = ⌊t + ⌊o·Woᵀ + bo⌉⌉、z₁ = x + FFN(N(x))
//   2 段目: k₂・v₂ は y から、q₂ は z₁ から同じ形で作り、z = ⌊z₁ + ⌊o₂·Wo₂ᵀ + bo₂⌉⌉（表は基本の表だけ）
//
// 1 段目の FFN の前に河の盤を読んで t に足す。2 段目の後に状態との積を z に足す。
//
// y から作る 2 つの射影とその逆伝播は、どれも 1 つのカーネルにまとめる。y の勾配は、全ての項を FP32 で足してから 1 回だけ丸める。
constexpr int kColumns = kHidden / kMatrixTile / tile::kWaves;  // ウェーブが受け持つ、幅 kHidden の側の列のタイル
constexpr int kRowTiles = kFeedForwardRowTiles;
constexpr int kFieldWidth = 8;     // フィールド 1 つの埋め込みの幅
constexpr int kPackedWidth = 160;  // 遷移の入力を置く幅
constexpr int kMaxFieldRows = 1024;
constexpr int kFieldSpan = kSharedSumSpan;  // 埋め込みの勾配で、1 つのワークグループが受け持つ続きの遷移の数
constexpr int kStages = 2;

struct GroupArgs {
  TransitionShape shape;
  const int32_t* ranges;
  Span<int32_t> groups;
};

// 遷移ごとの行の番号。スレッドは 1 つの行を受け持つ。
__global__ __launch_bounds__(tile::kThreads) void groupKernel(GroupArgs args) {
  const TransitionShape& s = args.shape;
  const int row = blockIdx.x * tile::kThreads + threadIdx.x;
  if (row >= s.rows) return;
  const int32_t* range = args.ranges + static_cast<size_t>(row) * s.rowWidth;
  const int first = range[s.firstTransition], count = range[s.count];
  Bounds bounds;
  for (int i = 0; i < count; ++i) args.groups.data[bounds.index(first + i, 1, args.groups.limit)] = row;
  bounds.trap();
}

struct PackArgs {
  TransitionShape shape;
  TransitionInputs inputs;
  const float* table;
  uint16_t* packed;
};

// 遷移の入力 p。埋め込んだフィールド、2 値のフィールド、2 つの数値の配列の順に並べ、残りの列は 0 にする。スレッドは 8 成分を受け持つ。
__global__ __launch_bounds__(tile::kThreads) void packKernel(PackArgs args) {
  constexpr int kVectors = kPackedWidth / 8;
  const TransitionShape& s = args.shape;
  const int item = blockIdx.x * tile::kThreads + threadIdx.x;
  const int transition = item / kVectors;
  const int vector = item % kVectors;
  if (transition >= s.transitions) return;
  const uint32_t fields = transition * s.fieldWidth;
  const auto field = [&](int column) { return *placeOf<uint8_t>(args.inputs.fields, fields + column); };
  float values[8];
  if (vector < s.embedded) {
    const int row = s.offsets[vector] + field(s.embeddedColumns[vector]);
    loadRows(*placeOf<float[8]>(args.table, row * kFieldWidth), values);
  } else {
    for (int i = 0; i < 8; ++i) {
      const int flag = (vector - s.embedded) * 8 + i;
      const int scalar = flag - s.flags;
      const int exact = scalar - s.scalars;
      if (flag < s.flags) {
        values[i] = field(s.flagColumns[flag]);
      } else if (scalar < s.scalars) {
        values[i] = bf16Float(*placeOf<uint16_t>(args.inputs.scalars, transition * s.scalars + scalar));
      } else {
        values[i] = exact < s.exact ? *placeOf<float>(args.inputs.exact, transition * s.exact + exact) : 0.0f;
      }
    }
  }
  *placeOf<u32x4>(args.packed, item * 8) = pack8(values);
}

struct StatesArgs {
  int tokens;
  Span<const uint16_t> states, weights[kStages];
  Span<const float> biases[kStages];
  Span<uint16_t> keyValues[kStages];
};

// 固定のトークンの状態の、2 段のキー・バリューの射影。
__global__ __launch_bounds__(tile::kThreads) void statesKernel(StatesArgs args) {
  __shared__ StreamTile<kHidden> shared;
  const TileThread at(threadIdx.x);
  const int token0 = blockIdx.x * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.tokens - token0);
  Bounds bounds;
  stageColumns<kHidden>(shared.stream, args.states, token0, rows, kHidden, 0, at.tid, bounds);
  tile::barrier();
  u32x4 pairs[kStages][kRowTiles][kColumns];
#pragma unroll
  for (int i = 0; i < kStages; ++i) {
    project<kColumns, kHidden>(pairs[i], shared.stream, args.weights[i], args.biases[i], at.wave * kColumns, at,
                               bounds);
    // 積の和を次の段の射影の間に持ち越さないように、ここで丸めさせる。
    materialize(pairs[i]);
    scheduleBoundary();
  }
#pragma unroll
  for (int i = 0; i < kStages; ++i) {
    tile::barrier();
    storeTiles(shared.stream, pairs[i], at.wave * kColumns, at);
    tile::barrier();
    storeColumns<kHidden>(args.keyValues[i], shared.stream, token0, rows, kHidden, 0, at.tid, bounds);
  }
  bounds.trap();
}

struct EntryArgs {
  TransitionShape shape;
  TransitionInputs inputs;
  const int32_t* groups;
  Span<const uint16_t> states, packed, projectWeight, entryWeight;
  Span<const float> projectBias;
  Span<uint16_t> held, output;
};

struct alignas(16) EntryShared : StreamTile<kHidden> {
  uint16_t packed[kFeedForwardRows][kPackedWidth + tile::kPad];
};

// 1 段目の入口 t。捨てる牌の状態 y[τ] も書く。
__global__ __launch_bounds__(tile::kThreads) void entryKernel(EntryArgs args) {
  constexpr int kPasses = kFeedForwardRows / tile::kWaves;
  static_assert(kHidden / 8 == kWave && kFeedForwardRows % tile::kWaves == 0);
  __shared__ EntryShared shared;
  const TransitionShape& s = args.shape;
  const TileThread at(threadIdx.x);
  const int token0 = blockIdx.x * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, s.transitions - token0);
  Bounds bounds;
  // 幅 160 はワークグループで等分できないので、8 成分ずつ順に写し、束の余りの行には 0 を書く。
  for (int i = at.tid; i < kFeedForwardRows * (kPackedWidth / 8); i += tile::kThreads) {
    const int row = i / (kPackedWidth / 8);
    const int c = i % (kPackedWidth / 8) * 8;
    const u32x4 zero{};
    *reinterpret_cast<u32x4*>(&shared.packed[row][c]) =
        row < rows ? *reinterpret_cast<const u32x4*>(
                         args.packed.data +
                         bounds.index(static_cast<size_t>(token0 + row) * kPackedWidth + c, 8, args.packed.limit))
                   : zero;
  }

  // ウェーブは 1 回に 1 つの遷移の状態を写す。写す元の番号は、先頭の kPasses 個の lane が 1 つずつ求める。
  int source = -1;
  const int asked = at.lane * tile::kWaves + at.wave;
  if (asked < rows) {
    const int position = heldPosition(s, args.inputs, token0 + asked);
    source = position < 0 ? -1 : args.groups[token0 + asked] * s.fixed + position;
  }
  u32x4 held[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int from = static_cast<int>(readLane(static_cast<uint32_t>(source), pass));
    held[pass] = from < 0 ? u32x4{0u, 0u, 0u, 0u}
                          : loadResult(args.states, static_cast<uint32_t>(from) * kHidden + 8 * at.lane, bounds);
  }
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int row = pass * tile::kWaves + at.wave;
    *reinterpret_cast<u32x4*>(&shared.stream[row][8 * at.lane]) = held[pass];
    if (row < rows) {
      storeResult(args.held, static_cast<uint32_t>(token0 + row) * kHidden + 8 * at.lane, held[pass], bounds);
    }
  }
  tile::barrier();
  u32x4 projected[kRowTiles][kColumns];
  RoundedVector entry[kRowTiles][kColumns];
  project<kColumns, kPackedWidth>(projected, shared.packed, args.projectWeight, args.projectBias, at.wave * kColumns,
                                  at, bounds);
  project<kColumns, kHidden>(entry, shared.stream, args.entryWeight, {}, at.wave * kColumns, at, bounds);
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      entry[m][j] = roundedSum(projected[m][j], entry[m][j]);
    }
  }
  tile::barrier();
  storeTiles(shared.stream, entry, at.wave * kColumns, at);
  tile::barrier();
  storeColumns<kHidden>(args.output, shared.stream, token0, rows, kHidden, 0, at.tid, bounds);
  bounds.trap();
}

struct ExitArgs {
  int transitions;
  Span<const uint16_t> input, attended, weight;
  Span<const float> bias;
  Span<uint16_t> output;
};

// 2 段目の出口 z = ⌊z₁ + ⌊o₂·Wo₂ᵀ + bo₂⌉⌉。
__global__ __launch_bounds__(tile::kThreads) void exitKernel(ExitArgs args) {
  __shared__ FeedForwardTile<kHidden> shared;
  const TileThread at(threadIdx.x);
  const int token0 = blockIdx.x * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.transitions - token0);
  Bounds bounds;
  stageColumns<kHidden>(shared.stream, args.input, token0, rows, kHidden, 0, at.tid, bounds);
  stageColumns<kAttention>(shared.inner, args.attended, token0, rows, kAttention, 0, at.tid, bounds);
  tile::barrier();
  RoundedVector added[kRowTiles][kColumns];
  project<kColumns, kAttention>(added, shared.inner, args.weight, args.bias, at.wave * kColumns, at, bounds);
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const int column = (at.wave * kColumns + j) * kMatrixTile + at.column;
      float values[8];
      loadElements(shared.stream, m, at.half, column, values);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        values[v] += added[m][j].values[v];
      }
      storeElements(shared.stream, m, at.half, column, RoundedVector(values));
    }
  }
  tile::barrier();
  storeColumns<kHidden>(args.output, shared.stream, token0, rows, kHidden, 0, at.tid, bounds);
  bounds.trap();
}

struct ExitGradientArgs {
  int transitions;
  Span<const uint16_t> gradOutput, weight;
  Span<uint16_t> gradAttended, gradResidual;
};

// 出口の逆伝播。do₂ = ⌊dz·Wo₂⌉ と、2 段目の q の逆伝播が残差の側の勾配として読む、フラグメントの並びの dz。
__global__ __launch_bounds__(tile::kThreads) void exitGradientKernel(ExitGradientArgs args) {
  __shared__ FeedForwardTile<kHidden> shared;
  const TileThread at(threadIdx.x);
  const int block = blockIdx.x;
  const int token0 = block * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.transitions - token0);
  Bounds bounds;
  stageColumns<kHidden>(shared.stream, args.gradOutput, token0, rows, kHidden, 0, at.tid, bounds);
  tile::barrier();
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const int tile = at.wave * kColumns + j;
      storeResult(args.gradResidual, resultAt(block, kHidden / kColumnsPerTile, tile, m, at.lane),
                  loadPacked(shared.stream, m, at.half, tile * kMatrixTile + at.column), bounds);
    }
  }
  RoundedVector attended[kRowTiles][1];
  project<1, kHidden>(attended, shared.stream, args.weight, {}, at.wave, at, bounds);
  storeTiles(shared.inner, attended, at.wave, at);
  tile::barrier();
  storeColumns<kAttention>(args.gradAttended, shared.inner, token0, rows, kAttention, 0, at.tid, bounds);
  bounds.trap();
}

struct EntryGradientArgs {
  int transitions, embedded;
  Span<const uint16_t> gradOutput, projectWeight, entryWeight;
  Span<uint16_t> gradPacked, gradHeld;
};

// 入口の逆伝播。y[τ] の勾配と、p のうち埋め込んだフィールドの勾配 [遷移, embedded · 8]。
__global__ __launch_bounds__(tile::kThreads) void entryGradientKernel(EntryGradientArgs args) {
  constexpr int kPasses = (kPackedWidth / kMatrixTile + tile::kWaves - 1) / tile::kWaves;
  __shared__ EntryShared shared;
  const TileThread at(threadIdx.x);
  const int token0 = blockIdx.x * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.transitions - token0);
  const int fieldTiles = (args.embedded * kFieldWidth + kMatrixTile - 1) / kMatrixTile;
  Bounds bounds;
  stageColumns<kHidden>(shared.stream, args.gradOutput, token0, rows, kHidden, 0, at.tid, bounds);
  tile::barrier();
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int tile = pass * tile::kWaves + at.wave;
    if (tile < fieldTiles) {
      RoundedVector fields[kRowTiles][1];
      project<1, kHidden>(fields, shared.stream, args.projectWeight, {}, tile, at, bounds);
      storeTiles(shared.packed, fields, tile, at);
    }
  }
  RoundedVector held[kRowTiles][kColumns];
  project<kColumns, kHidden>(held, shared.stream, args.entryWeight, {}, at.wave * kColumns, at, bounds);
  tile::barrier();
  for (int item = at.tid; item < rows * args.embedded; item += tile::kThreads) {
    const int row = item / args.embedded;
    storeResult(args.gradPacked, static_cast<uint32_t>(token0 * args.embedded + item) * kFieldWidth,
                *reinterpret_cast<const u32x4*>(&shared.packed[row][(item - row * args.embedded) * kFieldWidth]),
                bounds);
  }
  storeTiles(shared.stream, held, at.wave * kColumns, at);
  tile::barrier();
  storeColumns<kHidden>(args.gradHeld, shared.stream, token0, rows, kHidden, 0, at.tid, bounds);
  bounds.trap();
}

struct StatesGradientArgs {
  TransitionShape shape;
  TransitionInputs inputs;
  Span<const uint16_t> gradKeyValues[kStages], weights[kStages], gradHeld;
  const float* gradLeading;
  Span<uint16_t> gradStates;
};

struct alignas(16) StatesGradientShared {
  union {
    uint16_t stream[kFeedForwardRows][kHidden + tile::kPad];
    float sum[kFeedForwardRows][kHidden + tile::kPad];
  };
};

// 固定のトークンの状態の勾配。2 段のキー・バリューの射影の逆伝播に、捨てる牌の状態の勾配と、層の外から来る先頭のトークンの勾配を足す。
// ワークグループは 1 つの行を受け持ち、最後の和では、スレッドが 1 つの列の全てのトークンを持つ。
__global__ __launch_bounds__(tile::kThreads) void statesGradientKernel(StatesGradientArgs args) {
  constexpr int kAhead = 4;  // まとめて読む遷移の数
  PRISM_TRAINING_SHARED(StatesGradientShared, shared);
  const TransitionShape& s = args.shape;
  const TileThread at(threadIdx.x);
  const int row = blockIdx.x;
  const int token0 = row * s.fixed;
  Bounds bounds;
  SumFragment lowered[kRowTiles][kColumns] = {};
#pragma unroll
  for (int i = 0; i < kStages; ++i) {
    const Span<const uint16_t>& gradient = args.gradKeyValues[i];
    stageColumns<kHidden>(shared.stream, gradient, token0, s.fixed, kHidden, 0, at.tid, bounds);
    tile::barrier();
    multiply<kColumns, kHidden>(lowered, shared.stream, args.weights[i], at.wave * kColumns, at, bounds);
    tile::barrier();
  }
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const f32x8 own(lowered[m][j]);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        shared.sum[m * kMatrixTile + accumulatorRow(v, at.half)][(at.wave * kColumns + j) * kMatrixTile + at.column] =
            own[v];
      }
    }
  }
  tile::barrier();

  const int32_t* range = args.inputs.ranges + static_cast<size_t>(row) * s.rowWidth;
  const int first = uniform(range[s.firstTransition]), count = uniform(range[s.count]);
  for (int from = 0; from < count; from += kAhead) {
    int position[kAhead];
    uint16_t value[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const int transition = first + min(from + i, count - 1);
      position[i] = heldPosition(s, args.inputs, transition);
      value[i] = args.gradHeld.data[static_cast<size_t>(transition) * kHidden + at.tid];
    }
    scheduleBoundary();
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const int token = uniform(position[i]);
      if (from + i < count && token >= 0) {
        shared.sum[token][at.tid] += bf16Float(value[i]);
      }
    }
  }
  if (args.gradLeading != nullptr) {
#pragma unroll
    for (int token = 0; token < kLeadingTokens; ++token) {
      shared.sum[token][at.tid] +=
          args.gradLeading[static_cast<size_t>(row * kLeadingTokens + token) * kHidden + at.tid];
    }
  }
  for (int token = 0; token < s.fixed; ++token) {
    args.gradStates
        .data[bounds.index(static_cast<size_t>(token0 + token) * kHidden + at.tid, 1, args.gradStates.limit)] =
        roundedBf16(shared.sum[token][at.tid]);
  }
  bounds.trap();
}

struct FieldGradientArgs {
  TransitionShape shape;
  const uint8_t* fields;
  const uint16_t* gradPacked;
  float* gradTable;
};

// 埋め込みの表の勾配。続きの遷移 kFieldSpan 個の勾配を表の行ごとに足してから、全体の表へまとめて足す。
__global__ __launch_bounds__(tile::kThreads) void fieldGradientKernel(FieldGradientArgs args) {
  __shared__ float table[kMaxFieldRows][kFieldWidth];
  static_assert(sizeof(table) <= device::kStaticSharedBytes);
  const TransitionShape& s = args.shape;
  const int tid = threadIdx.x;
  const int entries = s.tableRows * kFieldWidth;
  for (int i = tid; i < entries; i += tile::kThreads) {
    table[i / kFieldWidth][i % kFieldWidth] = 0.0f;
  }
  tile::barrier();
  const int begin = blockIdx.x * kFieldSpan;
  const int items = (min(begin + kFieldSpan, s.transitions) - begin) * s.embedded;
  for (int item = tid; item < items; item += tile::kThreads) {
    const int transition = begin + item / s.embedded;
    const int field = item % s.embedded;
    const int row =
        s.offsets[field] + args.fields[static_cast<size_t>(transition) * s.fieldWidth + s.embeddedColumns[field]];
    float values[8];
    unpack8(*reinterpret_cast<const u32x4*>(args.gradPacked +
                                            (static_cast<size_t>(transition) * s.embedded + field) * kFieldWidth),
            values);
#pragma unroll
    for (int i = 0; i < kFieldWidth; ++i) {
      atomicAdd(&table[row][i], values[i]);
    }
  }
  tile::barrier();
  for (int i = tid; i < entries; i += tile::kThreads) {
    const float value = table[i / kFieldWidth][i % kFieldWidth];
    if (value != 0.0f) {
      addGlobal(args.gradTable + i, value);
    }
  }
}

// 遷移とトークンの配列の要素の数。whole は、遷移の数を束の切り上げまで増やした物。
struct Counts {
  size_t transitions, whole, tokens;

  explicit Counts(const TransitionShape& s)
      : transitions(s.transitions),
        whole((transitions + kFeedForwardRows - 1) / kFeedForwardRows * kFeedForwardRows),
        tokens(static_cast<size_t>(s.rows) * s.fixed) {}
};

// 1 段の Attention の値のうち、逆伝播が読む物。
struct AttentionValues {
  uint16_t *normalized, *query, *keyValue, *attended;
  float *inverseRms, *probs;

  AttentionValues(const TransitionShape& s, Slices& slices) {
    const Counts n(s);
    normalized = slices.take<uint16_t>(n.transitions * kHidden);
    query = slices.take<uint16_t>(n.transitions * kAttention);
    keyValue = slices.take<uint16_t>(n.tokens * kHidden);
    attended = slices.take<uint16_t>(n.transitions * kAttention);
    inverseRms = slices.take<float>(n.transitions);
    probs = slices.take<float>(n.transitions * s.heads * s.fixed);
  }
};

// 順伝播が残し、逆伝播が読む値。名前は、層の後半の配列（FeedForwardArrays）と同じ。entered は t、core は z₁、groups は遷移ごとの行。
struct TransitionValues {
  AttentionValues first, second;
  int32_t* groups;
  uint16_t *packed, *held, *entered, *residual, *normalized, *raised, *activated, *core;
  float* inverseRms;
  ProductValues product;
  RiverCostValues river;

  TransitionValues(const TransitionShape& s, Slices& slices) : first(s, slices), second(s, slices) {
    const Counts n(s);
    groups = slices.take<int32_t>(n.transitions);
    packed = slices.take<uint16_t>(n.transitions * kPackedWidth);
    held = slices.take<uint16_t>(n.transitions * kHidden);
    entered = slices.take<uint16_t>(n.transitions * kHidden);
    residual = slices.take<uint16_t>(n.whole * kHidden);
    normalized = slices.take<uint16_t>(n.transitions * kHidden);
    raised = slices.take<uint16_t>(n.whole * s.ffn);
    activated = slices.take<uint16_t>(n.transitions * s.ffn);
    core = slices.take<uint16_t>(n.transitions * kHidden);
    inverseRms = slices.take<float>(n.transitions);
    product = productValues(s, n.whole, slices);
    river = riverCostValues(s, n.whole, slices);
  }
};

// 逆伝播の途中の値。residual・attended・query・score は、2 段で同じ場所を使う。mixed は x の勾配。
struct TransitionGradients {
  uint16_t *residual, *attended, *query, *core, *raised, *mixed, *entered, *held, *packed;
  uint16_t* keyValues[kStages];
  float* score;
  ProductGradients product;
  RiverCostGradients river;

  TransitionGradients(const TransitionShape& s, Slices& slices) {
    const Counts n(s);
    residual = slices.take<uint16_t>(n.whole * kHidden);
    attended = slices.take<uint16_t>(n.transitions * kAttention);
    query = slices.take<uint16_t>(n.transitions * kAttention);
    core = slices.take<uint16_t>(n.transitions * kHidden);
    raised = slices.take<uint16_t>(n.transitions * s.ffn);
    mixed = slices.take<uint16_t>(n.transitions * kHidden);
    entered = slices.take<uint16_t>(n.transitions * kHidden);
    held = slices.take<uint16_t>(n.transitions * kHidden);
    packed = slices.take<uint16_t>(n.transitions * s.embedded * kFieldWidth);
    for (uint16_t*& keyValue : keyValues) keyValue = slices.take<uint16_t>(n.tokens * kHidden);
    score = slices.take<float>(n.transitions * s.heads * s.fixed);
    product = productGradients(s, slices);
    river = riverCostGradients(s, slices);
  }
};

int packedColumns(const TransitionShape& s) { return s.embedded * kFieldWidth + s.flags + s.scalars + s.exact; }

bool validSegments(const SegmentLayout& layout) {
  if (layout.count != kKeySegments || layout.codeWidth != kFixed + kKeySegments * kTiles) return false;
  int rows = 0;
  for (int i = 0; i < kKeySegments; ++i) {
    const SegmentSpan& span = layout.spans[i];
    if (span.column != kFixed + i * kTiles || span.firstRow != rows || span.rows < 1 || span.rows > 256) return false;
    rows += span.rows;
  }
  return layout.tableRows == rows;
}

void check(const TransitionShape& s) {
  const auto column = [&](int i) { return i >= 0 && i < s.fieldWidth; };
  bool fields = s.embedded > 0 && s.embedded <= kMaxTransitionFields && s.flags >= 0 &&
                s.flags <= kMaxTransitionFields && s.scalars >= 0 && s.scalars <= kPackedWidth && s.exact >= 0 &&
                s.exact <= kPackedWidth && s.tableRows > 0 && s.tableRows <= kMaxFieldRows &&
                packedColumns(s) <= kPackedWidth && packedColumns(s) > kPackedWidth - kMatrixTile &&
                column(s.mainTile) && column(s.callDiscard);
  for (int i = 0; fields && i < s.embedded; ++i) {
    fields &= column(s.embeddedColumns[i]) && s.offsets[i] >= 0 && s.offsets[i] < s.tableRows;
  }
  for (int i = 0; fields && i < s.flags; ++i) fields &= column(s.flagColumns[i]);
  const int64_t padded = static_cast<int64_t>(s.transitions) + kFeedForwardRows;
  const bool tokens =
      s.transitions > 0 && s.rows > 0 && s.tiles == kTiles && s.fixed == kFixed && s.heads == kHeads && s.ffn > 0 &&
      s.ffn % tile::kChunk == 0 && s.codes > 0 && s.codes <= 256 && s.river == kRiverWidth && s.product.width > 0 &&
      s.product.width % tile::kChunk == 0 && s.firstTransition >= 0 && s.firstTransition < s.rowWidth && s.count >= 0 &&
      s.count < s.rowWidth && padded * std::max(kHidden, s.ffn) <= INT32_MAX &&
      padded * s.product.width <= INT32_MAX / 2 && static_cast<int64_t>(s.rows) * kFixed * kHidden <= INT32_MAX;
  if (!fields || !tokens || !validSegments(s.layout)) {
    throw std::invalid_argument("invalid transition shape " + std::to_string(s.transitions) + " x " +
                                std::to_string(s.rows) + " x " + std::to_string(s.fixed) + ", fields " +
                                std::to_string(s.embedded) + " + " + std::to_string(s.flags) + " + " +
                                std::to_string(s.scalars) + " + " + std::to_string(s.exact));
  }
}

RowRanges rowRanges(const TransitionShape& s, const TransitionInputs& inputs) {
  return {inputs.ranges, s.rowWidth, s.firstTransition, s.count};
}

TableAttention attentionShape(const TransitionShape& s, float scale, bool segmented) {
  TableAttention shape{s.transitions,      s.rows, s.fixed, s.tiles, s.heads, s.codes, kHidden,
                       s.layout.codeWidth, {},     scale};
  if (segmented) shape.layout = s.layout;
  return shape;
}

}  // namespace

LayerMemory transitionMemory(const TransitionShape& shape) {
  check(shape);
  Slices saved(nullptr), scratch(nullptr);
  TransitionValues(shape, saved);
  TransitionGradients(shape, scratch);
  return {saved.used(), scratch.used()};
}

void transitionForward(const TransitionShape& s, float epsilon, float scale, const TransitionParameters& p,
                       const TransitionInputs& inputs, void* saved, uint16_t* output, gpu::Stream stream) {
  check(s);
  Slices slices(saved);
  const TransitionValues v(s, slices);
  const Counts n(s);
  constexpr size_t kSquare = static_cast<size_t>(kHidden) * kHidden, kHalf = kSquare / 2;
  const int count = s.transitions, bundles = blocks(count, kFeedForwardRows);
  const Span<const uint16_t> tokens{inputs.states, n.tokens * kHidden};
  const RowRanges ranges = rowRanges(s, inputs);

  groupKernel<<<dim3(blocks(s.rows, tile::kThreads)), dim3(tile::kThreads), 0, stream>>>(
      {s, inputs.ranges, {v.groups, n.transitions}});
  packKernel<<<dim3(blocks(static_cast<int64_t>(count) * (kPackedWidth / 8), tile::kThreads)), dim3(tile::kThreads), 0,
               stream>>>({s, inputs, p.fields.value, v.packed});
  StatesArgs states{};
  states.tokens = static_cast<int>(n.tokens);
  states.states = tokens;
  const LinearLayer* const pairs[kStages] = {&p.keyValue, &p.rereadKeyValue};
  uint16_t* const keyValues[kStages] = {v.first.keyValue, v.second.keyValue};
  for (int i = 0; i < kStages; ++i) {
    states.weights[i] = {pairs[i]->weight, kSquare};
    states.biases[i] = {pairs[i]->bias, kHidden};
    states.keyValues[i] = {keyValues[i], n.tokens * kHidden};
  }
  statesKernel<<<dim3(blocks(states.tokens, kFeedForwardRows)), dim3(tile::kThreads), 0, stream>>>(states);
  EntryArgs entry{};
  entry.shape = s;
  entry.inputs = inputs;
  entry.groups = v.groups;
  entry.states = tokens;
  entry.packed = {v.packed, n.transitions * kPackedWidth};
  entry.projectWeight = {p.project.weight, static_cast<size_t>(kHidden) * kPackedWidth};
  entry.entryWeight = {p.tileEntry.weight, kSquare};
  entry.projectBias = {p.project.bias, kHidden};
  entry.held = {v.held, n.transitions * kHidden};
  entry.output = {v.entered, n.transitions * kHidden};
  entryKernel<<<dim3(bundles), dim3(tile::kThreads), 0, stream>>>(entry);
  PRISM_GPU(gpu::lastError());

  const ProjectionShape asked{count, count, kHidden, epsilon};
  projection(asked,
             {v.entered, p.query.weight, p.queryNorm.value, p.query.bias, v.first.normalized, v.first.query, nullptr,
              v.first.inverseRms},
             stream);
  tableAttentionForward(attentionShape(s, scale, true),
                        {v.first.query, v.first.keyValue, p.codeKey.value, p.codeValue.value, p.segments.value,
                         inputs.codes, v.groups, ranges},
                        v.first.attended, v.first.probs, stream);
  riverCostForward(s, p.river, inputs, v.groups, v.entered, v.river, stream);
  feedForward(
      {count, kHidden, s.ffn, epsilon},
      {v.river.joined, v.first.attended, p.output.weight, p.up.weight, p.down.weight, p.output.bias, p.ffnNorm.value,
       p.up.bias, p.down.bias, v.core, v.residual, v.normalized, v.raised, v.activated, v.inverseRms},
      stream);
  projection(asked,
             {v.core, p.rereadQuery.weight, p.rereadNorm.value, p.rereadQuery.bias, v.second.normalized, v.second.query,
              nullptr, v.second.inverseRms},
             stream);
  tableAttentionForward(attentionShape(s, scale, false),
                        {v.second.query, v.second.keyValue, p.rereadKey.value, p.rereadValue.value, nullptr,
                         inputs.codes, v.groups, ranges},
                        v.second.attended, v.second.probs, stream);
  exitKernel<<<dim3(bundles), dim3(tile::kThreads), 0, stream>>>({count,
                                                                  {v.core, n.transitions * kHidden},
                                                                  {v.second.attended, n.transitions * kAttention},
                                                                  {p.rereadOutput.weight, kHalf},
                                                                  {p.rereadOutput.bias, kHidden},
                                                                  {output, n.transitions * kHidden}});
  PRISM_GPU(gpu::lastError());
  productForward(s, epsilon, p.product, inputs.states, v.groups, v.product, output, stream);
}

void transitionBackward(const TransitionShape& s, float epsilon, float scale, const TransitionParameters& p,
                        const TransitionInputs& inputs, void* saved, void* scratch, const uint16_t* gradOutput,
                        const float* gradLeading, uint16_t* gradStates, gpu::Stream stream) {
  check(s);
  Slices savedSlices(saved), scratchSlices(scratch);
  const TransitionValues v(s, savedSlices);
  const TransitionGradients g(s, scratchSlices);
  const Counts n(s);
  constexpr size_t kSquare = static_cast<size_t>(kHidden) * kHidden, kHalf = kSquare / 2;
  const int count = s.transitions, bundles = blocks(count, kFeedForwardRows), tokens = static_cast<int>(n.tokens);
  const RowRanges ranges = rowRanges(s, inputs);
  const ProjectionShape asked{count, count, kHidden, epsilon};

  productBackward(s, p.product, inputs.states, v.groups, ranges, v.product, g.product, gradOutput, gradLeading, stream);
  gradOutput = g.product.input;
  gradLeading = g.product.leading;
  exitGradientKernel<<<dim3(bundles), dim3(tile::kThreads), 0, stream>>>({count,
                                                                          {gradOutput, n.transitions * kHidden},
                                                                          {p.rereadOutput.turned, kHalf},
                                                                          {g.attended, n.transitions * kAttention},
                                                                          {g.residual, n.whole * kHidden}});
  PRISM_GPU(gpu::lastError());
  layerGradient(count, kHidden, kAttention, gradOutput, v.second.attended, p.rereadOutput, stream);
  tableAttentionBackward(attentionShape(s, scale, false),
                         {v.second.query, v.second.keyValue, p.rereadKey.value, p.rereadValue.value, nullptr,
                          inputs.codes, v.groups, ranges},
                         {v.second.probs, g.attended, g.query, g.keyValues[1], p.rereadKey.gradient,
                          p.rereadValue.gradient, nullptr, g.score},
                         stream);
  projectionGradient(asked,
                     {g.query, nullptr, v.core, g.residual, v.second.normalized, v.second.inverseRms,
                      p.rereadNorm.value, p.rereadQuery.turned, g.core, p.rereadNorm.gradient, p.rereadQuery.gradWeight,
                      p.rereadQuery.gradBias, p.rereadQuery.center, nullptr},
                     stream);
  feedForwardGradient(
      {count, kHidden, s.ffn, epsilon},
      {g.core,          v.first.attended, v.residual,        v.normalized,        v.raised,          v.activated,
       v.inverseRms,    p.ffnNorm.value,  p.output.turned,   p.up.turned,         p.down.turned,     g.mixed,
       g.residual,      g.attended,       g.raised,          p.output.gradWeight, p.output.gradBias, p.ffnNorm.gradient,
       p.up.gradWeight, p.up.gradBias,    p.down.gradWeight, p.down.gradBias,     p.output.center,   p.up.center,
       p.down.center},
      stream);
  riverCostBackward(s, p.river, inputs, v.groups, g.mixed, gradLeading, v.river, g.river, stream);
  gradLeading = g.river.leading;
  tableAttentionBackward(attentionShape(s, scale, true),
                         {v.first.query, v.first.keyValue, p.codeKey.value, p.codeValue.value, p.segments.value,
                          inputs.codes, v.groups, ranges},
                         {v.first.probs, g.attended, g.query, g.keyValues[0], p.codeKey.gradient, p.codeValue.gradient,
                          p.segments.gradient, g.score},
                         stream);
  projectionGradient(
      asked,
      {g.query, nullptr, v.entered, g.residual, v.first.normalized, v.first.inverseRms, p.queryNorm.value,
       p.query.turned, g.entered, p.queryNorm.gradient, p.query.gradWeight, p.query.gradBias, p.query.center, nullptr},
      stream);

  entryGradientKernel<<<dim3(bundles), dim3(tile::kThreads), 0, stream>>>(
      {count,
       s.embedded,
       {g.entered, n.transitions * kHidden},
       {p.project.turned, static_cast<size_t>(kPackedWidth) * kHidden},
       {p.tileEntry.turned, kSquare},
       {g.packed, n.transitions * s.embedded * kFieldWidth},
       {g.held, n.transitions * kHidden}});
  PRISM_GPU(gpu::lastError());
  linearGradient(count, kHidden, packedColumns(s),
                 {g.entered, v.packed, p.project.gradWeight, p.project.gradBias, p.project.center, kPackedWidth},
                 stream);
  layerGradient(count, kHidden, kHidden, g.entered, v.held, p.tileEntry, stream);

  StatesGradientArgs states{};
  states.shape = s;
  states.inputs = inputs;
  const LinearLayer* const pairs[kStages] = {&p.keyValue, &p.rereadKeyValue};
  for (int i = 0; i < kStages; ++i) {
    states.gradKeyValues[i] = {g.keyValues[i], n.tokens * kHidden};
    states.weights[i] = {pairs[i]->turned, kSquare};
  }
  states.gradHeld = {g.held, n.transitions * kHidden};
  states.gradLeading = gradLeading;
  states.gradStates = {gradStates, n.tokens * kHidden};
  const size_t sharedBytes = trainingSharedBytes<StatesGradientShared>(statesGradientKernel);
  statesGradientKernel<<<dim3(s.rows), dim3(tile::kThreads), sharedBytes, stream>>>(states);
  fieldGradientKernel<<<dim3(blocks(count, kFieldSpan)), dim3(tile::kThreads), 0, stream>>>(
      {s, inputs.fields, g.packed, p.fields.gradient});
  PRISM_GPU(gpu::lastError());
  for (int i = 0; i < kStages; ++i) {
    layerGradient(tokens, kHidden, kHidden, g.keyValues[i], inputs.states, *pairs[i], stream);
  }
}

}  // namespace prism::PRISM_RULE::training
