#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "inference/tokens.h"
#include "inference/transition/board_facts.h"
#include "inference/width.h"
#include "training/encoder_layer.h"
#include "training/fixed_attention.h"
#include "training/rms_norm.h"
#include "training/device_lines.h"
#include "training/device_sum.h"
#include "training/layer_launch.h"
#include "training/layer_tiles.h"
#include "training/gradient_tiles.h"
#include "training/trunk.h"
#include "training/river_board.h"
#include "backend/training_shared.h"

namespace prism::PRISM_RULE::training {
namespace {

// 幹。固定のトークン（局・席・牌）とイベントを埋め込み、入口の盤の段、Attention の層と盤の段の組、最後の正規化を順に通す。状態と途中の表現は BF16、
// 積の累積・統計・表・バイアスは FP32、⌊·⌉ は BF16 への 1 回の丸め。
//
//   t = ⌊⌊p⌉·Wpᵀ + bp⌉（p は、表の行・数値のまま使うフィールド・数値の並びで、重みは型ごと）
//   X₀ = [盤₁(盤₀(t の固定のトークン)), t のイベント]、Yᵢ = 層ᵢ(Xᵢ)、Xᵢ₊₁ = [盤ᵢ₊₂(Yᵢ の固定のトークン), イベント]
//
// 全ての行の固定のトークンの後にイベントを置く。同じ中身のイベントをまとめ、各層が同じ埋め込みを読む。
constexpr int kColumns = kHidden / kMatrixTile / tile::kWaves;  // ウェーブが受け持つ、出力の列のタイル
constexpr int kRowTiles = kFeedForwardRowTiles;
constexpr int kRowPasses = kFeedForwardRows / tile::kWaves;  // ウェーブが受け持つ、束の行
constexpr int kTileType = 2, kEventType = 3;
constexpr int kMaxInput = 224;         // 入力 p の幅の上限
constexpr int kMaxEmbedded = 208;      // p のうち、表から引く成分の数の上限
constexpr int kMaxTableValues = 6656;  // 型ごとの表の値の数の上限
constexpr int kPartialSpan = 16;       // 部分和を足すカーネルの、スレッドが受け持つ部分和の数

// 表の勾配のワークグループの、ウェーブの数と、ウェーブが受け持つ積のタイルの数の目安。
constexpr int kTableWaves = 16, kTableTiles = 24;
constexpr int kTableThreads = kTableWaves * kWave;
// ワークグループの中では、表の勾配を 2^-(kTableBits + 32) の刻みの整数で足す。和の絶対値は 2^(31 - kTableBits) より小さい事。
constexpr int kTableBits = 12;

static_assert(kHidden / 8 == kWave, "a wave must hold one token");

// 束の行ごとの、幅 width の 8 成分のベクトルを、スレッドが分け合う時の、1 スレッドの受け持ちの数。
constexpr int vectorPasses(int width) { return (kFeedForwardRows * (width / 8) + tile::kThreads - 1) / tile::kThreads; }

int inputWidth(const TokenFields& f) { return f.embedded * f.dimension + f.dense + f.scalars; }

// 入力 p を置く幅。
__host__ __device__ inline int packedWidth(const TokenFields& f) {
  return (f.embedded * f.dimension + f.dense + f.scalars + kMatrixTile - 1) / kMatrixTile * kMatrixTile;
}

// 1 回の起動で計算する、全ての型のトークン。ワークグループは、1 つの型の続きの span 個までを受け持つ。
struct TokenGrid {
  TokenFields fields[kTokenTypes];
  int firstGroup[kTokenTypes], tokens[kTokenTypes], span[kTokenTypes];
  int fixed;
};

struct TokenGroup {
  int type, token0, rows;
};

__device__ __forceinline__ TokenGroup tokenGroup(const TokenGrid& grid, int group) {
  int type = 0;
#pragma unroll
  for (int i = 1; i < kTokenTypes; ++i) {
    type += group >= grid.firstGroup[i];
  }
  const int token0 = (group - grid.firstGroup[type]) * grid.span[type];
  return {type, token0, min(grid.span[type], grid.tokens[type] - token0)};
}

// 固定のトークンの、行ごとに並べた配列の中の番号。
__device__ __forceinline__ int fixedPosition(const TokenGrid& grid, const TokenFields& f, int token) {
  const int row = token / f.perRow;
  return row * grid.fixed + f.first + token - row * f.perRow;
}

// フィールドの列と、値の読み方。起動の引数はスレッドごとに違う番号で読むと遅いので、共有メモリに写して読む。
struct SharedFields {
  int embeddedColumns[kMaxTokenFields], offsets[kMaxTokenFields], denseColumns[kMaxTokenFields];
  float scales[kMaxTokenFields];
};

__device__ __forceinline__ void shareFields(SharedFields& shared, const TokenFields& f, const TileThread& at) {
  if (at.wave != 0) {
    return;
  }
#pragma unroll
  for (int i = 0; i < kMaxTokenFields; ++i) {
    const int embedded = f.embeddedColumns[i], offset = f.offsets[i], dense = f.denseColumns[i], unit = f.units[i];
    if (at.lane == i) {
      shared.embeddedColumns[i] = embedded;
      shared.offsets[i] = offset;
      shared.denseColumns[i] = dense;
      shared.scales[i] = 1.0f / static_cast<float>(unit);
    }
  }
}

// sum += 共有メモリの行 · 重みの列のタイル first〜first + Columns - 1。行の幅は、16 成分のステップ steps 個で、値は起動ごとに違ってよい。重みの次の
// ステップを、前のステップの積の裏で読む。
template <int Columns, int Rows, int Stride>
__device__ __forceinline__ void multiplySteps(SumFragment (&sum)[Rows / 16][Columns],
                                              const uint16_t (&rows)[Rows][Stride], const Span<const uint16_t>& weight,
                                              int steps, int first, const TileThread& at, Bounds& bounds) {
  const tile::FragmentWeights fragments = tile::fragmentWeights(weight, steps * kMatrixTile, at.column);
  const size_t span = static_cast<size_t>(steps) * tile::kFragmentElements;
  int base[Columns];
  Bf16Fragment even[Columns], odd[Columns], own[Rows / 16];
#pragma unroll
  for (int j = 0; j < Columns; ++j) {
    base[j] = static_cast<int>(sizeof(uint16_t) * bounds.index((first + j) * span, span, weight.limit));
    even[j] = matrix::fragmentAt(fragments, base[j]);
  }
#pragma unroll
  for (int m = 0; m < Rows / 16; ++m) {
    own[m] = matrix::fragmentOfRow(&rows[m * kMatrixTile + at.column][0]);
  }
  // 1 つのステップの積。読み終えた行のフラグメントは、ステップ next の物に替える。
  const auto accumulate = [&](const Bf16Fragment(&weights)[Columns], int next) {
#pragma unroll
    for (int m = 0; m < Rows / 16; ++m) {
#pragma unroll
      for (int j = 0; j < Columns; ++j) {
        sum[m][j] = mma(own[m], weights[j], sum[m][j]);
      }
      own[m] = matrix::fragmentOfRow(&rows[m * kMatrixTile + at.column][next * kMatrixTile]);
      device::scheduleLoads();
    }
  };
#pragma unroll 1
  for (int k = 0; k < steps; k += 2) {
    const int second = min(k + 1, steps - 1), third = min(k + 2, steps - 1);
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      odd[j] = matrix::fragmentAt(fragments, base[j] + second * tile::kFragmentBytes);
    }
    device::scheduleLoads();
    accumulate(even, second);
    if (second == k) {
      break;
    }
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      even[j] = matrix::fragmentAt(fragments, base[j] + third * tile::kFragmentBytes);
    }
    device::scheduleLoads();
    accumulate(odd, third);
  }
}

struct EmbedArgs {
  TokenGrid grid;
  const uint8_t* categories[kTokenTypes];
  const uint16_t* scalars[kTokenTypes];
  const float* tables[kTokenTypes];
  Span<const uint16_t> weights[kTokenTypes];
  Span<const float> biases[kTokenTypes];
  Span<uint16_t> packed[kTokenTypes];
  Span<uint16_t> fixedTokens, events[kMaxTrunkLayers];
  int copies;  // events の数
};

struct alignas(16) EmbedShared : StreamTile<kHidden> {
  SharedFields fields;
};

// トークンの埋め込み。入力 p [トークン, packedWidth] も書く。
__global__ PRISM_BLOCK_BOUNDS(tile::kThreads, 3) void embedKernel(EmbedArgs args) {
  constexpr int kVectorPasses = vectorPasses(kMaxInput);
  __shared__ EmbedShared shared;
  const TileThread at(threadIdx.x);
  const TokenGroup group = tokenGroup(args.grid, blockIdx.x);
  const TokenFields& f = args.grid.fields[group.type];
  const int width = packedWidth(f), vectors = width / 8;
  const int parts = f.dimension / 8, embeddedVectors = f.embedded * parts;
  const uint8_t* categories = args.categories[group.type] + static_cast<size_t>(group.token0) * f.width;
  const uint16_t* scalars = args.scalars[group.type];
  const float* table = args.tables[group.type];
  Bounds bounds;
  shareFields(shared.fields, f, at);
  tile::barrier();

  // 表の行の番号か、数値のままの 8 成分を、受け持ちの全部について先に読む。
  int row[kVectorPasses], vector[kVectorPasses], entry[kVectorPasses];
  float values[kVectorPasses][8];
#pragma unroll
  for (int pass = 0; pass < kVectorPasses; ++pass) {
    const int item = pass * tile::kThreads + at.tid;
    row[pass] = item / vectors;
    vector[pass] = item - row[pass] * vectors;
    entry[pass] = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      values[pass][i] = 0.0f;
    }
    if (row[pass] >= group.rows) {
      continue;
    }
    const uint32_t category = row[pass] * f.width;
    if (vector[pass] < embeddedVectors) {
      const int field = vector[pass] / parts;
      entry[pass] =
          shared.fields.offsets[field] + *placeOf<uint8_t>(categories, category + shared.fields.embeddedColumns[field]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int dense = (vector[pass] - embeddedVectors) * 8 + i, scalar = dense - f.dense;
        if (dense < f.dense) {
          values[pass][i] =
              static_cast<float>(*placeOf<uint8_t>(categories, category + shared.fields.denseColumns[dense])) *
              shared.fields.scales[dense];
        } else if (scalar < f.scalars) {
          values[pass][i] = bf16Float(*placeOf<uint16_t>(scalars, (group.token0 + row[pass]) * f.scalars + scalar));
        }
      }
    }
  }
#pragma unroll
  for (int pass = 0; pass < kVectorPasses; ++pass) {
    if (row[pass] < group.rows && vector[pass] < embeddedVectors) {
      loadRows(*placeOf<float[8]>(table, entry[pass] * f.dimension + vector[pass] % parts * 8), values[pass]);
    }
  }
#pragma unroll
  for (int pass = 0; pass < kVectorPasses; ++pass) {
    if (row[pass] < kFeedForwardRows) {
      const RoundedVector value(values[pass]);
      *reinterpret_cast<u32x4*>(&shared.stream[row[pass]][vector[pass] * 8]) = value;
      if (row[pass] < group.rows) {
        storeResult(args.packed[group.type], static_cast<uint32_t>(group.token0 + row[pass]) * width + vector[pass] * 8,
                    value, bounds);
      }
    }
  }
  tile::barrier();

  SumFragment sum[kRowTiles][kColumns] = {};
  multiplySteps<kColumns>(sum, shared.stream, args.weights[group.type], width / kMatrixTile, at.wave * kColumns, at,
                          bounds);
  RoundedVector result[kRowTiles][kColumns];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    const Span<const float>& bias = args.biases[group.type];
    const float offset =
        matrix::load(bias.data, bias.limit, (at.wave * kColumns + j) * kMatrixTile + at.column, bounds);
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      result[m][j] = roundProduct(f32x8(sum[m][j]), offset);
    }
  }
  tile::barrier();
  storeTiles(shared.stream, result, at.wave * kColumns, at);
  tile::barrier();
  // ウェーブは 1 回に 1 つのトークンを書く。
#pragma unroll
  for (int pass = 0; pass < kRowPasses; ++pass) {
    const int own = pass * tile::kWaves + at.wave;
    if (own < group.rows) {
      const u32x4 value = *reinterpret_cast<const u32x4*>(&shared.stream[own][8 * at.lane]);
      if (group.type == kEventType) {
        for (int i = 0; i < args.copies; ++i) {
          storeResult(args.events[i], static_cast<uint32_t>(group.token0 + own) * kHidden + 8 * at.lane, value, bounds);
        }
      } else {
        storeResult(args.fixedTokens,
                    static_cast<uint32_t>(fixedPosition(args.grid, f, group.token0 + own)) * kHidden + 8 * at.lane,
                    value, bounds);
      }
    }
  }
  bounds.trap();
}

struct EmbedGradientArgs {
  TokenGrid grid;
  const uint8_t* categories[kTokenTypes];
  Span<const uint16_t> weights[kTokenTypes];
  float* gradTables[kTokenTypes];
  Span<const uint16_t> fixedTokens, events;
};

struct alignas(16) EmbedGradientShared {
  int64_t table[kMaxTableValues];
  int64_t unused[8];  // 表から引いた物ではない成分の、捨てる和
};

// 入力 p の 8 成分の束の、フィールドと、その中の番号。
struct FieldVector {
  int field, part;

  __device__ __forceinline__ FieldVector next(int parts) const {
    return part + 1 < parts ? FieldVector{field, part + 1} : FieldVector{field + 1, 0};
  }
};

// 埋め込みの逆伝播のうち、表の勾配。ウェーブは、16 個のトークンの勾配をレジスタに持って、表から引いた成分の列のタイルを順に計算する。表の勾配は、
// ワークグループの中で表の行ごとに足してから、全体の表へまとめて足す。
__global__ __launch_bounds__(kTableThreads) void embedGradientKernel(EmbedGradientArgs args) {
  constexpr int kSteps = kHidden / kMatrixTile;
  constexpr int kAhead = 2, kRing = 4;             // 重みを先に読むステップの数と、置き場の数
  constexpr int kPartBytes = 8 * sizeof(int64_t);  // 表の 8 成分の束
  static_assert(kSteps % kRing == 0);
  PRISM_TRAINING_SHARED(EmbedGradientShared, shared);
  const TileThread at(threadIdx.x);
  const TokenGroup group = tokenGroup(args.grid, blockIdx.x);
  const TokenFields& f = args.grid.fields[group.type];
  const int parts = f.dimension / 8, vectors = f.embedded * parts, tiles = (vectors + 1) / 2;
  const int size = f.tableRows * f.dimension;
  const uint16_t stride = f.dimension * sizeof(int64_t);
  const Span<const uint16_t> source = group.type == kEventType ? args.events : args.fixedTokens;
  const uint8_t* categories = args.categories[group.type] + static_cast<size_t>(group.token0) * f.width;
  const tile::FragmentWeights weights = tile::fragmentWeights(args.weights[group.type], kHidden, at.column);
  Bounds bounds;
  for (int i = 2 * at.tid; i < size; i += 2 * kTableThreads) {
    *reinterpret_cast<u32x4*>(&shared.table[i]) = u32x4{0u, 0u, 0u, 0u};
  }
  tile::barrier();

  // 重みは、次の列のタイルへ移る所でも途切れないように、続けて先に読む。
  Bf16Fragment ring[kRing];
  const int start = tile::fragmentBase<kSteps>(weights, 0, 0, bounds);
#pragma unroll
  for (int k = 0; k < kAhead; ++k) {
    ring[k] = matrix::fragmentAt(weights, start + k * tile::kFragmentBytes);
  }
#pragma unroll 1
  for (int first = at.wave * kMatrixTile; first < group.rows; first += kTableWaves * kMatrixTile) {
    const int row = min(first + at.column, group.rows - 1), token = group.token0 + row;
    const int position = group.type == kEventType ? token : fixedPosition(args.grid, f, token);
    const uint16_t* line = source.data + bounds.index(static_cast<size_t>(position) * kHidden, kHidden, source.limit);
    bf16x16 own[kSteps];
#pragma unroll
    for (int k = 0; k < kSteps; ++k) {
      own[k] = fragment(line + k * kMatrixTile);
    }
    if (first + at.column >= group.rows) {
#pragma unroll
      for (int k = 0; k < kSteps; ++k) {
        own[k] = bf16x16{};
      }
    }
    Bf16Fragment gradient[kSteps];
#pragma unroll
    for (int k = 0; k < kSteps; ++k) gradient[k] = rowFragment<Bf16Fragment>(own[k]);
    // 積の要素 v のトークンの、フィールドの列の始まり。
    uint32_t record[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      record[v] = static_cast<uint32_t>(min(first + accumulatorRow(v, at.half), group.rows - 1) * f.width);
    }
    FieldVector lower{0, 0};
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      const FieldVector upper = lower.next(parts);
      const bool found = upper.field < f.embedded;
      const int other = found ? upper.field : 0;
      const int columns[2] = {uniform(f.embeddedColumns[lower.field]), uniform(f.embeddedColumns[other])};
      const int targets[2] = {uniform(f.offsets[lower.field] * stride + lower.part * kPartBytes),
                              uniform(found ? f.offsets[other] * stride + upper.part * kPartBytes
                                            : static_cast<int>(offsetof(EmbedGradientShared, unused)))};
      const bool high = at.column >= 8;
      const uint32_t column = high ? columns[1] : columns[0];
      const uint32_t target = (high ? targets[1] : targets[0]) + (at.column & 7) * sizeof(int64_t);
      const uint32_t step = high && !found ? 0 : stride;
      uint32_t category[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        category[v] = ((Global<const uint8_t>*)categories)[record[v] + column];
      }
      const int base = tile::fragmentBase<kSteps>(weights, tile, 0, bounds);
      const int following = tile::fragmentBase<kSteps>(weights, tile + 1 < tiles ? tile + 1 : 0, 0, bounds);
      SumFragment product = {};
      opaque(product);
#pragma unroll
      for (int k = 0; k < kSteps; ++k) {
        const int ahead = k + kAhead;
        ring[ahead % kRing] =
            matrix::fragmentAt(weights, (ahead < kSteps ? base : following) + ahead % kSteps * tile::kFragmentBytes);
        device::scheduleLoads();
        product = mma(gradient[k], ring[k % kRing], product);
        device::scheduleLoads();
      }
      opaque(product);
      const f32x8 sums(product);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        addShared(reinterpret_cast<int64_t*>(reinterpret_cast<char*>(&shared) + category[v] * step + target),
                  wideFixedPoint(nearestBf16(sums[v]), kTableBits));
        if (v == 3) {
          device::scheduleLoads();
        }
      }
      lower = upper.next(parts);
    }
  }
  tile::barrier();
  for (int i = at.tid; i < size; i += kTableThreads) {
    const int64_t sum = shared.table[i];
    if (sum != 0) {
      addGlobal(args.gradTables[group.type] + i, ldexpf(static_cast<float>(sum), -kTableBits - 32));
    }
  }
  bounds.trap();
}

struct PartialSumArgs {
  const float* parts;
  float* target;
  int count, outputs, inputs;
};

// 部分和 [count, outputs, inputs] を全て足して、転置した [inputs, outputs] に足す。スレッドは 1 つの要素の、続きの kPartialSpan 個を受け持つ。
__global__ __launch_bounds__(tile::kThreads) void partialSumKernel(PartialSumArgs args) {
  const int element = blockIdx.x * tile::kThreads + threadIdx.x, size = args.outputs * args.inputs;
  if (element >= size) {
    return;
  }
  const int begin = blockIdx.y * kPartialSpan;
  float values[kPartialSpan];
#pragma unroll
  for (int i = 0; i < kPartialSpan; ++i) {
    values[i] = args.parts[static_cast<size_t>(min(begin + i, args.count - 1)) * size + element];
  }
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kPartialSpan; ++i) {
    sum += begin + i < args.count ? values[i] : 0.0f;
  }
  const int output = element / args.inputs;
  addGlobal(args.target + static_cast<size_t>(element - output * args.inputs) * args.outputs + output, sum);
}

void addPartialSums(const float* parts, int count, int outputs, int inputs, float* target, gpu::Stream stream) {
  partialSumKernel<<<dim3(blocks(static_cast<int64_t>(outputs) * inputs, tile::kThreads), blocks(count, kPartialSpan)),
                     dim3(tile::kThreads), 0, stream>>>({parts, target, count, outputs, inputs});
  PRISM_GPU(gpu::lastError());
}

// トークンの数。fixed は全ての行の固定のトークン、all はイベントも足した数、tokens は、イベントを中身ごとに 1 つと数えた数。placed は、キーとバリューの
// 勾配の行の数。
struct Counts {
  size_t rows, fixed, all, tokens, placed, tiles;
  int typed[kTokenTypes];

  explicit Counts(const TrunkShape& s)
      : rows(s.rows),
        fixed(rows * s.fixed),
        all(fixed + s.events),
        tokens(fixed + s.contents),
        placed(all + s.repeated),
        tiles(rows * kTiles) {
    for (int i = 0; i < kTokenTypes; ++i) typed[i] = i == kEventType ? s.contents : s.rows * s.tokens[i].perRow;
  }
};

// 層の後半の演算が、束の切り上げまで使う行の数。
size_t padded(size_t tokens) { return (tokens + kFeedForwardRows - 1) / kFeedForwardRows * kFeedForwardRows; }

// 盤の段の値のうち、逆伝播が読む物。
struct BoardValues {
  uint16_t *channels, *hidden;
  float* inverseRms;

  BoardValues(const TrunkShape& s, Slices& slices) {
    const Counts n(s);
    channels = slices.take<uint16_t>(n.rows * s.sets * kBoardChannels);
    hidden = slices.take<uint16_t>(n.tiles * kBoardChannels);
    inverseRms = slices.take<float>(n.tiles);
  }
};

// 層の値のうち、逆伝播が読む物。名前は、層の前半と後半の配列（ProjectionArrays・FeedForwardArrays）と同じ。input は X、output は Y。
struct LayerValues {
  uint16_t *input, *normalized, *query, *keyValue, *attended, *output;
  uint16_t *residual, *forwardNormalized, *raised, *activated;
  float *inverseRms, *attendedValues, *forwardInverseRms;
  float *floors, *squares;

  LayerValues(const TrunkShape& s, Slices& slices) {
    const Counts n(s);
    const size_t queries = n.fixed;
    input = slices.take<uint16_t>(n.tokens * kHidden);
    normalized = slices.take<uint16_t>(n.tokens * kHidden);
    query = slices.take<uint16_t>(queries * kAttention);
    keyValue = slices.take<uint16_t>(n.tokens * kHidden);
    attended = slices.take<uint16_t>(queries * kAttention);
    output = slices.take<uint16_t>(queries * kHidden);
    residual = slices.take<uint16_t>(padded(queries) * kHidden);
    forwardNormalized = slices.take<uint16_t>(queries * kHidden);
    raised = slices.take<uint16_t>(padded(queries) * s.ffn);
    activated = slices.take<uint16_t>(queries * s.ffn);
    inverseRms = slices.take<float>(n.tokens);
    attendedValues = slices.take<float>(queries * kAttention);
    forwardInverseRms = slices.take<float>(queries);
    floors = slices.take<float>(n.rows * s.heads * kAttentionFloors);
    squares = slices.take<float>(n.rows * s.heads * kAttentionSquares);
  }

  FixedAttentionValues fixedAttention() const { return {attendedValues, floors, squares}; }
};

// 順伝播が残し、逆伝播が読む値。notes はキーの印、mixed は最後の盤の段の出力。
struct TrunkValues {
  uint32_t* notes;
  uint16_t *packed[kTokenTypes], *entries[kEntryStages], *mixed;
  std::vector<BoardValues> boards;
  std::vector<LayerValues> layers;
  float* inverseRms;
  RiverValues river;

  TrunkValues(const TrunkShape& s, Slices& slices) {
    const Counts n(s);
    notes = slices.take<uint32_t>(n.all);
    for (int i = 0; i < kTokenTypes; ++i) {
      packed[i] = slices.take<uint16_t>(static_cast<size_t>(n.typed[i]) * packedWidth(s.tokens[i]));
    }
    for (uint16_t*& entry : entries) entry = slices.take<uint16_t>(n.fixed * kHidden);
    for (int i = 0; i < kEntryStages + s.layers; ++i) boards.emplace_back(s, slices);
    for (int i = 0; i < s.layers; ++i) layers.emplace_back(s, slices);
    mixed = slices.take<uint16_t>(n.fixed * kHidden);
    inverseRms = slices.take<float>(n.fixed);
    river = riverValues(s, slices);
  }

  // 盤の段 stage の、入力と出力。
  uint16_t* boardInput(int stage) const {
    return stage < kEntryStages ? entries[stage] : layers[stage - kEntryStages].output;
  }
  uint16_t* boardOutput(int stage) const {
    if (stage + 1 < kEntryStages) return entries[stage + 1];
    const size_t layer = stage + 1 - kEntryStages;
    return layer < layers.size() ? layers[layer].input : mixed;
  }
};

// 盤の段の、down の重みの勾配を仕上げる元の和の数。
constexpr size_t kBoardPartial = static_cast<size_t>(kBoardChannels) * kHidden;

// 逆伝播の途中の値。inputs は層ごとの X の勾配で、固定のトークンの分は、前の盤の段の逆伝播が書き換える。boardPartials は盤の段ごとに kBoardPartial 個。
// ほかの配列は、全ての層で同じ場所を使う。
struct TrunkGradients {
  uint16_t *states, *inputs[kMaxTrunkLayers];
  uint16_t *residual, *attended, *query, *keyValue, *raised, *mixed, *boardHidden, *boardLearned;
  float *gain, *boardPartials;
  RiverGradients river;

  TrunkGradients(const TrunkShape& s, Slices& slices) {
    const Counts n(s);
    const size_t queries = n.fixed;
    states = slices.take<uint16_t>(n.fixed * kHidden);
    for (int i = 0; i < s.layers; ++i) inputs[i] = slices.take<uint16_t>(n.tokens * kHidden);
    residual = slices.take<uint16_t>(padded(queries) * kHidden);
    attended = slices.take<uint16_t>(queries * kAttention);
    query = slices.take<uint16_t>(queries * kAttention);
    keyValue = slices.take<uint16_t>(n.placed * kHidden);
    raised = slices.take<uint16_t>(queries * s.ffn);
    mixed = slices.take<uint16_t>(queries * kHidden);
    boardHidden = slices.take<uint16_t>(n.tiles * kBoardChannels);
    boardLearned = slices.take<uint16_t>(n.tiles * kBoardChannels + kGradientTile);
    gain = slices.take<float>(static_cast<size_t>(blocks(n.fixed, kNormGainRows)) * kHidden);
    boardPartials = slices.take<float>((kEntryStages + s.layers) * kBoardPartial);
    river = riverGradients(s, slices);
  }
};

// 列番号をデバイスでフィールドや共有メモリの添字にする前に確かめる。
bool validColumns(const TrunkShape& s) {
  const BoardColumns& b = s.columns;
  const RelationColumns& r = s.relation;
  const auto tile = [&](int column) { return column >= 0 && column < b.width; };
  const auto attribute = [&](int column) { return column >= 0 && column < r.width; };
  return s.firstEvent >= 0 && s.firstEvent < s.rowWidth && s.eventCount >= 0 && s.eventCount < s.rowWidth &&
         b.seats == kSeats && b.width == s.tokens[kTileType].width && tile(b.hand) && tile(b.unseen) && tile(b.dora) &&
         tile(b.red) && tile(b.green) && tile(b.melds) && b.melds <= b.width - kSeats && r.width <= kMaxAttributes &&
         attribute(r.tile) && attribute(r.owner) && attribute(r.event) && attribute(r.riichi) &&
         attribute(r.lastDiscard) && attribute(r.link) && attribute(r.safety) && r.safeties == kOpponents &&
         r.safety <= r.width - kOpponents;
}

void check(const TrunkShape& s) {
  bool tokens = true;
  for (int i = 0; i < kTokenTypes; ++i) {
    const TokenFields& f = s.tokens[i];
    constexpr int counts[] = {1, kSeats, kTiles, 0};
    constexpr int first[] = {0, 1, kLeadingTokens};
    tokens &= f.perRow == counts[i] && (i == kEventType || f.first == first[i]);
    if (f.width <= 0 || f.embedded <= 0 || f.embedded > kMaxTokenFields || f.dense < 0 || f.dense > kMaxTokenFields ||
        f.scalars < 0 || f.scalars > kMaxInput || f.dimension <= 0 || f.dimension > kMaxEmbedded ||
        f.dimension % 8 != 0 || f.tableRows <= 0 || f.tableRows > kMaxTableValues / f.dimension) {
      throw std::invalid_argument("invalid token fields");
    }
    tokens &= f.embedded * f.dimension <= kMaxEmbedded && packedWidth(f) <= kMaxInput;
    for (int j = 0; j < f.embedded; ++j) {
      tokens &= f.embeddedColumns[j] >= 0 && f.embeddedColumns[j] < f.width && f.offsets[j] >= 0 &&
                f.offsets[j] < f.tableRows;
    }
    for (int j = 0; j < f.dense; ++j) tokens &= f.denseColumns[j] >= 0 && f.denseColumns[j] < f.width;
  }
  const int64_t all = static_cast<int64_t>(s.rows) * kFixed + s.events + s.repeated + kFeedForwardRows;
  // まとめた中身は、どれも 2 つ以上のイベントが持つ。
  const bool groups = s.repeated >= 0 && s.contents >= s.repeated && s.events >= s.contents &&
                      s.events - s.contents >= s.repeated && (s.repeated > 0 || s.contents == s.events);
  const bool shape = s.rows > 0 && s.fixed == kFixed && s.reserved == 0 && s.segments == kRelationSegments &&
                     s.entries == kRelationEntries && s.longest >= kFixed && s.longest <= kMaxRowTokens &&
                     s.layers > 0 && s.layers <= kMaxTrunkLayers && s.heads == kHeads && s.ffn > 0 &&
                     s.ffn % tile::kChunk == 0 && all <= INT32_MAX / std::max(kHidden, s.ffn) &&
                     s.river == kRiverWidth && s.sets == kBoardSetCount && s.raw == BoardFacts::kCount &&
                     validColumns(s);
  if (!tokens || !groups || !shape) {
    throw std::invalid_argument("invalid trunk shape " + std::to_string(s.rows) + " x " + std::to_string(s.fixed) +
                                " + " + std::to_string(s.events) + " (" + std::to_string(s.contents) + ", " +
                                std::to_string(s.repeated) + " repeated), " + std::to_string(s.layers) + " layers of " +
                                std::to_string(s.heads) + " heads");
  }
}

FixedAttention fixedAttention(const TrunkShape& s, float scale) {
  return {s.rows, s.events, s.contents, s.repeated, s.heads, s.rowWidth, s.firstEvent, s.eventCount, scale};
}

FixedAttentionArrays fixedArrays(const TrunkInputs& inputs, const TrunkValues& v, const LayerValues& l,
                                 const EncoderParameters& w) {
  return {l.query, l.keyValue, v.notes, inputs.rows, inputs.tileRelations, w.relation.value, inputs.groups};
}

BoardShape boardShape(const TrunkShape& s, int stage, float epsilon) {
  return {s.rows, s.fixed, s.fixed - kTiles, s.sets, stage < kEntryStages ? s.raw : 0, epsilon};
}

// 全ての型のトークンの並べ方。span は、型のフィールドから、ワークグループが受け持つトークンの数を決める。返り値は、ワークグループの数。
template <class Extent>
int arrange(const TrunkShape& s, const Counts& n, const Extent& span, TokenGrid& grid) {
  int groups = 0;
  for (int i = 0; i < kTokenTypes; ++i) {
    grid.fields[i] = s.tokens[i];
    for (int& unit : grid.fields[i].units) unit = std::max(unit, 1);
    grid.firstGroup[i] = groups;
    grid.tokens[i] = n.typed[i];
    grid.span[i] = span(s.tokens[i]);
    groups += blocks(n.typed[i], grid.span[i]);
  }
  grid.fixed = s.fixed;
  return groups;
}

// 層の配列の、イベントの分。
Span<uint16_t> eventSpan(const Counts& n, uint16_t* tokens) {
  return {tokens + n.fixed * kHidden, (n.tokens - n.fixed) * kHidden};
}

void embed(const TrunkShape& s, const TrunkParameters& p, const TrunkInputs& inputs, const TrunkValues& v,
           gpu::Stream stream) {
  const Counts n(s);
  EmbedArgs args{};
  const int groups = arrange(s, n, [](const TokenFields&) { return kFeedForwardRows; }, args.grid);
  for (int i = 0; i < kTokenTypes; ++i) {
    const size_t width = packedWidth(s.tokens[i]);
    args.categories[i] = inputs.categories[i];
    args.scalars[i] = inputs.scalars[i];
    args.tables[i] = p.tokens[i].table.value;
    args.weights[i] = {p.tokens[i].project.weight, kHidden * width};
    args.biases[i] = {p.tokens[i].project.bias, kHidden};
    args.packed[i] = {v.packed[i], n.typed[i] * width};
  }
  args.fixedTokens = {v.river.embedded, n.fixed * kHidden};
  args.copies = s.layers;
  for (int i = 0; i < args.copies; ++i) args.events[i] = eventSpan(n, v.layers[i].input);
  embedKernel<<<dim3(groups), dim3(tile::kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

// 表の勾配のワークグループが受け持つ、トークンの数。ウェーブが計算するタイルの数を、どの型でも近くする。
int tableGradientSpan(const TokenFields& f) {
  const int tiles = blocks(f.embedded * f.dimension, kMatrixTile);
  return std::max(kTableTiles / tiles, 1) * kTableWaves * kMatrixTile;
}

void embedGradient(const TrunkShape& s, const TrunkParameters& p, const TrunkInputs& inputs, const TrunkValues& v,
                   const TrunkGradients& g, gpu::Stream stream) {
  const Counts n(s);
  EmbedGradientArgs args{};
  const int groups = arrange(s, n, tableGradientSpan, args.grid);
  for (int i = 0; i < kTokenTypes; ++i) {
    args.categories[i] = inputs.categories[i];
    args.weights[i] = {p.tokens[i].project.turned, static_cast<size_t>(packedWidth(s.tokens[i])) * kHidden};
    args.gradTables[i] = p.tokens[i].table.gradient;
  }
  args.fixedTokens = {g.inputs[0], n.fixed * kHidden};
  args.events = {g.inputs[0] + n.fixed * kHidden, (n.tokens - n.fixed) * kHidden};
  const size_t sharedBytes = trainingSharedBytes<EmbedGradientShared>(embedGradientKernel);
  embedGradientKernel<<<dim3(groups), dim3(kTableThreads), sharedBytes, stream>>>(args);
  PRISM_GPU(gpu::lastError());

  for (int i = 0; i < kTokenTypes; ++i) {
    const TokenFields& f = s.tokens[i];
    const LinearLayer& layer = p.tokens[i].project;
    const int tokens = n.typed[i], width = packedWidth(f);
    if (tokens == 0) continue;
    if (i == kEventType) {
      linearGradient(
          tokens, kHidden, inputWidth(f),
          {args.events.data, v.packed[i], layer.gradWeight, layer.gradBias, layer.center, width, 0, s.events}, stream);
      addRepeatedMean(s, inputs.groups, v.packed[i], width, inputWidth(f), s.events, layer.center, stream);
      continue;
    }
    LinearGradientArgs<FixedRows, DenseRows> fixed{};
    fixed.shape = {tokens, kHidden, inputWidth(f), 0};
    fixed.gradient = {{g.inputs[0], n.fixed * kHidden}, s.fixed, f.first, f.perRow, kHidden};
    fixed.input = {{v.packed[i], static_cast<size_t>(tokens) * width}, width};
    fixed.weight = {layer.gradWeight, static_cast<size_t>(kHidden) * inputWidth(f)};
    fixed.bias = {layer.gradBias, kHidden};
    fixed.center = {layer.center, static_cast<size_t>(inputWidth(f))};
    if (layer.center == nullptr) {
      launchLinearGradient<256, 128, true, false>(fixed, stream);
    } else {
      launchLinearGradient<256, 128, true, true>(fixed, stream);
    }
  }
}

}  // namespace

LayerMemory trunkMemory(const TrunkShape& shape) {
  check(shape);
  Slices saved(nullptr), scratch(nullptr);
  TrunkValues(shape, saved);
  TrunkGradients(shape, scratch);
  return {saved.used(), scratch.used()};
}

void trunkForward(const TrunkShape& s, float epsilon, float scale, const TrunkParameters& p, const TrunkInputs& inputs,
                  void* saved, uint16_t* states, gpu::Stream stream) {
  check(s);
  Slices slices(saved);
  const TrunkValues v(s, slices);
  const Counts n(s);
  const auto mix = [&](int stage) {
    const BoardParameters& b = p.boards[stage];
    boardForward(
        boardShape(s, stage, epsilon), s.columns, inputs.neighbors,
        {v.boardInput(stage), inputs.categories[kTileType], b.gain.value, b.down.weight, b.mix.weight, b.up.weight,
         v.boardOutput(stage), v.boards[stage].channels, v.boards[stage].hidden, v.boards[stage].inverseRms},
        stream);
  };
  keyNotes(fixedAttention(s, scale), s.relation, inputs.relation, inputs.rows, v.notes, stream);
  embed(s, p, inputs, v, stream);
  const size_t firstEvent = n.fixed * kHidden;
  riverForward(s, epsilon, p.river, inputs, v.notes + n.fixed, v.layers[0].input + firstEvent, v.river, v.entries[0],
               stream);
  for (int stage = 0; stage < kEntryStages; ++stage) mix(stage);
  for (int i = 0; i < s.layers; ++i) {
    const EncoderParameters& w = p.layers[i];
    const LayerValues& l = v.layers[i];
    const int tokens = static_cast<int>(n.tokens), queries = static_cast<int>(n.fixed);
    projection(
        {tokens, queries, kHidden, epsilon},
        {l.input, w.qkv.weight, w.attentionGain.value, w.qkv.bias, l.normalized, l.query, l.keyValue, l.inverseRms},
        stream);
    fixedAttentionForward(fixedAttention(s, scale), fixedArrays(inputs, v, l, w), l.attended, l.fixedAttention(),
                          stream);
    feedForward(
        {queries, kHidden, s.ffn, epsilon},
        {l.input, l.attended, w.output.weight, w.up.weight, w.down.weight, w.output.bias, w.gain.value, w.up.bias,
         w.down.bias, l.output, l.residual, l.forwardNormalized, l.raised, l.activated, l.forwardInverseRms},
        stream);
    mix(kEntryStages + i);
  }
  normForward({static_cast<int>(n.fixed), epsilon}, {v.mixed, p.gain.value, states, v.inverseRms}, stream);
}

void trunkBackward(const TrunkShape& s, float epsilon, float scale, const TrunkParameters& p, const TrunkInputs& inputs,
                   void* saved, void* scratch, const uint16_t* gradStates, gpu::Stream stream) {
  check(s);
  Slices savedSlices(saved), scratchSlices(scratch);
  const TrunkValues v(s, savedSlices);
  const TrunkGradients g(s, scratchSlices);
  const Counts n(s);
  const size_t firstEvent = n.fixed * kHidden;
  const int averaged = static_cast<int>(n.all);
  std::vector<NormedGradient> normed;
  PRISM_GPU(gpu::clear(g.boardPartials, 0, v.boards.size() * kBoardPartial * sizeof(float), stream));
  // 盤の段の出力の勾配 gradient を、入力の勾配に書き換える。
  const auto mix = [&](int stage, uint16_t* gradient) {
    const BoardShape shape = boardShape(s, stage, epsilon);
    const BoardParameters& b = p.boards[stage];
    const BoardValues& values = v.boards[stage];
    float* const partial = g.boardPartials + stage * kBoardPartial;
    boardBackward(
        shape, inputs.neighbors,
        {v.boardInput(stage), values.channels, values.hidden, values.inverseRms, b.gain.value, b.down.turned,
         b.mix.turned, b.up.turned, gradient, g.boardHidden, g.boardLearned, partial, b.mix.gradient, b.up.gradient},
        stream);
    normed.push_back(
        {partial, b.down.weight, b.gain.value, b.down.gradient, b.gain.gradient, shape.raw, kBoardChannels});
  };
  normBackward({static_cast<int>(n.fixed), epsilon},
               {v.mixed, p.gain.value, v.inverseRms, gradStates, g.states, g.gain}, stream);
  addPartialSums(g.gain, blocks(n.fixed, kNormGainRows), 1, kHidden, p.gain.gradient, stream);
  for (int i = s.layers - 1; i >= 0; --i) {
    const EncoderParameters& w = p.layers[i];
    const LayerValues& l = v.layers[i];
    const int tokens = static_cast<int>(n.tokens), queries = static_cast<int>(n.fixed);
    uint16_t* const gradient = i + 1 < s.layers ? g.inputs[i + 1] : g.states;
    mix(kEntryStages + i, gradient);
    feedForwardGradient({queries, kHidden, s.ffn, epsilon},
                        {gradient,
                         l.attended,
                         l.residual,
                         l.forwardNormalized,
                         l.raised,
                         l.activated,
                         l.forwardInverseRms,
                         w.gain.value,
                         w.output.turned,
                         w.up.turned,
                         w.down.turned,
                         g.mixed,
                         g.residual,
                         g.attended,
                         g.raised,
                         w.output.gradWeight,
                         w.output.gradBias,
                         w.gain.gradient,
                         w.up.gradWeight,
                         w.up.gradBias,
                         w.down.gradWeight,
                         w.down.gradBias,
                         w.output.center,
                         w.up.center,
                         w.down.center},
                        stream);
    fixedAttentionBackward(fixedAttention(s, scale), fixedArrays(inputs, v, l, w),
                           {g.attended, l.fixedAttention(), g.query, g.keyValue, w.relation.gradient}, stream);
    addRepeatedRows(s, inputs.groups, kHidden, g.keyValue + firstEvent, stream);
    projectionGradient({tokens, queries, kHidden, epsilon},
                       {g.query, g.keyValue, l.input, g.residual, l.normalized, l.inverseRms, w.attentionGain.value,
                        w.qkv.turned, g.inputs[i], w.attentionGain.gradient, w.qkv.gradWeight, w.qkv.gradBias,
                        w.qkv.center, w.centerKeyValue, i + 1 < s.layers ? g.inputs[i + 1] : nullptr, averaged},
                       stream);
    addRepeatedMean(s, inputs.groups, l.normalized + firstEvent, kHidden, kHidden, averaged, w.centerKeyValue, stream);
  }
  for (int stage = kEntryStages - 1; stage >= 0; --stage) mix(stage, g.inputs[0]);
  riverBackward(s, p.river, inputs, v.notes + n.fixed, v.layers[0].input + firstEvent, v.river, g.river, g.inputs[0],
                g.inputs[0] + firstEvent, normed, stream);
  normedGradients(normed.data(), static_cast<int>(normed.size()), stream);
  embedGradient(s, p, inputs, v, g, stream);
}

}  // namespace prism::PRISM_RULE::training
