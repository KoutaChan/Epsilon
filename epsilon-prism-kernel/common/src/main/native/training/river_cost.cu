#include <stdexcept>
#include <string>

#include "training/held_tile.h"
#include "training/layer_tiles.h"
#include "training/gradient_tiles.h"
#include "training/river_board.h"

namespace prism::PRISM_RULE::training {
namespace {

// 候補の残差 x に、捨てる牌 τ の所の河の盤の値と、その相手の席の状態の積を足す段の順伝播と逆伝播。x・盤の値 v・状態 y・射影の出力は BF16、積の
// 累積とバイアスは FP32、⌊·⌉ は BF16 への 1 回の丸め。k は相手。捨てる牌が無ければ何も足さない。
//
//   a_k = ⌊v_kτ·Wvᵀ + bv⌉、c_k = ⌊y_k·Wyᵀ + by⌉、h = ⌊Σ_k silu(a_k) ⊙ c_k⌉、x ← ⌊x + ⌊h·Woᵀ⌉⌉
//
//   dh = dx·Wo（FP32 のまま）、da_k = ⌊dh ⊙ silu′(a_k) ⊙ c_k⌉、遷移ごとの dc_k = ⌊dh ⊙ silu(a_k)⌉、dv_k = ⌊da_k·Wv⌉
//   dc_k = ⌊Σ_行の遷移 dc_k⌉、dy_k = dc_k·Wy（FP32 のまま）
//
// 遷移のカーネルのワークグループは kFeedForwardRows 個の束を受け持つ。
constexpr int kWidth = kRiverWidth;  // 段の幅
constexpr int kWidthTiles = kWidth / kMatrixTile;
constexpr int kWidthOctets = kWidth / 8, kCellOctets = kRiverCell / 8;
constexpr int kColumns = kHidden / kMatrixTile / tile::kWaves;
constexpr int kRowTiles = kFeedForwardRowTiles;
constexpr int kTokenPasses = kFeedForwardRows / tile::kWaves;  // ウェーブが受け持つ、束の遷移の数
constexpr int kPlaces = kOpponents * kWidthOctets;  // 1 つの遷移の、相手ごとの幅 kWidth の行の 16 バイトの組の数
static_assert(kWidth == kRiverCellStride && kHidden / 8 == kWave && kPlaces <= kWave);

using RiverLines = uint16_t[kOpponents][kFeedForwardRows][kWidth + tile::kPad];

struct RiverCostArgs {
  TransitionShape shape;
  TransitionInputs inputs;
  const int32_t* groups;
  Span<const uint16_t> cells, residual, threats, boardWeight, outputWeight;
  Span<const float> boardBias;
  Span<uint16_t> gathered, raised, mixed, joined;
};

struct alignas(16) RiverCostShared {
  union {
    RiverLines cells;
    uint16_t stream[kFeedForwardRows][kHidden + tile::kPad];
  };
  RiverLines threats;
  uint16_t mixed[kFeedForwardRows][kWidth + tile::kPad];
};

// 束の遷移の、行と捨てる牌の番号（無ければ -1）。遷移 pass·kWaves + ウェーブ の値を、pass 番目の lane が求める。
struct HeldTiles {
  int row, tile;

  __device__ __forceinline__ HeldTiles(const TransitionShape& s, const TransitionInputs& inputs, const int32_t* groups,
                                       int token0, int rows, const TileThread& at)
      : row(0), tile(-1) {
    const int asked = token0 + min(at.lane * tile::kWaves + at.wave, rows - 1);
    row = groups[asked];
    const int position = heldPosition(s, inputs, asked);
    tile = position < 0 ? -1 : position - (s.fixed - s.tiles);
  }

  // pass 番目の遷移の値を、ウェーブで一様な値にして返す。
  __device__ __forceinline__ HeldTiles at(int pass) const {
    HeldTiles held = *this;
    held.row = static_cast<int>(readLane(static_cast<uint32_t>(row), pass));
    held.tile = static_cast<int>(readLane(static_cast<uint32_t>(tile), pass));
    return held;
  }
};

__global__ __launch_bounds__(tile::kThreads) void riverCostKernel(RiverCostArgs args) {
  __shared__ RiverCostShared shared;
  static_assert(sizeof(RiverCostShared) <= device::kStaticSharedBytes);
  const TransitionShape& s = args.shape;
  const TileThread at(threadIdx.x);
  const int block = blockIdx.x;
  const int token0 = block * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, s.transitions - token0);
  Bounds bounds;
  const u32x4 zero{0u, 0u, 0u, 0u};
  // ウェーブは 1 回に 1 つの遷移を受け持つ。捨てる牌の無い遷移は、始めの牌の値を読む。
  const HeldTiles own(s, args.inputs, args.groups, token0, rows, at);
  const int river = at.lane / kWidthOctets, column = at.lane % kWidthOctets * 8;
  const int cellRiver = at.lane / kCellOctets, cellColumn = at.lane % kCellOctets * 8;
  const bool holds = at.lane < kPlaces, cell = at.lane < kOpponents * kCellOctets;
  u32x4 residual[kTokenPasses], threats[kTokenPasses], cells[kTokenPasses];
#pragma unroll
  for (int pass = 0; pass < kTokenPasses; ++pass) {
    const HeldTiles held = own.at(pass);
    const uint32_t token = token0 + min(pass * tile::kWaves + at.wave, rows - 1);
    residual[pass] = loadResult(args.residual, token * kHidden + 8 * at.lane, bounds);
    threats[pass] = zero;
    cells[pass] = zero;
    if (holds && held.tile >= 0) {
      threats[pass] =
          loadResult(args.threats, static_cast<uint32_t>(held.row * kOpponents + river) * kWidth + column, bounds);
    }
    if (cell) {
      const uint32_t line = held.row * s.tiles + max(held.tile, 0);
      cells[pass] = loadResult(args.cells, line * kRiverRow + 8 * at.lane, bounds);
    }
  }
  if (holds) {
    const int target = cell ? cellRiver : at.lane - kOpponents * kCellOctets;
    const int start = cell ? cellColumn : kRiverCell;
#pragma unroll
    for (int pass = 0; pass < kTokenPasses; ++pass) {
      const int row = pass * tile::kWaves + at.wave;
      const bool inside = row < rows;
      *reinterpret_cast<u32x4*>(&shared.threats[river][row][column]) = inside ? threats[pass] : zero;
      *reinterpret_cast<u32x4*>(&shared.cells[target][row][start]) = inside ? cells[pass] : zero;
      if (inside) {
        storeResult(args.gathered, static_cast<uint32_t>((token0 + row) * kOpponents + target) * kWidth + start,
                    cells[pass], bounds);
      }
    }
  }
  tile::barrier();
  if (at.wave < kWidthTiles) {
    float total[kRowTiles][8] = {};
#pragma unroll
    for (int k = 0; k < kOpponents; ++k) {
      RoundedVector raised[kRowTiles][1];
      project<1, kWidth>(raised, shared.cells[k], args.boardWeight, args.boardBias, at.wave, at, bounds);
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        storeResult(args.raised, resultAt(block, kOpponents * kWidthTiles, k * kWidthTiles + at.wave, m, at.lane),
                    raised[m][0], bounds);
        float threat[8];
        loadElements(shared.threats[k], m, at.half, at.wave * kMatrixTile + at.column, threat);
#pragma unroll
        for (int v = 0; v < 8; ++v)
          total[m][v] = fusedMultiplyAdd(siluFast(raised[m][0].values[v]), threat[v], total[m][v]);
      }
    }
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      storeElements(shared.mixed, m, at.half, at.wave * kMatrixTile + at.column, RoundedVector(total[m]));
    }
  }
  tile::barrier();
  for (int v = at.tid; v < rows * kWidthOctets; v += tile::kThreads) {
    const int row = v / kWidthOctets, from = v % kWidthOctets * 8;
    storeResult(args.mixed, static_cast<uint32_t>(token0) * kWidth + 8 * v,
                *reinterpret_cast<const u32x4*>(&shared.mixed[row][from]), bounds);
  }
  RoundedVector added[kRowTiles][kColumns];
  project<kColumns, kWidth>(added, shared.mixed, args.outputWeight, {}, at.wave * kColumns, at, bounds);
  storeTiles(shared.stream, added, at.wave * kColumns, at);
  tile::barrier();
#pragma unroll
  for (int pass = 0; pass < kTokenPasses; ++pass) {
    const int row = pass * tile::kWaves + at.wave;
    if (row >= rows) break;
    storeResult(args.joined, static_cast<uint32_t>(token0 + row) * kHidden + 8 * at.lane,
                roundedSum(residual[pass], *reinterpret_cast<const u32x4*>(&shared.stream[row][8 * at.lane])), bounds);
  }
  bounds.trap();
}

struct RiverCostGradientArgs {
  TransitionShape shape;
  TransitionInputs inputs;
  const int32_t* groups;
  Span<const uint16_t> gradJoined, threats, raised, boardWeight, outputWeight;
  Span<uint16_t> gradRaised, gradCells, dangers;
};

struct alignas(16) RiverCostGradientShared {
  union {
    uint16_t stream[kFeedForwardRows][kHidden + tile::kPad];
    RiverLines parts;
  };
  RiverLines threats;
};

// 遷移ごとの、相手の行を [遷移, kOpponents, kWidth] に書く。
__device__ __forceinline__ void storeLines(const Span<uint16_t>& target, const RiverLines& lines, int token0, int rows,
                                           int tid, Bounds& bounds) {
  for (int v = tid; v < rows * kPlaces; v += tile::kThreads) {
    const int row = v / kPlaces, place = v - row * kPlaces;
    storeResult(target, static_cast<uint32_t>(token0) * kOpponents * kWidth + 8 * v,
                *reinterpret_cast<const u32x4*>(&lines[place / kWidthOctets][row][place % kWidthOctets * 8]), bounds);
  }
}

__global__ __launch_bounds__(tile::kThreads) void riverCostGradientKernel(RiverCostGradientArgs args) {
  __shared__ RiverCostGradientShared shared;
  static_assert(sizeof(RiverCostGradientShared) <= device::kStaticSharedBytes);
  const TransitionShape& s = args.shape;
  const TileThread at(threadIdx.x);
  const int block = blockIdx.x;
  const int token0 = block * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, s.transitions - token0);
  const int chunk = at.wave * kMatrixTile + at.column;
  const bool multiplies = at.wave < kWidthTiles;
  Bounds bounds;
  const u32x4 zero{0u, 0u, 0u, 0u};
  const HeldTiles own(s, args.inputs, args.groups, token0, rows, at);
  const int river = at.lane / kWidthOctets, column = at.lane % kWidthOctets * 8;
  u32x4 gradient[kTokenPasses], threats[kTokenPasses];
#pragma unroll
  for (int pass = 0; pass < kTokenPasses; ++pass) {
    const HeldTiles held = own.at(pass);
    const uint32_t token = token0 + min(pass * tile::kWaves + at.wave, rows - 1);
    // 捨てる牌の無い遷移には、勾配を流さない。
    gradient[pass] = zero;
    threats[pass] = zero;
    if (held.tile >= 0) {
      gradient[pass] = loadResult(args.gradJoined, token * kHidden + 8 * at.lane, bounds);
      if (at.lane < kPlaces) {
        threats[pass] =
            loadResult(args.threats, static_cast<uint32_t>(held.row * kOpponents + river) * kWidth + column, bounds);
      }
    }
  }
#pragma unroll
  for (int pass = 0; pass < kTokenPasses; ++pass) {
    const int row = pass * tile::kWaves + at.wave;
    *reinterpret_cast<u32x4*>(&shared.stream[row][8 * at.lane]) = row < rows ? gradient[pass] : zero;
    if (at.lane < kPlaces) *reinterpret_cast<u32x4*>(&shared.threats[river][row][column]) = threats[pass];
  }
  tile::barrier();
  u32x4 raised[kOpponents][kRowTiles], danger[kOpponents][kRowTiles];
  if (multiplies) {
    SumFragment mixed[kRowTiles][1] = {};
    multiply<1, kHidden>(mixed, shared.stream, args.outputWeight, at.wave, at, bounds);
    f32x8 gradients[kRowTiles];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      gradients[m] = f32x8(mixed[m][0]);
      opaque(gradients[m]);
    }
#pragma unroll
    for (int k = 0; k < kOpponents; ++k) {
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        float values[8], threat[8], active[8];
        const uint32_t from = resultAt(block, kOpponents * kWidthTiles, k * kWidthTiles + at.wave, m, at.lane);
        unpack8(loadResult(args.raised, from, bounds), values);
        loadElements(shared.threats[k], m, at.half, chunk, threat);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          active[v] = gradients[m][v] * siluFast(values[v]);
          values[v] = gradients[m][v] * siluSlope(values[v]) * threat[v];
        }
        raised[k][m] = RoundedVector(values);
        danger[k][m] = RoundedVector(active);
      }
    }
  }
  tile::barrier();
  if (multiplies) {
#pragma unroll
    for (int k = 0; k < kOpponents; ++k) {
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        storeElements(shared.threats[k], m, at.half, chunk, raised[k][m]);
        storeElements(shared.parts[k], m, at.half, chunk, danger[k][m]);
      }
    }
  }
  tile::barrier();
  storeLines(args.gradRaised, shared.threats, token0, rows, at.tid, bounds);
  storeLines(args.dangers, shared.parts, token0, rows, at.tid, bounds);
  if (multiplies) {
#pragma unroll
    for (int k = 0; k < kOpponents; ++k) {
      u32x4 lowered[kRowTiles][1];
      project<1, kWidth>(lowered, shared.threats[k], args.boardWeight, {}, at.wave, at, bounds);
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) raised[k][m] = lowered[m][0];
    }
  }
  tile::barrier();
  if (multiplies) {
#pragma unroll
    for (int k = 0; k < kOpponents; ++k) {
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) storeElements(shared.parts[k], m, at.half, chunk, raised[k][m]);
    }
  }
  tile::barrier();
  storeLines(args.gradCells, shared.parts, token0, rows, at.tid, bounds);
  bounds.trap();
}

struct RiverSpreadArgs {
  TransitionShape shape;
  TransitionInputs inputs;
  Span<const uint16_t> gradCells, dangers;
  Span<uint16_t> river, threats;
};

// 行の遷移の勾配を、盤の値の並び [行, 牌, kRiverRow] と、席の射影の並び [行·kOpponents, kWidth] に足す。ワークグループは 1 つの行を受け持つ。始めの
// kRiverRow 個のスレッドは盤の値の列を、続くスレッドは席の射影の列を 1 つずつ受け持つ。
constexpr int kSpreadThreads = kRiverRow + 5 * kWave;
constexpr int kThreatColumns = kOpponents * kWidth;
static_assert(kSpreadThreads >= kRiverRow + kThreatColumns);

struct alignas(16) RiverSpreadShared {
  float sums[kTiles][kRiverRow + tile::kPad];
};

__global__ __launch_bounds__(kSpreadThreads) void riverSpreadKernel(RiverSpreadArgs args) {
  constexpr int kAhead = 4;  // まとめて読む遷移の数
  __shared__ RiverSpreadShared shared;
  const TransitionShape& s = args.shape;
  const int row = blockIdx.x, tid = threadIdx.x;
  Bounds bounds;
  const int32_t* range = args.inputs.ranges + static_cast<size_t>(row) * s.rowWidth;
  const int first = uniform(range[s.firstTransition]), count = uniform(range[s.count]);
  constexpr int kZeros = sizeof(shared.sums) / sizeof(f32x4);
  for (int v = tid; v < kZeros; v += kSpreadThreads) {
    reinterpret_cast<f32x4*>(shared.sums)[v] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
  }
  tile::barrier();
  const bool board = tid < kRiverRow;
  const int river = board ? min(tid / kRiverCell, kOpponents - 1) : min((tid - kRiverRow) / kWidth, kOpponents - 1);
  // 三麻の行末の余白は 16 列。使わないスレッドも読み先を 48 列に収める。
  const int cellColumn = tid - river * kRiverCell;
  const int column = board ? (kFullSuits ? cellColumn : min(cellColumn, kWidth - 1))
                           : min(tid - kRiverRow - river * kWidth, kWidth - 1);
  const bool used = board ? tid < kOpponents * kRiverCell : tid < kRiverRow + kThreatColumns;
  float total = 0.0f;
  for (int from = 0; from < count; from += kAhead) {
    int tile[kAhead];
    uint16_t value[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const int transition = first + min(from + i, count - 1);
      tile[i] = heldPosition(s, args.inputs, transition) - (s.fixed - s.tiles);
      const Span<const uint16_t>& source = board ? args.gradCells : args.dangers;
      const size_t at = (static_cast<size_t>(transition) * kOpponents + river) * kWidth + column;
      value[i] = source.data[bounds.index(at, 1, source.limit)];
    }
    scheduleBoundary();
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      if (!used || from + i >= count || tile[i] < 0) continue;
      if (board) {
        shared.sums[tile[i]][tid] += bf16Float(value[i]);
      } else {
        total += bf16Float(value[i]);
      }
    }
  }
  if (!board && used) {
    const size_t at = (static_cast<size_t>(row) * kOpponents + river) * kWidth + column;
    args.threats.data[bounds.index(at, 1, args.threats.limit)] = roundedBf16(total);
  }
  tile::barrier();
  constexpr int kVectors = kRiverRow / 8;
  for (int v = tid; v < kTiles * kVectors; v += kSpreadThreads) {
    float values[8];
    loadRows(&shared.sums[v / kVectors][v % kVectors * 8], values);
    storeResult(args.river, static_cast<uint32_t>(row) * kTiles * kRiverRow + 8 * v, RoundedVector(values), bounds);
  }
  bounds.trap();
}

struct RiverLeadingArgs {
  int rows;
  Span<const uint16_t> threats, weight;
  const float* gradLeading;
  Span<float> leading;
};

struct alignas(16) RiverLeadingShared {
  uint16_t lines[kFeedForwardRows][kWidth + tile::kPad];
};

// 先頭のトークンの状態の勾配。ワークグループは、続きの kFeedForwardRows 個のトークンを受け持つ。相手の席でないトークンの分は 0。
__global__ __launch_bounds__(tile::kThreads) void riverLeadingKernel(RiverLeadingArgs args) {
  __shared__ RiverLeadingShared shared;
  const TileThread at(threadIdx.x);
  const int token0 = blockIdx.x * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.rows * kLeadingTokens - token0);
  Bounds bounds;
  for (int v = at.tid; v < kFeedForwardRows * kWidthOctets; v += tile::kThreads) {
    const int line = v / kWidthOctets, column = v % kWidthOctets * 8;
    const int token = token0 + min(line, rows - 1), river = token % kLeadingTokens - kFirstRiver;
    u32x4 values{0u, 0u, 0u, 0u};
    if (line < rows && river >= 0) {
      const uint32_t from = static_cast<uint32_t>(token / kLeadingTokens * kOpponents + river) * kWidth + column;
      values = loadResult(args.threats, from, bounds);
    }
    *reinterpret_cast<u32x4*>(&shared.lines[line][column]) = values;
  }
  tile::barrier();
  SumFragment sum[kRowTiles][kColumns] = {};
  multiply<kColumns, kWidth>(sum, shared.lines, args.weight, at.wave * kColumns, at, bounds);
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    f32x8 own[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      own[j] = f32x8(sum[m][j]);
      opaque(own[j]);
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int line = m * kMatrixTile + accumulatorRow(v, at.half);
      if (line >= rows) continue;
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        const auto to = static_cast<uint32_t>(bounds.index(
            static_cast<uint32_t>(token0 + line) * kHidden + (at.wave * kColumns + j) * kMatrixTile + at.column, 1,
            args.leading.limit));
        const float later = args.gradLeading == nullptr ? 0.0f : *placeOf<float>(args.gradLeading, to);
        *placeOf<float>(args.leading.data, to) = own[j][v] + later;
      }
    }
  }
  bounds.trap();
}

void check(const TransitionShape& s) {
  if (s.river != kWidth || s.tiles != kTiles || s.fixed != kLeadingTokens + kTiles) {
    throw std::invalid_argument("unsupported river cost of width " + std::to_string(s.river) + " for " +
                                std::to_string(s.fixed) + " tokens");
  }
}

}  // namespace

void riverCostForward(const TransitionShape& s, const RiverCostParameters& p, const TransitionInputs& inputs,
                      const int32_t* groups, const uint16_t* residual, const RiverCostValues& v, gpu::Stream stream) {
  check(s);
  const size_t transitions = s.transitions, seats = static_cast<size_t>(s.rows) * kOpponents;
  const size_t whole = static_cast<size_t>(blocks(s.transitions, kFeedForwardRows)) * kFeedForwardRows;
  TokenProjection threats{};
  threats.places = {kOpponents, kFirstRiver, s.fixed};
  threats.tokens = static_cast<int>(seats);
  threats.columns = kWidth;
  threats.source = {inputs.states, static_cast<size_t>(s.rows) * s.fixed * kHidden};
  threats.weight = {p.seat.weight, static_cast<size_t>(kWidth) * kHidden};
  threats.bias = {p.seat.bias, kWidth};
  threats.output = {v.threats, seats * kWidth};
  projectTokens(&threats, 1, stream);

  RiverCostArgs args{};
  args.shape = s;
  args.inputs = inputs;
  args.groups = groups;
  args.cells = {inputs.river.values, static_cast<size_t>(s.rows) * s.tiles * kRiverRow};
  args.residual = {residual, transitions * kHidden};
  args.threats = {v.threats, seats * kWidth};
  args.boardWeight = {p.board.weight, static_cast<size_t>(kWidth) * kWidth};
  args.outputWeight = {p.output.weight, static_cast<size_t>(kHidden) * kWidth};
  args.boardBias = {p.board.bias, kWidth};
  args.gathered = {v.gathered, transitions * kOpponents * kWidth};
  args.raised = {v.raised, whole * kOpponents * kWidth};
  args.mixed = {v.mixed, transitions * kWidth};
  args.joined = {v.joined, transitions * kHidden};
  riverCostKernel<<<dim3(blocks(s.transitions, kFeedForwardRows)), dim3(tile::kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void riverCostBackward(const TransitionShape& s, const RiverCostParameters& p, const TransitionInputs& inputs,
                       const int32_t* groups, const uint16_t* gradJoined, const float* gradLeading,
                       const RiverCostValues& v, const RiverCostGradients& g, gpu::Stream stream) {
  check(s);
  const size_t transitions = s.transitions, seats = static_cast<size_t>(s.rows) * kOpponents;
  const size_t whole = static_cast<size_t>(blocks(s.transitions, kFeedForwardRows)) * kFeedForwardRows;
  const size_t lines = transitions * kOpponents * kWidth;
  RiverCostGradientArgs args{};
  args.shape = s;
  args.inputs = inputs;
  args.groups = groups;
  args.gradJoined = {gradJoined, transitions * kHidden};
  args.threats = {v.threats, seats * kWidth};
  args.raised = {v.raised, whole * kOpponents * kWidth};
  args.boardWeight = {p.board.turned, static_cast<size_t>(kWidth) * kWidth};
  args.outputWeight = {p.output.turned, static_cast<size_t>(kWidth) * kHidden};
  args.gradRaised = {g.raised, lines};
  args.gradCells = {g.cells, lines};
  args.dangers = {g.dangers, lines};
  riverCostGradientKernel<<<dim3(blocks(s.transitions, kFeedForwardRows)), dim3(tile::kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
  riverSpreadKernel<<<dim3(s.rows), dim3(kSpreadThreads), 0, stream>>>(
      {s,
       inputs,
       {g.cells, lines},
       {g.dangers, lines},
       {inputs.river.gradient, static_cast<size_t>(s.rows) * s.tiles * kRiverRow},
       {g.threats, seats * kWidth}});
  PRISM_GPU(gpu::lastError());
  const int leading = s.rows * kLeadingTokens;
  riverLeadingKernel<<<dim3(blocks(leading, kFeedForwardRows)), dim3(tile::kThreads), 0, stream>>>(
      {s.rows,
       {g.threats, seats * kWidth},
       {p.seat.turned, static_cast<size_t>(kHidden) * kWidth},
       gradLeading,
       {g.leading, static_cast<size_t>(leading) * kHidden}});
  PRISM_GPU(gpu::lastError());

  linearGradient(s.transitions, kHidden, kWidth,
                 {gradJoined, v.mixed, p.output.gradWeight, nullptr, p.output.center, kWidth}, stream);
  linearGradient(s.transitions * kOpponents, kWidth, kRiverCell,
                 {g.raised, v.gathered, p.board.gradWeight, p.board.gradBias, p.board.center, kWidth, kWidth}, stream);
  LinearGradientArgs<MarginRows, FixedRows> seat{};
  seat.shape = {static_cast<int>(seats), kWidth, kHidden, 0};
  seat.gradient = {{g.threats, seats * kWidth + kRiverMargin}, kWidth};
  seat.input = {
      {inputs.states, static_cast<size_t>(s.rows) * s.fixed * kHidden}, s.fixed, kFirstRiver, kOpponents, kHidden};
  seat.weight = {p.seat.gradWeight, static_cast<size_t>(kWidth) * kHidden};
  seat.bias = {p.seat.gradBias, kWidth};
  seat.center = {p.seat.center, kHidden};
  if (p.seat.center == nullptr) {
    launchLinearGradient<64, 256, true, false>(seat, stream);
  } else {
    launchLinearGradient<64, 256, true, true>(seat, stream);
  }
}

}  // namespace prism::PRISM_RULE::training
