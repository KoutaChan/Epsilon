// 起動は、盤の段の前に、イベントの値の表の足りない行（eventKernel）、牌・相手の席・局の射影（stateKernel）、行ごとのマスの値 v（cellKernel）、残差への
// 足し算（outputKernel）の 4 つ、候補の層の前に、相手の席の状態の射影（threatKernel）と、遷移ごとの h（costKernel）の 2 つ。
//
// 値と重みの写しは FP16。行列積は、重みを A、トークンを B に置く。lane は、トークン lane & 15 の成分を 8 つずつ読み、相方と合わせて B を作る。重みの
// 写しの行の順は、積の結果の lane が、出力のタイルの続きの 8 つを持つように決めてある。
//
// 行列積の命令は、実行マスクを見ずに全ての lane の結果のレジスターを書く。結果を lane ごとの分岐の中だけで使うと、コンパイラーは積をその中へ
// 移し、分岐に入らない lane の値を壊すことがある。そこで、数を超えた lane も、最後の 1 つを重ねて読み、積まで同じに計算する。書くのは、数の中の
// lane だけである。
#include "inference/transition/river_board.h"

#include <cstddef>

#include "inference/half_precision.h"

namespace prism::PRISM_RULE::transition {

namespace {

constexpr int kOctet = kMatrixTile / 2;  // lane が続けて持つ成分の数

constexpr int tilesOf(int columns) { return (columns + kMatrixTile - 1) / kMatrixTile; }

constexpr int kStateSteps = tilesOf(kHidden);
constexpr int kEntryTiles = tilesOf(kRiverEvent);
constexpr int kCellTiles = tilesOf(kRiverCell);
constexpr int kWidthTiles = tilesOf(kRiverWidth);
constexpr int kRowSteps = tilesOf(kRiverRow);
constexpr int kTileStride = tilesOf(kRiverTile) * kMatrixTile;  // s の行の幅
constexpr int kCellStride = kCellTiles * kMatrixTile;           // 席と局の射影の行の幅
static_assert(kTileStride == kMatrixTile && kRiverCell % kOctet == 0, "a lane holds whole octets of the values");
static_assert(kOpponents * kRiverCell + kOctet <= kRiverRow, "the last tile of a river reads zeros after the values");

// イベントの値の表の行。マスの値の続きの kQuad 個ごとに、組の順に kQuad 個ずつ並べる。最後の組の後は空き。
constexpr int kQuad = 4;
constexpr int kQuads = kRiverCell / kQuad;
constexpr int kQuadRow = (kTileGroups + 1) * kQuad;
constexpr int kPartRow = kQuads * kQuadRow;
constexpr int kPartTiles = kPartRow / kMatrixTile;
static_assert(kQuadRow % kOctet == 0 && kPartRow % kMatrixTile == 0);

// 行列積の重み 1 つ [K の前半・後半, 行, K]（FP16）。
using Operand = uint16_t[2][kMatrixTile][kOctet];

}  // namespace

struct alignas(16) RiverTables {
  // 残差を読む行列には、正規化のゲインを掛けてある。
  Operand entry[kEntryTiles][kStateSteps];
  Operand shared[1][kStateSteps];
  Operand seat[kCellTiles][kStateSteps];
  Operand round[kCellTiles][kStateSteps];
  Operand threat[kWidthTiles][kStateSteps];
  // W_g を、イベントの分と牌の分に分けた物。牌の数で決まる 1/√|g| を掛けてある。
  Operand parts[kPartTiles][kEntryTiles];
  Operand near[kCellTiles][kTileGroups];
  Operand tileOutput[kStateSteps][kRowSteps];
  Operand seatOutput[kStateSteps][kCellTiles];
  Operand board[kWidthTiles][kCellTiles];
  Operand output[kStateSteps][kWidthTiles];  // feed_forward_tiles.h の FragmentWeights の並び
  float entryBias[kEntryTiles * kMatrixTile];
  float nearBias[kCellTiles * kMatrixTile];
  float boardBias[kWidthTiles * kMatrixTile];
  float threatBias[kWidthTiles * kMatrixTile];
};

namespace {

constexpr int kThreads = 128;
constexpr int kWaves = kThreads / kWave;

__device__ __forceinline__ u32x4 packOctet(const f32x8& values) {
  u32x4 packed;
#pragma unroll
  for (int w = 0; w < 4; ++w) packed[w] = half::pack(values[2 * w], values[2 * w + 1]);
  return packed;
}

__device__ __forceinline__ u32x4 loadOctet(const uint16_t* from) { return *reinterpret_cast<const u32x4*>(from); }
__device__ __forceinline__ void storeOctet(uint16_t* to, const u32x4& words) { *reinterpret_cast<u32x4*>(to) = words; }

// スレッドの位置。unit は、起動の中のウェーブの番号。
struct Position {
  int lane, wave, unit, column, octet;

  __device__ __forceinline__ Position()
      : lane(threadIdx.x % kWave),
        wave(device::firstLane(threadIdx.x / kWave)),
        unit(device::firstLane(blockIdx.x) * kWaves + wave),
        column(fragmentColumnOfLane(lane)),
        octet(fragmentParityOfLane(lane) * kOctet) {}
};

// 写しの読み込み。番地を、ウェーブで一様な部分の位置と、lane ごとの行の位置に分ける。
class Reader {
 public:
  __device__ __forceinline__ Reader(const RiverTables* tables, const Position& at)
      : base_(reinterpret_cast<const char*>(tables)),
        resource_(device::boundedBuffer(tables, 1)),
        line_(fragmentPlace(at.column * kOctet * sizeof(uint16_t))),
        octet_(at.octet * sizeof(float)) {}

  __device__ __forceinline__ Fp16Fragment weights(const Operand& operand) const {
    return loadFragment<Fp16Fragment>(resource_, line_, at(operand[0]), line_, at(operand[1]));
  }
  // 出力のタイル tile の値のうち、lane が持つ 8 つ。
  template <int Columns>
  __device__ __forceinline__ f32x8 octet(const float (&values)[Columns], int tile) const {
    const int first = at(values) + tile * kMatrixTile * static_cast<int>(sizeof(float));
    return device::bits<f32x8>(device::joinWords(device::loadWords(resource_, octet_, first),
                                                 device::loadWords(resource_, octet_, first + 16)));
  }

 private:
  template <class T>
  __device__ __forceinline__ int at(const T& part) const {
    return static_cast<int>(reinterpret_cast<const char*>(&part) - base_);
  }

  const char* base_;
  device::Buffer resource_;
  FragmentPlace line_;
  uint32_t octet_;
};

constexpr int kTableThreads = 256;

// 行列を写しに並べ直す。Turned なら、行 r は、出力のタイルの (r >> 1) + 8·(r & 1) 番目。value(出力, 入力) は写しの 16 bit。
template <bool Turned, int Tiles, int Steps, class Value>
__device__ __forceinline__ void pack(Operand (&copy)[Tiles][Steps], const Value& value) {
  constexpr int kElements = 2 * kMatrixTile * kOctet;
  for (int i = threadIdx.x; i < Tiles * Steps * kElements; i += kTableThreads) {
    const int operand = i / kElements, tile = operand / Steps, step = operand % Steps;
    const int half = i / (kMatrixTile * kOctet) % 2, line = i / kOctet % kMatrixTile, element = i % kOctet;
    const int output = Turned ? (line >> 1) + kOctet * (line & 1) : line;
    copy[tile][step][half][line][element] =
        value(tile * kMatrixTile + output, step * kMatrixTile + half * kOctet + element);
  }
}

__global__ PRISM_BLOCK_BOUNDS(kTableThreads, 1) void tableKernel(RiverWeights w, RiverTables* tables) {
  constexpr int kColumns = kRiverEvent + kRiverTile;
  // 行列 [outputs, inputs] の要素。外は 0。
  const auto element = [](const Span<const uint16_t>& weights, int outputs, int inputs, int output, int input) {
    return output < outputs && input < inputs ? bf16Float(weights.data[output * inputs + input]) : 0.0f;
  };
  const auto states = [&](const Span<const uint16_t>& weights, int outputs, const Span<const float>& gain) {
    return [=](int output, int input) {
      return half::bits(element(weights, outputs, kHidden, output, input) * gain.data[input]);
    };
  };
  const auto plain = [&](const Span<const uint16_t>& weights, int outputs, int inputs) {
    return [=](int output, int input) { return half::bits(element(weights, outputs, inputs, output, input)); };
  };
  pack<true>(tables->entry, states(w.entry, kRiverEvent, w.eventNorm));
  pack<true>(tables->shared, states(w.shared, kRiverTile, w.tileNorm));
  pack<true>(tables->seat, states(w.seat, kRiverCell, w.seatNorm));
  pack<true>(tables->round, states(w.round, kRiverCell, w.roundNorm));
  pack<true>(tables->threat, plain(w.threat, kRiverWidth, kHidden));
  pack<true>(tables->parts, [&](int output, int input) {
    const int quad = output / kQuadRow, group = output % kQuadRow / kQuad, cell = quad * kQuad + output % kQuad;
    const bool used = group < kTileGroups && input < kRiverEvent;
    const float value = used ? bf16Float(w.near.data[(cell * kTileGroups + group) * kColumns + input]) : 0.0f;
    return half::bits(value * groupScale(group));
  });
  pack<true>(tables->near, [&](int output, int input) {
    const int group = input / kMatrixTile, column = input % kMatrixTile;
    const bool used = output < kRiverCell && column < kRiverTile;
    const float value =
        used ? bf16Float(w.near.data[(output * kTileGroups + group) * kColumns + kRiverEvent + column]) : 0.0f;
    return half::bits(value * groupScale(group));
  });
  pack<true>(tables->tileOutput, plain(w.tileOutput, kHidden, kOpponents * kRiverCell));
  pack<true>(tables->seatOutput, plain(w.seatOutput, kHidden, kRiverCell));
  pack<true>(tables->board, plain(w.board, kRiverWidth, kRiverCell));
  pack<true>(tables->output, plain(w.output, kHidden, kRiverWidth));
  const auto bias = [](auto& to, const Span<const float>& from) {
    for (int i = threadIdx.x; i < static_cast<int>(sizeof(to) / sizeof(float)); i += kTableThreads) {
      to[i] = i < static_cast<int>(from.limit) ? from.data[i] : 0.0f;
    }
  };
  bias(tables->entryBias, w.entryBias);
  bias(tables->nearBias, w.nearBias);
  bias(tables->boardBias, w.boardBias);
  bias(tables->threatBias, w.threatBias);
}

// ウェーブが、トークン 16 個の状態と重みの積を足す。state は lane のトークンの、lane の 8 成分。返すのは、トークンの成分の二乗の和。
template <int Tiles>
__device__ __forceinline__ float multiplyState(const uint16_t* state, const Operand (&weights)[Tiles][kStateSteps],
                                               const Reader& reader, SumFragment (&sum)[Tiles]) {
  constexpr int kAhead = 4;  // 続けて読んでおく段の数
  float square = 0.0f;
#pragma unroll 1
  for (int first = 0; first < kStateSteps; first += kAhead) {
    u32x4 own[kAhead];
    Fp16Fragment parts[kAhead][Tiles];
#pragma unroll
    for (int s = 0; s < kAhead; ++s) {
      own[s] = loadOctet(state + (first + s) * kMatrixTile);
#pragma unroll
      for (int j = 0; j < Tiles; ++j) parts[s][j] = reader.weights(weights[j][first + s]);
    }
    scheduleBoundary();
#pragma unroll
    for (int s = 0; s < kAhead; ++s) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t pair = own[s][w];
        square = half::dot(pair, pair, square);
      }
      const Fp16Fragment values = half::joinHalves(own[s]);
#pragma unroll
      for (int j = 0; j < Tiles; ++j) sum[j] = mma(parts[s][j], values, sum[j]);
    }
    scheduleBoundary();
  }
  return square + swapHalves(square);
}

__device__ __forceinline__ float inverseRms(float square, float epsilon) {
  return inverseSqrt(fusedMultiplyAdd(square, 1.0f / kHidden, epsilon));
}

struct EventArgs {
  Span<const uint16_t> states;  // 表に無かったイベントの残差 [イベント, H]
  MissingEvents missing;
  const RiverTables* tables;
  Span<uint16_t> parts;  // [表の行, kPartRow]
  float epsilon;
};

// ウェーブが、表に無かったイベント 16 個の、組ごとの W_g·u_e/√|g| を表の行へ書く。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void eventKernel(EventArgs args) {
  const Position at;
  const int count = *args.missing.count;
  const int first = at.unit * kMatrixTile;
  if (first >= count) return;
  const RiverTables& tables = *args.tables;
  const Reader reader(args.tables, at);
  Bounds bounds;
  const int event = min(first + at.column, count - 1);
  const size_t from = bounds.index(static_cast<size_t>(event) * kHidden, kHidden, args.states.limit);
  SumFragment sum[kEntryTiles] = {};
  const float square = multiplyState(args.states.data + from + at.octet, tables.entry, reader, sum);
  const float inverse = inverseRms(square, args.epsilon);
  Fp16Fragment units[kEntryTiles];
#pragma unroll
  for (int j = 0; j < kEntryTiles; ++j) {
    const f32x8 products(sum[j]), bias = reader.octet(tables.entryBias, j);
    float values[kOctet];
#pragma unroll
    for (int v = 0; v < kOctet; ++v) {
      const float product = products[v], offset = bias[v];
      values[v] = siluFast(fusedMultiplyAdd(product, inverse, offset));
    }
    units[j] = half::joinHalves(half::pack8(values));
  }

  const int row = args.missing.events.data[bounds.index(event, 1, args.missing.events.limit)].row;
  uint16_t* parts =
      args.parts.data + bounds.index(static_cast<size_t>(row) * kPartRow, kPartRow, args.parts.limit) + at.octet;
  constexpr int kAhead = 5;
  static_assert(kPartTiles % kAhead == 0);
#pragma unroll 1
  for (int tile = 0; tile < kPartTiles; tile += kAhead) {
    Fp16Fragment weights[kAhead][kEntryTiles];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
#pragma unroll
      for (int s = 0; s < kEntryTiles; ++s) weights[i][s] = reader.weights(tables.parts[tile + i][s]);
    }
    scheduleBoundary();
    SumFragment sums[kAhead] = {};
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
#pragma unroll
      for (int s = 0; s < kEntryTiles; ++s) sums[i] = mma(weights[i][s], units[s], sums[i]);
    }
    u32x4 packed[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) packed[i] = packOctet(f32x8(sums[i]));
    if (first + at.column < count) {
#pragma unroll
      for (int i = 0; i < kAhead; ++i) storeOctet(parts + (tile + i) * kMatrixTile, packed[i]);
    }
    scheduleBoundary();
  }
  bounds.trap();
}

// ウェーブが、count 個のトークンの first 番目から 16 個を射影し、output [トークン, 16·Tiles] に FP16 で書く。tokenOf(i) は、i 番目のトークンの、
// 状態の中の番号。Normalized なら、トークンを正規化してから掛ける。
template <bool Normalized, int Tiles, class Token>
__device__ __forceinline__ void project(const Span<const uint16_t>& states, int first, int count, const Token& tokenOf,
                                        const Operand (&weights)[Tiles][kStateSteps], const f32x8 (&bias)[Tiles],
                                        float epsilon, const Span<uint16_t>& output, const Reader& reader,
                                        const Position& at, Bounds& bounds) {
  const int item = min(first + at.column, count - 1);
  const size_t from = bounds.index(static_cast<size_t>(tokenOf(item)) * kHidden, kHidden, states.limit);
  SumFragment sum[Tiles] = {};
  const float square = multiplyState(states.data + from + at.octet, weights, reader, sum);
  const float inverse = Normalized ? inverseRms(square, epsilon) : 1.0f;
  f32x8 products[Tiles];
#pragma unroll
  for (int j = 0; j < Tiles; ++j) products[j] = f32x8(sum[j]);
  constexpr int kStride = Tiles * kMatrixTile;
  uint16_t* to = output.data + bounds.index(static_cast<size_t>(item) * kStride, kStride, output.limit) + at.octet;
  if (first + at.column >= count) return;
#pragma unroll
  for (int j = 0; j < Tiles; ++j) {
    float values[kOctet];
#pragma unroll
    for (int v = 0; v < kOctet; ++v) {
      const float product = products[j][v], offset = bias[j][v];
      values[v] = fusedMultiplyAdd(product, inverse, offset);
    }
    storeOctet(to + j * kMatrixTile, half::pack8(values));
  }
}

int groups(int count, int size) { return (count + size - 1) / size; }

// 射影の区画が使うウェーブの数。
__host__ __device__ constexpr int wavesOf(int tokens) { return (tokens + kMatrixTile - 1) / kMatrixTile; }

struct StateArgs {
  Span<const uint16_t> states;  // 残差 [トークン, H]
  const RiverTables* tables;
  Span<uint16_t> tiles;   // s [行, 牌, kTileStride]
  Span<uint16_t> seats;   // [行, 相手, kCellStride]
  Span<uint16_t> rounds;  // [行, kCellStride]
  TokenLayout layout;
  float epsilon;
};

// ウェーブが 16 トークンを受け持つ。牌、相手の席、局の順に区画を並べる。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void stateKernel(StateArgs args) {
  const Position at;
  const RiverTables& tables = *args.tables;
  const Reader reader(args.tables, at);
  const TokenLayout& layout = args.layout;
  const int rows = layout.rows, tiles = rows * kTiles, seats = rows * kOpponents;
  Bounds bounds;
  int unit = at.unit;
  if (unit < wavesOf(tiles)) {
    const f32x8 zero[1] = {};
    const auto token = [&](int i) { return (1 + layout.seats) * rows + i; };
    project<true>(args.states, unit * kMatrixTile, tiles, token, tables.shared, zero, args.epsilon, args.tiles, reader,
                  at, bounds);
    bounds.trap();
    return;
  }
  unit -= wavesOf(tiles);
  if (unit < wavesOf(seats)) {
    const f32x8 zero[kCellTiles] = {};
    const auto token = [&](int i) { return layout.index(i / kOpponents, 0, kFirstRiver + i % kOpponents); };
    project<true>(args.states, unit * kMatrixTile, seats, token, tables.seat, zero, args.epsilon, args.seats, reader,
                  at, bounds);
    bounds.trap();
    return;
  }
  unit -= wavesOf(seats);
  if (unit < wavesOf(rows)) {
    f32x8 bias[kCellTiles];
#pragma unroll
    for (int j = 0; j < kCellTiles; ++j) bias[j] = reader.octet(tables.nearBias, j);
    const auto token = [&](int i) { return i; };
    project<true>(args.states, unit * kMatrixTile, rows, token, tables.round, bias, args.epsilon, args.rounds, reader,
                  at, bounds);
  }
  bounds.trap();
}

// 牌の行の置き場。色の前と間に空きの行を置き、±kReach の牌を、色の端でも分岐せずに読み書きする。ルールに無い数牌の行も、空きのまま置く。字牌は近くの
// 牌を持たない。
constexpr int kReach = 3;
constexpr int kSuitPlaces = kRanks + kReach;
constexpr int kHonorPlace = kSuits * kSuitPlaces + kReach;
constexpr int kPlaces = kHonorPlace + kHonors;
__host__ __device__ constexpr int suitedPlace(int suit, int rank) { return suit * kSuitPlaces + kReach + rank; }
__host__ __device__ constexpr int placeOf(int tile) {
  return tile < kSuited ? suitedPlace(faceOf(tile).family, faceOf(tile).rank) : tile - kSuited + kHonorPlace;
}

constexpr int kMaxEvents = kMaxRowTokens - kFixed;
constexpr int kRowBits = 20;  // 並べたイベントの、表の行の番号の幅。上に牌を置く

struct alignas(16) CellShared {
  float near[kOpponents][kPlaces][kRiverCell];      // 近くの牌のイベントの値の和
  float family[kOpponents][kFamilies][kRiverCell];  // 同じ色か字牌の組の和。最後に、全ての牌の和と、席と局の分を足す
  uint16_t tiles[kPlaces + kFamilies + 1][kTileStride];  // s、同じ色か字牌の組の和、全ての牌の和
  uint16_t products[kTiles][kCellStride];                // 牌の分の積の和
  uint32_t events[kOpponents][kMaxEvents];
};
static_assert(sizeof(CellShared) <= 32768 && sizeof(CellShared) <= device::kStaticSharedBytes,
              "four work groups share the local memory of the compute units");

struct CellArgs {
  Span<const RowNotes> notes;   // [行]
  Span<const uint16_t> parts;   // [表の行, kPartRow]
  Span<const uint16_t> tiles;   // [行, 牌, kTileStride]
  Span<const uint16_t> seats;   // [行, 相手, kCellStride]
  Span<const uint16_t> rounds;  // [行, kCellStride]
  const RiverTables* tables;
  Span<uint16_t> values;  // v [行, 牌, kRiverRow]
};

// 1 つのウェーブが、行のイベントを、相手ごとに入力の順で並べる。
__device__ __forceinline__ void listEvents(const RowNotes& notes, uint32_t (&events)[kOpponents][kMaxEvents],
                                           int (&counts)[kOpponents], const Position& at, Bounds& bounds) {
  constexpr int kFirst = kFixed / kWave * kWave;
  const int keys = notes.tiles * kKeyTile;
#pragma unroll 1
  for (int first = kFirst; first < keys; first += kWave) {
    const int key = first + at.lane;
    const bool inside = key < keys;
    const KeyTileNotes& tile = notes.keys[inside ? key / kKeyTile : 0];
    const int slot = key % kKeyTile, place = (slot >> 1) + kKeyTile / 2 * (slot & 1);
    const int factor = tile.factor[place];
    const int position = tile.row[kKinds - 1][place] / static_cast<int>(sizeof(float[kBiasColumns]));
    const uint32_t row = tile.source[slot];
    const bool held = inside && factor < kUnitFactor && position < kFixed;
    const int river = held ? factor % kOwners - kFirstRiver : -1;
#pragma unroll
    for (int k = 0; k < kOpponents; ++k) {
      const uint32_t mask = device::ballot(river == k);
      if (river == k) {
        const int index = counts[k] + __popc(mask & ((1u << at.lane) - 1u));
        events[k][bounds.index(index, 1, kMaxEvents)] = row | static_cast<uint32_t>(position - kFirstTile) << kRowBits;
      }
      counts[k] += __popc(mask);
    }
  }
}

// 同じ色か字牌の組の、最初の牌。組の数なら、牌の数。
__host__ __device__ constexpr int firstOf(int family) {
  if (family >= kSuits) return family == kSuits ? kSuited : family == kSuits + 1 ? kSuited + 4 : kTiles;
  return kFullSuits ? family * kRanks : family == 0 ? 0 : 2 + (family - 1) * kRanks;
}

// s と、同じ色か字牌の組の和、全ての牌の和を置く。ウェーブ 0 のほかが受け持つ。
__device__ __forceinline__ void stageTiles(const uint16_t* tiles,
                                           uint16_t (&lines)[kPlaces + kFamilies + 1][kTileStride],
                                           const Position& at) {
  const int item = (at.wave - 1) * kWave + at.lane;
  const int place = item / 2, octet = item % 2 * kOctet;
  static_assert(2 * kPlaces <= (kWaves - 1) * kWave);
  if (place < kPlaces) {
    const int block = min(place / kSuitPlaces, kSuits);
    const int offset = place - block * kSuitPlaces - kReach;  // 空きの行は負
    const int tile = offset < 0 ? -1 : block < kSuits ? suitedToken(block, offset) : kSuited + offset;
    const u32x4 own = loadOctet(tiles + max(tile, 0) * kTileStride + octet);
    storeOctet(&lines[place][octet], tile >= 0 ? own : u32x4{});
  }
  if (at.wave != 1) return;
  const int family = at.column;
  const int first = firstOf(min(family, kFamilies));
  const int count = firstOf(min(family + 1, kFamilies)) - first;
  float sums[kOctet] = {};
#pragma unroll
  for (int n = 0; n < kRanks; ++n) {
    float own[kOctet];
    half::unpack8(loadOctet(tiles + min(first + n, kTiles - 1) * kTileStride + at.octet), own);
#pragma unroll
    for (int v = 0; v < kOctet; ++v) sums[v] += n < count ? own[v] : 0.0f;
  }
#pragma unroll
  for (int v = 0; v < kOctet; ++v) {
    const float every = halfSum(sums[v]);
    sums[v] = family < kFamilies ? sums[v] * familyScale(family) : every;
  }
  if (family <= kFamilies) storeOctet(&lines[kPlaces + family][at.octet], half::pack8(sums));
}

// 表の行の続きの kQuad 個。
__device__ __forceinline__ f32x4 quadOf(const u32x4 (&parts)[kQuadRow / kOctet], TileGroup group) {
  const u32x4 words = parts[group / 2];
  const uint32_t low = words[group % 2 * 2], high = words[group % 2 * 2 + 1];
  return half::unpack4(low, high);
}

// 1 つのウェーブが、並べたイベントの値を、順に、組ごとの問いの牌へ足す。lane は、1 人の相手の、マスの値の kQuad 個を受け持つ。
__device__ __forceinline__ void addEvents(const CellArgs& args, int row, const int (&counts)[kOpponents],
                                          CellShared& shared, const Position& at, Bounds& bounds) {
  constexpr int kAhead = 4;  // 続けて読んでおくイベントの数
  const int river = at.lane / kQuads, quad = at.lane % kQuads, first = quad * kQuad;
  if (river >= kOpponents) return;
  const auto quadAt = [&](const Span<const uint16_t>& values, size_t line) {
    const auto* words =
        reinterpret_cast<const uint32_t*>(values.data + bounds.index(line * kCellStride + first, kQuad, values.limit));
    const uint32_t low = words[0], high = words[1];
    return half::unpack4(low, high);
  };
  f32x4 every = quadAt(args.seats, static_cast<size_t>(row) * kOpponents + river) + quadAt(args.rounds, row);
  auto& near = shared.near[river];
  auto& family = shared.family[river];
  const auto add = [&](float (&line)[kRiverCell], const f32x4& values) {
    *reinterpret_cast<f32x4*>(&line[first]) += values;
  };
  int count = 0;
#pragma unroll
  for (int k = 0; k < kOpponents; ++k) count = river == k ? counts[k] : count;
#pragma unroll 1
  for (int n = 0; n < count; n += kAhead) {
    uint32_t events[kAhead];
    u32x4 parts[kAhead][kQuadRow / kOctet];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) events[i] = shared.events[river][min(n + i, count - 1)];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const size_t line = static_cast<size_t>(events[i] & ((1u << kRowBits) - 1u)) * kPartRow + quad * kQuadRow;
      const uint16_t* from = args.parts.data + bounds.index(line, kQuadRow, args.parts.limit);
#pragma unroll
      for (int w = 0; w < kQuadRow / kOctet; ++w) parts[i][w] = loadOctet(from + w * kOctet);
    }
    scheduleBoundary();
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      if (n + i >= count) continue;
      const int tile = events[i] >> kRowBits, place = placeOf(tile);
      const TileFace face = faceOf(tile);
      add(near[place], quadOf(parts[i], kSelf));
      if (tile < kSuited) {
        add(near[place + 1], quadOf(parts[i], kLeftOne));
        add(near[place - 1], quadOf(parts[i], kRightOne));
        add(near[place + 2], quadOf(parts[i], kLeftTwo));
        add(near[place - 2], quadOf(parts[i], kRightTwo));
        add(near[place + 3], quadOf(parts[i], kLeftThree));
        add(near[place - 3], quadOf(parts[i], kRightThree));
        f32x4 others = quadOf(parts[i], kOtherSuits);
        f32x4 whole = quadOf(parts[i], kWholeSuit);
        if constexpr (!kFullSuits) {
          others = others * otherSuitsScale(face.rank);
          whole = whole * familyScale(face.family);
        }
        add(near[suitedPlace((face.family + 1) % kSuits, face.rank)], others);
        add(near[suitedPlace((face.family + 2) % kSuits, face.rank)], others);
        add(family[face.family], whole);
      } else {
        add(family[face.family], quadOf(parts[i], kHonorFamily) * familyScale(face.family));
      }
      every += quadOf(parts[i], kEveryTile);
    }
    scheduleBoundary();
  }
#pragma unroll
  for (int f = 0; f < kFamilies; ++f) add(family[f], every);
}

// ウェーブが、出力のタイル 1 つの、牌の分の積の和を、全ての牌について求める。
__device__ __forceinline__ void multiplyTiles(const RiverTables& tables, const Reader& reader, int output,
                                              CellShared& shared, const Position& at) {
  Fp16Fragment weights[kTileGroups];
#pragma unroll
  for (int g = 0; g < kTileGroups; ++g) weights[g] = reader.weights(tables.near[output][g]);
  const auto line = [&](int place) { return half::sharedFragment(shared.tiles[place]); };
  constexpr int kSuitedPanels = tilesOf(kSuited);
#pragma unroll
  for (int panel = 0; panel <= kSuitedPanels; ++panel) {
    const bool suited = panel < kSuitedPanels;
    const int index = (suited ? panel * kMatrixTile : kSuited) + at.column;
    const int end = suited ? kSuited : kTiles;
    const int tile = min(index, end - 1);
    const int place = placeOf(tile);
    const TileFace face = faceOf(tile);
    SumFragment sum = mma(weights[kSelf], line(place), SumFragment{});
    if (suited) {
      sum = mma(weights[kLeftOne], line(place - 1), sum);
      sum = mma(weights[kRightOne], line(place + 1), sum);
      sum = mma(weights[kLeftTwo], line(place - 2), sum);
      sum = mma(weights[kRightTwo], line(place + 2), sum);
      sum = mma(weights[kLeftThree], line(place - 3), sum);
      sum = mma(weights[kRightThree], line(place + 3), sum);
      const Fp16Fragment others = line(suitedPlace((face.family + 1) % kSuits, face.rank)) +
                                  line(suitedPlace((face.family + 2) % kSuits, face.rank));
      if constexpr (kFullSuits) {
        sum = mma(weights[kOtherSuits], others, sum);
      } else {
        const f32x8 product(mma(weights[kOtherSuits], others, SumFragment{}));
        f32x8 held(sum);
#pragma unroll
        for (int v = 0; v < kOctet; ++v) held[v] += product[v] * otherSuitsScale(face.rank);
        sum = SumFragment(held);
      }
      sum = mma(weights[kWholeSuit], line(kPlaces + face.family), sum);
    } else {
      sum = mma(weights[kHonorFamily], line(kPlaces + face.family), sum);
    }
    sum = mma(weights[kEveryTile], line(kPlaces + kFamilies), sum);
    const u32x4 packed = packOctet(f32x8(sum));
    if (index < end) storeOctet(&shared.products[tile][output * kMatrixTile + at.octet], packed);
  }
}

// ワークグループが 1 行の v を作る。ウェーブ 0 がイベントの分を足す間に、ほかのウェーブが牌の分の積を求める。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void cellKernel(CellArgs args) {
  __shared__ CellShared shared;
  const Position at;
  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  const Reader reader(args.tables, at);
  Bounds bounds;
  static_assert(kWaves == 1 + kCellTiles);

  auto* zeros = reinterpret_cast<u32x4*>(&shared.near[0][0][0]);
  for (int v = tid; v < static_cast<int>(offsetof(CellShared, tiles) / sizeof(u32x4)); v += kThreads) {
    zeros[v] = u32x4{};
  }
  int counts[kOpponents] = {};
  if (at.wave == 0) {
    listEvents(args.notes.data[bounds.index(row, 1, args.notes.limit)], shared.events, counts, at, bounds);
  } else {
    constexpr int kRowTiles = kTiles * kTileStride;
    stageTiles(args.tiles.data + bounds.index(static_cast<size_t>(row) * kRowTiles, kRowTiles, args.tiles.limit),
               shared.tiles, at);
  }
  device::sharedBarrier();
  if (at.wave == 0) {
    addEvents(args, row, counts, shared, at, bounds);
  } else {
    multiplyTiles(*args.tables, reader, at.wave - 1, shared, at);
  }
  device::sharedBarrier();

  constexpr int kRowValues = kTiles * kRiverRow;
  uint16_t* values =
      args.values.data + bounds.index(static_cast<size_t>(row) * kRowValues, kRowValues, args.values.limit);
  constexpr int kLine = kOpponents * kRiverCell / kOctet;  // 牌 1 つの、続きの 8 つの数
#pragma unroll
  for (int first = 0; first < kTiles * kLine; first += kThreads) {
    const int item = first + tid;
    if (item >= kTiles * kLine) continue;
    const int tile = item / kLine, column = item % kLine * kOctet;
    const int river = column / kRiverCell, cell = column % kRiverCell;
    const auto* near = reinterpret_cast<const f32x4*>(&shared.near[river][placeOf(tile)][cell]);
    const auto* family = reinterpret_cast<const f32x4*>(&shared.family[river][faceOf(tile).family][cell]);
    const f32x4 sums[2] = {near[0] + family[0], near[1] + family[1]};
    float raised[kOctet];
    half::unpack8(loadOctet(&shared.products[tile][cell]), raised);
#pragma unroll
    for (int v = 0; v < kOctet; ++v) raised[v] = siluFast(sums[v / 4][v % 4] + raised[v]);
    storeOctet(values + tile * kRiverRow + column, half::pack8(raised));
  }
  bounds.trap();
}

struct OutputArgs {
  Span<const uint16_t> values;  // v [行, 牌, kRiverRow]
  const RiverTables* tables;
  Span<uint16_t> residual;  // [トークン, H]
  TokenLayout layout;
};

constexpr int kPanels = 2;  // 牌の残差へ足すウェーブが受け持つ、トークンのタイルの数

// ウェーブが続きの牌 kPanels·16 個を受け持ち、y_t へ W_o·[v_kt]_k を足す。
__device__ __forceinline__ void addTiles(const OutputArgs& args, int unit, const Reader& reader, const Position& at,
                                         Bounds& bounds) {
  const RiverTables& tables = *args.tables;
  const int tiles = args.layout.rows * kTiles, first = unit * kPanels * kMatrixTile;
  Fp16Fragment values[kPanels][kRowSteps];
  uint16_t* state[kPanels];
  bool held[kPanels];
#pragma unroll
  for (int p = 0; p < kPanels; ++p) {
    const int index = first + p * kMatrixTile + at.column;
    held[p] = index < tiles;
    const int tile = min(index, tiles - 1);
    const uint16_t* from =
        args.values.data + bounds.index(static_cast<size_t>(tile) * kRiverRow, kRiverRow, args.values.limit) + at.octet;
    const size_t token = static_cast<size_t>(1 + args.layout.seats) * args.layout.rows + tile;
    state[p] = args.residual.data + bounds.index(token * kHidden, kHidden, args.residual.limit) + at.octet;
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) values[p][s] = half::joinHalves(loadOctet(from + s * kMatrixTile));
  }
#pragma unroll 1
  for (int output = 0; output < kStateSteps; ++output) {
    Fp16Fragment weights[kRowSteps];
    u32x4 own[kPanels];
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) weights[s] = reader.weights(tables.tileOutput[output][s]);
#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
      if (held[p]) own[p] = loadOctet(state[p] + output * kMatrixTile);
    }
    scheduleBoundary();
#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
      SumFragment sum{};
#pragma unroll
      for (int s = 0; s < kRowSteps; ++s) sum = mma(weights[s], values[p][s], sum);
      const f32x8 added(sum);
      if (held[p]) storeOctet(state[p] + output * kMatrixTile, half::add8(own[p], added));
    }
    scheduleBoundary();
  }
}

// ウェーブが、行と相手の組 16 個を受け持ち、y_k へ W_p·⌊Σ_t v_kt/√牌の種類の数⌉ を足す。
__device__ __forceinline__ void addSeats(const OutputArgs& args, int unit, const Reader& reader, const Position& at,
                                         Bounds& bounds) {
  const RiverTables& tables = *args.tables;
  const int seats = args.layout.rows * kOpponents, first = unit * kMatrixTile;
  const bool held = first + at.column < seats;
  const int seat = min(first + at.column, seats - 1), row = seat / kOpponents, river = seat % kOpponents;
  constexpr int kRowValues = kTiles * kRiverRow;
  // 最後のタイルの後ろの 8 つは、次の相手の値か空きで、重みが 0。
  const uint16_t* values = args.values.data +
                           bounds.index(static_cast<size_t>(row) * kRowValues, kRowValues, args.values.limit) +
                           river * kRiverCell + at.octet;
  constexpr int kAhead = kTiles % 2 == 0 ? kTiles / 2 : kTiles / 3;  // 続けて読んでおく牌の数
  static_assert(kTiles % kAhead == 0, "the tiles are read in equal parts");
  Fp16Fragment totals[kCellTiles];
#pragma unroll
  for (int s = 0; s < kCellTiles; ++s) {
    float sums[kOctet] = {};
#pragma unroll 1
    for (int tile = 0; tile < kTiles; tile += kAhead) {
      u32x4 own[kAhead];
#pragma unroll
      for (int i = 0; i < kAhead; ++i) own[i] = loadOctet(values + (tile + i) * kRiverRow + s * kMatrixTile);
      scheduleBoundary();
#pragma unroll
      for (int i = 0; i < kAhead; ++i) {
        float cells[kOctet];
        half::unpack8(own[i], cells);
#pragma unroll
        for (int v = 0; v < kOctet; ++v) sums[v] += cells[v];
      }
    }
#pragma unroll
    for (int v = 0; v < kOctet; ++v) sums[v] *= groupScale(kEveryTile);
    totals[s] = half::joinHalves(half::pack8(sums));
  }
  const size_t token = args.layout.index(row, 0, kFirstRiver + river);
  uint16_t* state = args.residual.data + bounds.index(token * kHidden, kHidden, args.residual.limit) + at.octet;
#pragma unroll 1
  for (int output = 0; output < kStateSteps; ++output) {
    Fp16Fragment weights[kCellTiles];
#pragma unroll
    for (int s = 0; s < kCellTiles; ++s) weights[s] = reader.weights(tables.seatOutput[output][s]);
    const u32x4 own = held ? loadOctet(state + output * kMatrixTile) : u32x4{};
    scheduleBoundary();
    SumFragment sum{};
#pragma unroll
    for (int s = 0; s < kCellTiles; ++s) sum = mma(weights[s], totals[s], sum);
    const f32x8 added(sum);
    if (held) storeOctet(state + output * kMatrixTile, half::add8(own, added));
    scheduleBoundary();
  }
}

// 牌の残差へ足すウェーブの後ろに、相手の席の残差へ足すウェーブを並べる。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void outputKernel(OutputArgs args, int tileWaves) {
  const Position at;
  const Reader reader(args.tables, at);
  Bounds bounds;
  if (at.unit < tileWaves) {
    addTiles(args, at.unit, reader, at, bounds);
  } else if (at.unit - tileWaves < wavesOf(args.layout.rows * kOpponents)) {
    addSeats(args, at.unit - tileWaves, reader, at, bounds);
  }
  bounds.trap();
}

struct ThreatArgs {
  Span<const uint16_t> states;  // 幹の出力 [トークン, H]
  const RiverTables* tables;
  Span<uint16_t> threats;  // [行, 相手, kRiverWidth]
  TokenLayout layout;
};

// ウェーブが、相手の席 16 個の W_c·s_k + b_c を求める。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void threatKernel(ThreatArgs args) {
  const Position at;
  const RiverTables& tables = *args.tables;
  const Reader reader(args.tables, at);
  const int seats = args.layout.rows * kOpponents, first = at.unit * kMatrixTile;
  if (first >= seats) return;
  Bounds bounds;
  f32x8 bias[kWidthTiles];
#pragma unroll
  for (int j = 0; j < kWidthTiles; ++j) bias[j] = reader.octet(tables.threatBias, j);
  const auto token = [&](int i) { return args.layout.index(i / kOpponents, 0, kFirstRiver + i % kOpponents); };
  project<false>(args.states, first, seats, token, tables.threat, bias, 0.0f, args.threats, reader, at, bounds);
  bounds.trap();
}

struct CostArgs {
  RiverRead read;
  Span<const uint16_t> values;   // v [行, 牌, kRiverRow]
  Span<const uint16_t> threats;  // [行, 相手, kRiverWidth]
  const RiverTables* tables;
  Span<uint16_t> costs;  // h [遷移, kRiverWidth]
};

// ウェーブが、続きの遷移 16 個の h を求める。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void costKernel(CostArgs args) {
  const Position at;
  const int transitions = args.read.transitions;
  const int first = at.unit * kMatrixTile;
  if (first >= transitions) return;
  const RiverTables& tables = *args.tables;
  const Reader reader(args.tables, at);
  Bounds bounds;
  const int transition = min(first + at.column, transitions - 1);
  const int row = args.read.rows.ofTransition(transition, args.read.layout.rows, bounds);
  const int tile = args.read.tiles.tile(transition, bounds);
  const uint32_t discards = tile > 0 ? ~0u : 0u;  // 捨てる牌の無い遷移の h は 0
  const size_t cell = static_cast<size_t>(row) * kTiles + max(tile, 1) - 1;
  const uint16_t* values = args.values.data + bounds.index(cell * kRiverRow, kRiverRow, args.values.limit) + at.octet;
  constexpr int kRowThreats = kOpponents * kRiverWidth;
  const uint16_t* threats = args.threats.data +
                            bounds.index(static_cast<size_t>(row) * kRowThreats, kRowThreats, args.threats.limit) +
                            at.octet;
  // 相手ごとの値の、最後のタイルの後ろの 8 つは、次の相手の値か空きで、重みが 0。
  Fp16Fragment cells[kOpponents][kCellTiles], weights[kWidthTiles][kCellTiles];
  u32x4 factors[kOpponents][kWidthTiles];
#pragma unroll
  for (int k = 0; k < kOpponents; ++k) {
#pragma unroll
    for (int s = 0; s < kCellTiles; ++s) {
      cells[k][s] = half::joinHalves(loadOctet(values + k * kRiverCell + s * kMatrixTile));
    }
#pragma unroll
    for (int j = 0; j < kWidthTiles; ++j) factors[k][j] = loadOctet(threats + k * kRiverWidth + j * kMatrixTile);
  }
#pragma unroll
  for (int j = 0; j < kWidthTiles; ++j) {
#pragma unroll
    for (int s = 0; s < kCellTiles; ++s) weights[j][s] = reader.weights(tables.board[j][s]);
  }
  scheduleBoundary();
  uint16_t* costs = args.costs.data +
                    bounds.index(static_cast<size_t>(transition) * kRiverWidth, kRiverWidth, args.costs.limit) +
                    at.octet;
#pragma unroll
  for (int j = 0; j < kWidthTiles; ++j) {
    const SumFragment bias(reader.octet(tables.boardBias, j));
    float sums[kOctet] = {};
#pragma unroll
    for (int k = 0; k < kOpponents; ++k) {
      SumFragment product = bias;
#pragma unroll
      for (int s = 0; s < kCellTiles; ++s) product = mma(weights[j][s], cells[k][s], product);
      const f32x8 raised(product);
      float factor[kOctet];
      half::unpack8(factors[k][j], factor);
#pragma unroll
      for (int v = 0; v < kOctet; ++v) {
        const float own = raised[v];
        sums[v] = fusedMultiplyAdd(siluFast(own), factor[v], sums[v]);
      }
    }
    if (first + at.column < transitions) storeOctet(costs + j * kMatrixTile, half::pack8(sums) & discards);
  }
  bounds.trap();
}

}  // namespace

RiverBoard::RiverBoard(int rows, int transitions, int eventRows)
    : tables_(sizeof(RiverTables), "the river weights"),
      parts_(static_cast<size_t>(eventRows) * kPartRow, "the river event table"),
      tiles_(static_cast<size_t>(rows) * kTiles * kTileStride, "the river tiles"),
      seats_(static_cast<size_t>(rows) * kOpponents * kCellStride, "the river seats"),
      rounds_(static_cast<size_t>(rows) * kCellStride, "the river rounds"),
      values_(static_cast<size_t>(rows) * kTiles * kRiverRow, "the river boards"),
      threats_(static_cast<size_t>(rows) * kOpponents * kRiverWidth, "the river threats"),
      costs_(static_cast<size_t>(transitions) * kRiverWidth, "the river costs") {
  require(eventRows <= 1 << kRowBits, "the river boards cannot number " + std::to_string(eventRows) + " event rows");
}

void RiverBoard::publish(const RiverWeights& weights, gpu::Stream stream) {
  tableKernel<<<dim3(1), dim3(kTableThreads), 0, stream>>>(weights, reinterpret_cast<RiverTables*>(tables_.data()));
  PRISM_GPU(gpu::lastError());
  // 牌の行の空きの列は、マスの値を書く時に触らない。
  PRISM_GPU(gpu::clear(values_.data(), 0, values_.count() * sizeof(uint16_t), stream));
}

void RiverBoard::mix(const RiverMix& args, gpu::Stream stream) {
  const TokenLayout& layout = args.layout;
  const size_t fixedElements = static_cast<size_t>(layout.fixed()) * layout.rows * kHidden;
  if (args.events > 0) {
    const EventArgs events{args.residual.from(fixedElements), args.missing, tables(), parts_.span(), args.epsilon};
    eventKernel<<<dim3(groups(args.events, kWaves * kMatrixTile)), dim3(kThreads), 0, stream>>>(events);
  }
  const StateArgs states{args.residual, tables(), tiles_.span(), seats_.span(), rounds_.span(), layout, args.epsilon};
  const int stateWaves = wavesOf(layout.rows * kTiles) + wavesOf(layout.rows * kOpponents) + wavesOf(layout.rows);
  stateKernel<<<dim3(groups(stateWaves, kWaves)), dim3(kThreads), 0, stream>>>(states);
  const CellArgs cells{args.notes,     parts_.span(), tiles_.span(), seats_.span(),
                       rounds_.span(), tables(),      values_.span()};
  cellKernel<<<dim3(layout.rows), dim3(kThreads), 0, stream>>>(cells);
  const OutputArgs outputs{values_.span(), tables(), args.residual, layout};
  const int tileWaves = groups(layout.rows * kTiles, kPanels * kMatrixTile);
  const int outputWaves = tileWaves + wavesOf(layout.rows * kOpponents);
  outputKernel<<<dim3(groups(outputWaves, kWaves)), dim3(kThreads), 0, stream>>>(outputs, tileWaves);
  PRISM_GPU(gpu::lastError());
}

RiverCosts RiverBoard::read(const RiverRead& args, gpu::Stream stream) {
  const ThreatArgs threats{args.state, tables(), threats_.span(), args.layout};
  threatKernel<<<dim3(groups(args.layout.rows * kOpponents, kWaves * kMatrixTile)), dim3(kThreads), 0, stream>>>(
      threats);
  const CostArgs costs{args, values_.span(), threats_.span(), tables(), costs_.span()};
  costKernel<<<dim3(groups(args.transitions, kWaves * kMatrixTile)), dim3(kThreads), 0, stream>>>(costs);
  PRISM_GPU(gpu::lastError());
  const auto& output = tables()->output;
  return {costs_.span(), {&output[0][0][0][0][0], sizeof(output) / sizeof(uint16_t)}};
}

}  // namespace prism::PRISM_RULE::transition
