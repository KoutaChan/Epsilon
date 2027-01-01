#include "training/river_board.h"

#include <stdexcept>
#include <string>

#include "training/board_sets.h"
#include "training/key_note.h"
#include "training/gradient_tiles.h"
#include "training/tile_products.h"

namespace prism::PRISM_RULE::training {
namespace {

// 相手ごとの河の盤の順伝播と逆伝播。トークンの表現・射影の出力・盤の値は BF16、積の累積・統計・ゲイン・バイアスは FP32、⌊·⌉ は BF16 への 1 回の
// 丸め、N は RMSNorm。相手 k、牌 t、組 g の牌の集合 G_g(t) について
//
//   z_e = ⌊N(x_e)·Weᵀ + be⌉、c_t = ⌊N(y_t)·Wtᵀ⌉
//   s_k[G] = ⌊Σ_{s ∈ G} Σ_{e は k が起こした牌 s} silu(z_e) / √|G|⌉、s[G] = ⌊Σ_{s ∈ G} c_s / √|G|⌉
//   u_kt = [s_k[G_g(t)] | s[G_g(t)]]_g·Wnᵀ + bn + ⌊N(y_k)·Wsᵀ⌉ + ⌊N(y_局)·Wrᵀ⌉、v_kt = ⌊silu(u_kt)⌉
//   y_t ← ⌊y_t + ⌊[v_kt]_k·Woᵀ⌉⌉、y_k ← ⌊y_k + ⌊⌊Σ_t v_kt / √kTiles⌉·Wpᵀ⌉⌉
//
// 盤のカーネルのワークグループは 1 行を受け持つ。和は、異なる集合ごとに 1 度だけ求めて共有メモリに置き、牌の分の積は相手によらないので 1 度だけ
// 計算する。家族（色・風牌・三元牌）の組の集合は、同じ家族のどの牌でも同じなので、その積も家族ごとに 1 度だけ計算する。組は、左右を入れ替えると「その牌を和に含む牌」の
// 組になり、牌の数も変わらない。逆伝播では、イベントの勾配を、その牌を和に含む牌の勾配の和と、イベントごとに掛ける。
//
// 盤のカーネルの積は、左に重みを、右に値の行を置く（tile_products.h）。
constexpr int kEventCell = kRiverEvent, kTileCell = kRiverTile;
constexpr int kEventStride = kRiverEventStride, kTileStride = kRiverTileStride, kCellStride = kRiverCellStride;
// 河の行はマスの末尾に 8 列以上の余白を置く。出口の重みの写しは、実際の列数をタイルに切り上げるだけ。
constexpr int kTileOutputWidth = (kOpponents * kRiverCell + kMatrixTile - 1) / kMatrixTile * kMatrixTile;
static_assert(kTileOutputWidth == (kSeats == 4 ? 128 : 80));
static_assert(kTileOutputWidth <= kRiverRow);

constexpr int kGroupCell = kEventCell + kTileCell;
constexpr int kNearInputs = kTileGroups * kGroupCell;
constexpr int kTileOctets = kTileStride / 8, kCellOctets = kRiverCell / 8;
constexpr int kEventTiles = (kEventCell + kMatrixTile - 1) / kMatrixTile;
constexpr int kCellTiles = (kRiverCell + kMatrixTile - 1) / kMatrixTile;

constexpr int kRiverTiles = kOpponents * kTiles;  // 相手と牌の組。相手の順で、中は牌の順
// 2 タイルで 32 枚を扱う。四麻で残る三元牌 2 枚は、近くの組では自分の組だけが空でない。
constexpr int kTileBlocks = 2;
constexpr int kEdgeTile = kTileBlocks * kMatrixTile;
constexpr bool kHasEdge = kTiles > kEdgeTile;
constexpr int kEdgeTiles = 2;
static_assert(!kHasEdge || (kTiles - kEdgeTile == kEdgeTiles && kEdgeTile >= kSuited + kWinds));
static_assert(kTiles > kMatrixTile);
constexpr int kUnitBits = 20;  // イベントの値の固定小数点の刻み（fixedPoint）

// 近くの牌の射影の重みの写しの、組の列のステップ。始めの kNearGroups 個の組の後に、家族の組が続く。
template <int GroupColumns>
struct NearSteps {
  static constexpr int kNear = kNearGroups * GroupColumns / kMatrixTile;
  static constexpr int kAll = (kTileGroups * GroupColumns + kMatrixTile - 1) / kMatrixTile;
  static constexpr int kFamily = kAll - kNear;
  static_assert(kNearGroups * GroupColumns % kMatrixTile == 0 && GroupColumns % 8 == 0);
};
using EventSteps = NearSteps<kEventCell>;
using TileSteps = NearSteps<kTileStride>;
using CellSteps = NearSteps<kRiverCell>;

static_assert(kHidden / 8 == kWave, "a wave must hold one token");

struct ProjectTokensArgs {
  TokenProjection sections[kMaxTokenProjections];
  int firstGroup[kMaxTokenProjections];
  int count;
  float epsilon;
};

// ワークグループが受け持つ区画の番号。firstGroup は、区画の始めのワークグループ。
__device__ __forceinline__ int sectionOf(const int* firstGroup, int count) {
  int section = count - 1;
  while (section > 0 && static_cast<int>(blockIdx.x) < firstGroup[section]) --section;
  return section;
}

// token0 から続くトークンの、places が指す行の番号。割り算は、始めに 1 度だけする。
struct PlacedTokens {
  int row, rest, perRow, first, fixed;
  uint32_t reciprocal;

  __device__ __forceinline__ PlacedTokens(const TokenPlaces& places, int token0)
      : perRow(max(places.perRow, 1)), first(places.first), fixed(places.perRow == 0 ? 1 : places.fixed) {
    row = token0 / perRow;
    rest = token0 - row * perRow;
    reciprocal = 65536u / static_cast<uint32_t>(perRow) + 1u;
  }

  __device__ __forceinline__ uint32_t operator()(int token) const {
    const int all = rest + token, more = static_cast<int>(static_cast<uint32_t>(all) * reciprocal >> 16);
    return static_cast<uint32_t>((row + more) * fixed + first + all - more * perRow);
  }
};

// 区画を射影する。ウェーブは 16 トークンを受け持ち、行をレジスタに持つ。積は、左に重みを、右に行を置く: lane & 15 がトークンに、結果の要素 v が
// 列のタイルの 8·half + v 番目の出力になる。Normed なら入力を正規化し、Added なら、places の行 base に射影を足す。
template <int Steps, bool Normed, bool Added>
__global__ __launch_bounds__(kWave) void projectTokensKernel(ProjectTokensArgs args) {
  constexpr int kOctets = 2 * Steps;
  __shared__ TurnedRows<kTurned> turned;
  const TileThread at(threadIdx.x);
  const int index = sectionOf(args.firstGroup, args.count);
  const TokenProjection& section = args.sections[index];
  const int token0 = (blockIdx.x - args.firstGroup[index]) * kMatrixTile, last = section.tokens - 1 - token0;
  // 転置した重みで河の行へ勾配を書くとき、三麻の末尾 16 列には重みがない。
  int tiles = section.columns / kMatrixTile;
  if constexpr (!Added && !Normed && kTileOutputWidth < kRiverRow) {
    if (section.places.perRow == kTiles) tiles = kTileOutputWidth / kMatrixTile;
  }
  const PlacedTokens placed(section.places, token0);
  const auto place = [&](int token) { return placed(min(token, last)) * kHidden; };
  Bounds bounds;
  const auto read = [&](int token, int octet) {
    constexpr int kStride = Steps * kMatrixTile == kTileOutputWidth ? kRiverRow : Steps * kMatrixTile;
    const uint32_t row = Added ? static_cast<uint32_t>(token0 + min(token, last)) * kStride : place(token);
    return loadResult(section.source, row + 8 * octet, bounds);
  };
  u32x4 line[kOctets];
  if constexpr (Normed) {
    u32x4 own[Steps];
    turnRows<kOctets>(turned, at, read, [&](int first, int count) {
#pragma unroll
      for (int i = 0; i < count / 2; ++i) own[first / 2 + i] = loadVector(turned.at(at.column, 2 * i + at.half));
    });
    const float r = normalizeLine(line, own, section.gain, args.epsilon, at, bounds);
    if (at.column <= last && at.half == 0) {
      section.inverseRms.data[bounds.index(token0 + at.column, 1, section.inverseRms.limit)] = r;
    }
  } else {
    turnRows<kOctets>(turned, at, read, [&](int first, int count) {
#pragma unroll
      for (int i = 0; i < count; ++i) line[first + i] = loadVector(turned.at(at.column, i));
    });
  }
  Bf16Fragment values[Steps];
#pragma unroll
  for (int step = 0; step < Steps; ++step) {
    values[step] = rowFragment<Bf16Fragment>(line[2 * step], line[2 * step + 1]);
  }

  const tile::FragmentWeights weight = tile::fragmentWeights(section.weight, 8 * kOctets, weightLine(at.column));
  const auto finish = [&](int column, const f32x8& product) -> u32x4 {
    float result[8] = {};
    if (static_cast<size_t>(column) < section.bias.limit)
      loadRows(*placeOf<float[8]>(section.bias.data, column), result);
#pragma unroll
    for (int v = 0; v < 8; ++v) result[v] += product[v];
    return RoundedVector(result);
  };
  const auto outputAt = [&](int token) { return static_cast<uint32_t>(token0 + token) * section.columns; };
  if constexpr (Normed) {
    // 出力の行は短いので、lane が 1 トークンずつ書いても行の続きになる。
    projectLine(
        values, weight, tiles, [](int) {},
        [&](int tile, const f32x8& product) {
          const int column = tile * kMatrixTile + 8 * at.half;
          const u32x4 packed = finish(column, product);
          if (at.column <= last) storeResult(section.output, outputAt(at.column) + column, packed, bounds);
        },
        bounds);
  } else {
    u32x4 old[PartItem::kPasses];
    projectRows(
        values, weight, tiles, turned, at,
        [&](int pass, const PartItem& item, int column) {
          if constexpr (Added) old[pass] = loadResult(section.base, place(item.token) + column, bounds);
        },
        finish,
        [&](int pass, const PartItem& item, int column, const u32x4& change) {
          if (item.token > last) return;
          if constexpr (Added) {
            storeResult(section.output, place(item.token) + column, roundedSum(old[pass], change), bounds);
          } else {
            storeResult(section.output, outputAt(item.token) + column, change, bounds);
          }
        },
        bounds);
  }
  bounds.trap();
}

// 行のイベントの範囲。
struct EventRange {
  int first, count;

  __device__ __forceinline__ EventRange(const int32_t* rows, const TrunkShape& shape, int row) {
    const int32_t* range = rows + static_cast<size_t>(row) * shape.rowWidth;
    first = uniform(range[shape.firstEvent]);
    count = uniform(range[shape.eventCount]);
  }
};

// 集合の牌のビットを、ウェーブで一様な値にする。
__device__ __forceinline__ uint64_t uniformKeys(uint64_t keys) {
  const uint32_t low = uniform(static_cast<int>(keys)), high = uniform(static_cast<int>(keys >> 32));
  return static_cast<uint64_t>(high) << 32 | low;
}

// 2 枚までの集合。牌が 1 枚なら、low と high は同じ牌で、scale は同じ値を 2 つ足した和を元に戻す。
struct SmallSet {
  int count, low, high;
  float scale;  // 1/√枚数

  __device__ __forceinline__ explicit SmallSet(uint64_t keys) {
    count = __popcll(static_cast<unsigned long long>(keys));
    low = __ffsll(static_cast<long long>(keys)) - 1;
    high = 63 - __clzll(static_cast<long long>(keys));
    scale = count == 1 ? 0.5f : inverseSqrt(2.0f);
  }

  // 三麻の萬子 2 枚の集合は家族の側で一度だけ書く。
  __device__ __forceinline__ bool pair() const { return count == 2 && (kFullSuits || low != 0 || high != 1); }
  __device__ __forceinline__ bool empty() const {
    return count == 0 || count > 2 || (!kFullSuits && low == 0 && high == 1);
  }
};

struct RiverBoardArgs {
  TrunkShape shape;
  const int32_t* rows;
  EventGroups groups;
  BoardNeighbors neighbors;
  const uint32_t* notes;  // イベントの印
  const uint16_t *units, *shared, *seats, *rounds;
  Span<const uint16_t> events, tiles;  // 重みの写しの、イベントの分と牌の分
  const float* bias;
  uint16_t *values, *slopes, *sums, *totals;
};

// 積は、始めの kOpponents 個のウェーブが相手 1 人ずつの 2 枚までの組のイベントの分、次が家族の組と残りの牌、その次が 2 枚までの組の牌の分を受け持つ。
constexpr int kFamilyWave = kOpponents;
constexpr int kForwardWaves = (kMaxRowTokens + kWave - 1) / kWave;
static_assert(kForwardWaves >= kFamilyWave + 2);
constexpr int kForwardThreads = kForwardWaves * kWave;

struct alignas(16) RiverBoardShared {
  union {
    struct {
      int cells[kOpponents][kTiles][kEventCell], families[kOpponents][kFamilies][kEventCell];
    };
    struct {
      float joint[kEdgeTile][kCellStride];                // 牌の分の、2 枚までの組の積
      float offsets[kOpponents][kFamilies][kCellStride];  // 家族の組の積と、バイアス・席・局の分
      float partial[kOpponents][2][kCellStride];          // 牌についての和の、残りを除いた牌の分と、残りの牌の分
    };
  };
  uint16_t events[kOpponents][kBoardSets][kEventCell];
  uint16_t tiles[kBoardSets][kTileStride];
};

__global__ PRISM_BLOCK_BOUNDS(kForwardThreads, 4) void riverBoardKernel(RiverBoardArgs args) {
  static_assert(sizeof(RiverBoardShared) <= device::kStaticSharedBytes, "a row exceeds the shared memory");
  __shared__ RiverBoardShared shared;
  const TrunkShape& shape = args.shape;
  const TileThread at(threadIdx.x);
  const int row = blockIdx.x, tid = at.tid;
  const uint32_t firstTile = row * kTiles;
  const bool nearWave = at.wave < kFamilyWave, familyWave = at.wave == kFamilyWave;
  Bounds bounds;

  // 積の行の、組ごとの集合の番号。家族のウェーブの行は、相手と家族の組で、ほかのウェーブの行は牌。
  const EventRange range(args.rows, shape, row);
  const int family = at.column % kFamilies;
  const uint16_t* const indices = args.neighbors.indices;
  const int second = kHasEdge ? kMatrixTile + at.column : min(kMatrixTile + at.column, kTiles - 1);
  const TileGroups groups[kTileBlocks] = {{indices, familyWave ? familyStart(family) : at.column}, {indices, second}};
  constexpr int kSetPasses = (kBoardSets - 2 + kForwardWaves) / kForwardWaves;
  uint64_t members[kSetPasses];
#pragma unroll
  for (int pass = 0; pass < kSetPasses; ++pass) {
    const int set = 1 + pass * kForwardWaves + at.wave;
    members[pass] = set < shape.sets ? args.neighbors.sets[set] : 0;
  }
  // ウェーブが受け持つイベントの中身の番号を、lane に 1 つずつ読む。
  static_assert(kForwardWaves * kWave >= kMaxRowTokens, "a wave must hold the contents of all its events");
  uint32_t contents = 0;
  if (range.count > 0) {
    const int event = range.first + min(at.wave + at.lane * kForwardWaves, range.count - 1);
    contents = static_cast<uint32_t>(*placeOf<int32_t>(args.groups.contents, event));
  }
  constexpr int kReads = 4;  // 先に読んでおくイベントの数
  uint32_t notes[kReads];
  uint16_t units[kReads];
  const auto read = [&](int first) {
#pragma unroll
    for (int i = 0; i < kReads; ++i) {
      const uint32_t event = range.first + max(0, min(first + i * kForwardWaves, range.count - 1));
      const uint32_t content = readLane(contents, min(first / kForwardWaves + i, kWave - 1));
      notes[i] = *placeOf<uint32_t>(args.notes, event);
      units[i] = *placeOf<uint16_t>(args.units, content * kEventStride + min(at.lane, kEventCell - 1));
    }
  };
  if (range.count > 0) read(at.wave);
  constexpr int kZeros = (sizeof(shared.cells) + sizeof(shared.families)) / sizeof(u32x4);
  for (int v = tid; v < kZeros; v += kForwardThreads) {
    reinterpret_cast<u32x4*>(shared.cells)[v] = u32x4{0u, 0u, 0u, 0u};
  }
  if (tid < kTiles * kTileOctets) {
    storeVector(&shared.tiles[1 + tid / kTileOctets][tid % kTileOctets * 8],
                loadVector(args.shared, firstTile * kTileStride + 8 * tid));
  }
  if (tid < kTileStride) shared.tiles[0][tid] = 0;
  if (tid < kOpponents * kEventCell) shared.events[tid / kEventCell][0][tid % kEventCell] = 0;
  if (tid < kTiles) {
    static_assert((kRiverRow - kOpponents * kRiverCell) % 8 == 0);
#pragma unroll
    for (int col = kOpponents * kRiverCell; col < kRiverRow; col += 8) {
      storeVector(args.values, (firstTile + tid) * kRiverRow + col, u32x4{0u, 0u, 0u, 0u});
    }
  }
  shareLocalWrites();

  // イベントの値を、起こした相手の、牌と家族の所へ足す。ウェーブは 1 度に 1 つのイベントを、lane は 1 つの成分を受け持つ。
  for (int first = at.wave; first < range.count;) {
#pragma unroll
    for (int i = 0; i < kReads; ++i) {
      if (first + i * kForwardWaves >= range.count) break;
      const KeyNote note{static_cast<uint32_t>(uniform(static_cast<int>(notes[i])))};
      const int river = note.owner() - kFirstRiver, tile = note.tile();
      if (river < 0 || tile < 0) continue;
      const int value = fixedPoint(siluFast(bf16Float(units[i])), kUnitBits);
      if (at.lane < kEventCell) {
        addShared(&shared.cells[river][tile][at.lane], value);
        addShared(&shared.families[river][familyOf(tile)][at.lane], value);
      }
    }
    first += kReads * kForwardWaves;
    if (first < range.count) read(first);
  }
  shareLocalWrites();

  // 集合ごとの和。ウェーブは集合を 1 つずつ受け持ち、始めの lane が相手ごとのイベントの分を、残りの lane が牌の分を足す。
#pragma unroll
  for (int pass = 0; pass < kSetPasses; ++pass) {
    const SmallSet small(uniformKeys(members[pass]));
    if (small.empty()) continue;
    const int set = 1 + pass * kForwardWaves + at.wave;
    if (at.lane < kEventCell) {
      int sum[kOpponents];
#pragma unroll
      for (int k = 0; k < kOpponents; ++k) {
        sum[k] = shared.cells[k][small.low][at.lane] + shared.cells[k][small.high][at.lane];
      }
#pragma unroll
      for (int k = 0; k < kOpponents; ++k) {
        shared.events[k][set][at.lane] = roundedBf16(static_cast<float>(sum[k]) * ldexpf(small.scale, -kUnitBits));
      }
    } else if (small.count == 2) {
      const int pair = at.lane - kEventCell;
      const uint32_t low = reinterpret_cast<const uint32_t*>(shared.tiles[1 + small.low])[pair];
      const uint32_t high = reinterpret_cast<const uint32_t*>(shared.tiles[1 + small.high])[pair];
      reinterpret_cast<uint32_t*>(shared.tiles[set])[pair] = roundedPair(
          (bf16Float(static_cast<uint16_t>(low)) + bf16Float(static_cast<uint16_t>(high))) * small.scale,
          (bf16Float(static_cast<uint16_t>(low >> 16)) + bf16Float(static_cast<uint16_t>(high >> 16))) * small.scale);
    }
  }
  for (int f = at.wave; f <= kFamilies; f += kForwardWaves) {
    const int set = uniform(familySet(args.neighbors.indices, f)), size = familySize(f);
    const float scale = inverseSqrt(static_cast<float>(size));
    if (at.lane < kEventCell) {
#pragma unroll
      for (int k = 0; k < kOpponents; ++k) {
        int sum = 0;
#pragma unroll
        for (int part = 0; part < kFamilies; ++part) {
          if (f == kFamilies || part == f) sum += shared.families[k][part][at.lane];
        }
        shared.events[k][set][at.lane] = roundedBf16(static_cast<float>(sum) * ldexpf(scale, -kUnitBits));
      }
    } else {
      const int pair = at.lane - kEventCell, start = 1 + familyStart(f);
      float low = 0.0f, high = 0.0f;
      for (int i = 0; i < size; ++i) {
        const uint32_t values = reinterpret_cast<const uint32_t*>(shared.tiles[start + i])[pair];
        low += bf16Float(static_cast<uint16_t>(values));
        high += bf16Float(static_cast<uint16_t>(values >> 16));
      }
      reinterpret_cast<uint32_t*>(shared.tiles[set])[pair] = roundedPair(low * scale, high * scale);
    }
  }
  shareLocalWrites();

  if (tid < shape.sets * kTileOctets) {
    storeVector(args.sums, static_cast<uint32_t>(row * shape.sets * kTileOctets + tid) * 8,
                loadVector(&shared.tiles[tid / kTileOctets][tid % kTileOctets * 8]));
  }
  const tile::FragmentWeights eventWeight =
      tile::fragmentWeights(args.events, EventSteps::kAll * kMatrixTile, weightLine(at.column));
  const tile::FragmentWeights tileWeight =
      tile::fragmentWeights(args.tiles, TileSteps::kAll * kMatrixTile, weightLine(at.column));
  SumFragment sum[kTileBlocks][kCellTiles] = {};
  if (nearWave) {
    multiplyValues<kTileBlocks, kCellTiles, EventSteps::kNear>(
        sum, eventWeight, 0,
        [&](int m, int step) {
          return groupValues<kEventCell, kNearGroups>(step, [&](int place, int part) {
            return loadVector(&shared.events[at.wave][groups[m][groupAt(place)]][8 * part]);
          });
        },
        bounds);
  } else if (familyWave) {
    // 積の行は、相手と家族の組。
    static_assert(kOpponents * kFamilies <= kMatrixTile);
    const int river = min(at.column / kFamilies, kOpponents - 1);
    const bool joined = at.column < kOpponents * kFamilies;
    float base[kCellTiles][8];
#pragma unroll
    for (int j = 0; j < kCellTiles; ++j) {
      const int first = j * kMatrixTile + 8 * at.half;
      float seat[8], round[8];
      unpack8(loadVector(args.seats, static_cast<uint32_t>(row * kOpponents + river) * kCellStride + first), seat);
      unpack8(loadVector(args.rounds, static_cast<uint32_t>(row) * kCellStride + first), round);
      if (first < kRiverCell) loadRows(*placeOf<float[8]>(args.bias, first), base[j]);
#pragma unroll
      for (int v = 0; v < 8; ++v) base[j][v] = first < kRiverCell ? base[j][v] + (seat[v] + round[v]) : 0.0f;
    }
    SumFragment wide[1][kCellTiles] = {};
    const auto familyNumber = [&](int place) { return joined ? groups[0][groupAt(kNearGroups + place)] : 0; };
    multiplyValues<1, kCellTiles, EventSteps::kFamily>(
        wide, eventWeight, EventSteps::kNear,
        [&](int, int step) {
          return groupValues<kEventCell, kFamilyGroups>(step, [&](int place, int part) {
            return loadVector(&shared.events[river][familyNumber(place)][8 * part]);
          });
        },
        bounds);
    multiplyValues<1, kCellTiles, TileSteps::kFamily>(
        wide, tileWeight, TileSteps::kNear,
        [&](int, int step) {
          return groupValues<kTileStride, kFamilyGroups>(
              step, [&](int place, int part) { return loadVector(&shared.tiles[familyNumber(place)][8 * part]); });
        },
        bounds);
#pragma unroll
    for (int j = 0; j < kCellTiles; ++j) {
      const int first = j * kMatrixTile + 8 * at.half;
      const f32x8 product(wide[0][j]);
      float values[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) values[v] = product[v] + base[j][v];
      if (joined) storeRows(&shared.offsets[river][family][first], values);
    }
    if constexpr (kHasEdge) {
      // 残りの牌の、相手ごとの、同じ牌の組の積。
      const int cell = at.column < kOpponents * kEdgeTiles ? at.column : 0;
      const int own = at.column < kOpponents * kEdgeTiles ? 1 + kEdgeTile + cell % kEdgeTiles : 0;
      SumFragment edges[1][kCellTiles] = {};
      multiplyValues<1, kCellTiles, kEventTiles>(
          edges, eventWeight, 0,
          [&](int, int step) {
            return groupValues<kEventCell, 1>(
                step, [&](int, int part) { return loadVector(&shared.events[cell / kEdgeTiles][own][8 * part]); });
          },
          bounds);
      multiplyValues<1, kCellTiles, 1>(
          edges, tileWeight, 0,
          [&](int, int) {
            return groupValues<kTileStride, 1>(0,
                                               [&](int, int part) { return loadVector(&shared.tiles[own][8 * part]); });
          },
          bounds);
#pragma unroll
      for (int j = 0; j < kCellTiles; ++j) sum[0][j] = edges[0][j];
    }
  } else if (kFullSuits || at.wave == kFamilyWave + 1) {
    multiplyValues<kTileBlocks, kCellTiles, TileSteps::kNear>(
        sum, tileWeight, 0,
        [&](int m, int step) {
          return groupValues<kTileStride, kNearGroups>(step, [&](int place, int part) {
            return loadVector(&shared.tiles[groups[m][groupAt(place)]][8 * part]);
          });
        },
        bounds);
#pragma unroll
    for (int m = 0; m < kTileBlocks; ++m) {
#pragma unroll
      for (int j = 0; j < kCellTiles; ++j) {
        const f32x8 product(sum[m][j]);
        float values[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) values[v] = product[v];
        storeRows(&shared.joint[m * kMatrixTile + at.column][j * kMatrixTile + 8 * at.half], values);
      }
    }
  }
  shareLocalWrites();
  f32x8 products[kTileBlocks][kCellTiles];
#pragma unroll
  for (int m = 0; m < kTileBlocks; ++m) {
#pragma unroll
    for (int j = 0; j < kCellTiles; ++j) products[m][j] = f32x8(sum[m][j]);
  }

  // 活性化。行のタイル m の、相手 river と牌 tile の行の積から、盤の値と傾きを書き、値を totals に足す。残りの牌の積には、牌の分も入っている。
  const auto activate = [&](int m, int river, int tile, bool inside, float (&totals)[kCellTiles][8]) {
#pragma unroll
    for (int j = 0; j < kCellTiles; ++j) {
      const int first = j * kMatrixTile + 8 * at.half;
      float own[8] = {}, offset[8], values[8], slopes[8];
      if (nearWave) loadRows(&shared.joint[tile][first], own);
      loadRows(&shared.offsets[river][familyOf(tile)][first], offset);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const float raised = products[m][j][v] + (own[v] + offset[v]);
        values[v] = siluFast(raised);
        slopes[v] = siluSlope(raised);
      }
      const RoundedVector rounded(values);
#pragma unroll
      for (int v = 0; v < 8; ++v) totals[j][v] += rounded.values[v];
      if (inside && first < kRiverCell) {
        const uint32_t place = (firstTile + tile) * kRiverRow + river * kRiverCell + first;
        storeVector(args.values, place, rounded);
        storeVector(args.slopes, place, RoundedVector(slopes));
      }
      device::scheduleLoads();
    }
  };
  float totals[kCellTiles][8] = {};
  if (nearWave) {
#pragma unroll
    for (int m = 0; m < kTileBlocks; ++m) {
      const int tile = m * kMatrixTile + at.column;
      if (kHasEdge || tile < kTiles) activate(m, at.wave, tile, true, totals);
    }
#pragma unroll
    for (int j = 0; j < kCellTiles; ++j) {
#pragma unroll
      for (int v = 0; v < 8; ++v) totals[j][v] = tileSum(totals[j][v]);
      if (at.column == 0) storeRows(&shared.partial[at.wave][0][j * kMatrixTile + 8 * at.half], totals[j]);
    }
  } else if (kHasEdge && familyWave) {
    // 行は、相手ごとに、残りの牌が続く並び。
    const int river = min(at.column / kEdgeTiles, kOpponents - 1);
    const bool inside = at.column < kOpponents * kEdgeTiles;
    activate(0, river, kEdgeTile + at.column % kEdgeTiles, inside, totals);
#pragma unroll
    for (int j = 0; j < kCellTiles; ++j) {
#pragma unroll
      for (int v = 0; v < 8; ++v) totals[j][v] += exchange<1>(totals[j][v]);
      if (inside && at.column % kEdgeTiles == 0) {
        storeRows(&shared.partial[river][1][j * kMatrixTile + 8 * at.half], totals[j]);
      }
    }
  }
  shareLocalWrites();
  constexpr int kVectors = kCellStride / 8;
  if (tid < kLeadingTokens * kVectors) {
    const int river = tid / kVectors - kFirstRiver, part = tid % kVectors;
    float total[8] = {};
    if (river >= 0 && part < kCellOctets) {
#pragma unroll
      for (int p = 0; p < (kHasEdge ? 2 : 1); ++p) {
        float values[8];
        loadRows(&shared.partial[river][p][8 * part], values);
#pragma unroll
        for (int v = 0; v < 8; ++v) total[v] += values[v];
      }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) total[v] *= inverseSqrt(static_cast<float>(kTiles));
    storeVector(args.totals, static_cast<uint32_t>(row * kLeadingTokens * kVectors + tid) * 8, RoundedVector(total));
  }
  bounds.trap();
}

struct RiverGradientArgs {
  TrunkShape shape;
  const int32_t* rows;
  EventGroups groups;
  BoardNeighbors neighbors;
  const uint32_t* notes;  // イベントの印
  const uint16_t *units, *slopes;
  Span<const uint16_t> events, tiles;                    // 転置した重みの写しの、イベントの分と牌の分
  const float *tileRms, *seatRms, *roundRms, *eventRms;  // 入口の射影の、入力の 1/rms
  const uint16_t *gradTiles, *gradTotals, *gradCells;    // 出口の 2 つの射影と、候補の層から来る、盤の値の勾配
  uint16_t *cells, *joint;
  uint16_t *gradUnits, *gradShared, *gradSeats, *gradRounds;  // 入口の射影の勾配に 1/rms を掛けた物
  uint16_t* activated;
  uint32_t* places;
};

constexpr int kBackwardWaves = 8;
constexpr int kBackwardThreads = kBackwardWaves * kWave;
constexpr int kTileWaves = kHasEdge ? 2 : 1;  // 牌の分の積を受け持つウェーブの数。2 つ目は残りの牌

struct alignas(16) RiverGradientShared {
  uint16_t sums[kOpponents + 1][kBoardSets][kRiverCell];  // 最後の相手の後に、相手についての和を置く
  float families[kOpponents][kFamilies][kRiverCell];
};

__global__ __launch_bounds__(kBackwardThreads) void riverBoardGradientKernel(RiverGradientArgs args) {
  static_assert(sizeof(RiverGradientShared) <= device::kStaticSharedBytes, "a row exceeds the shared memory");
  __shared__ RiverGradientShared shared;
  const TrunkShape& shape = args.shape;
  const TileThread at(threadIdx.x);
  const int row = blockIdx.x, tid = at.tid;
  const uint32_t firstTile = row * kTiles;
  const uint32_t firstPlace = row * kOpponents * kRiverPlaces;
  const uint16_t* const indices = args.neighbors.indices;
  const float share = inverseSqrt(static_cast<float>(kTiles));
  Bounds bounds;
  const auto cellAt = [&](int river, int place) { return (firstPlace + river * kRiverPlaces + place) * kRiverCell; };

  // 活性化の前の盤の値の勾配。牌 1 枚の集合の所に置く。
  const EventRange range(args.rows, shape, row);
  constexpr int kPairPasses = (kBoardSets - kFirstUnion + kBackwardWaves - 1) / kBackwardWaves;
  uint64_t members[kPairPasses];
#pragma unroll
  for (int pass = 0; pass < kPairPasses; ++pass) {
    const int set = kFirstUnion + pass * kBackwardWaves + at.wave;
    members[pass] = set < shape.sets ? args.neighbors.sets[set] : 0;
  }
  constexpr int kItems = kRiverTiles * kCellOctets, kPasses = (kItems + kBackwardThreads - 1) / kBackwardThreads;
  u32x4 inputs[kPasses][4];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int item = min(pass * kBackwardThreads + tid, kItems - 1), cell = item / kCellOctets,
              part = item % kCellOctets;
    const int river = cell / kTiles, tile = cell - river * kTiles;
    const uint32_t place = (firstTile + tile) * kRiverRow + river * kRiverCell + 8 * part;
    const uint32_t seat = static_cast<uint32_t>(row * kLeadingTokens + kFirstRiver + river) * kCellStride + 8 * part;
    inputs[pass][0] = loadVector(args.gradTiles, place);
    inputs[pass][1] = loadVector(args.gradCells, place);
    inputs[pass][2] = loadVector(args.gradTotals, seat);
    inputs[pass][3] = loadVector(args.slopes, place);
  }
  if (row == 0 && tid < kRiverMarks * kCellOctets) {
    // 牌の種類の印。始めの行は 0。
    const int kind = tid / kCellOctets - 1, element = kind - tid % kCellOctets * 8;
    u32x4 mark{0u, 0u, 0u, 0u};
#pragma unroll
    for (int v = 0; v < 8; ++v) mark[v / 2] |= kind >= 0 && element == v ? 0x3f80u << (16 * (v % 2)) : 0u;
    storeVector(args.cells, static_cast<uint32_t>(firstMark(shape.rows)) * kRiverCell + 8 * tid, mark);
  }
  if (tid < (kOpponents + 1) * kCellOctets) {
    const int river = tid / kCellOctets, column = tid % kCellOctets * 8;
    storeVector(&shared.sums[river][0][column], u32x4{0u, 0u, 0u, 0u});
    if (river < kOpponents) storeVector(args.cells, cellAt(river, 0) + column, u32x4{0u, 0u, 0u, 0u});
  }
  device::scheduleLoads();
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int item = pass * kBackwardThreads + tid;
    if (item >= kItems) break;
    const int cell = item / kCellOctets, column = item % kCellOctets * 8;
    const int river = cell / kTiles, tile = cell - river * kTiles;
    float sum[8], later[8], total[8], slope[8];
    unpack8(inputs[pass][0], sum);
    unpack8(inputs[pass][1], later);
    unpack8(inputs[pass][2], total);
    unpack8(inputs[pass][3], slope);
#pragma unroll
    for (int v = 0; v < 8; ++v) sum[v] = (sum[v] + later[v] + total[v] * share) * slope[v];
    const u32x4 packed = RoundedVector(sum);
    storeVector(&shared.sums[river][1 + tile][column], packed);
    storeVector(args.cells, cellAt(river, 1 + tile) + column, packed);
  }
  shareLocalWrites();

  // 家族の和。スレッドは、相手 1 人の、家族 1 つの 8 成分を受け持つ。足りない牌の代わりに、0 の集合を足す。
  static_assert(kOpponents * kFamilies * kCellOctets <= kBackwardThreads);
  if (tid < kOpponents * kFamilies * kCellOctets) {
    const int river = tid / (kFamilies * kCellOctets), family = tid / kCellOctets % kFamilies;
    const int start = 1 + familyStart(family), size = familySize(family), column = tid % kCellOctets * 8;
    float sum[8] = {};
#pragma unroll
    for (int i = 0; i < kRanks; ++i) {
      float values[8];
      unpack8(loadVector(&shared.sums[river][i < size ? start + i : 0][column]), values);
#pragma unroll
      for (int v = 0; v < 8; ++v) sum[v] += values[v];
    }
    storeRows(&shared.families[river][family][column], sum);
    const float scale = inverseSqrt(static_cast<float>(size));
#pragma unroll
    for (int v = 0; v < 8; ++v) sum[v] *= scale;
    const u32x4 packed = RoundedVector(sum);
    storeVector(&shared.sums[river][familySet(indices, family)][column], packed);
    storeVector(args.cells, cellAt(river, kFirstFamily + family) + column, packed);
  }
  // 2 枚の集合の和。ウェーブは集合を、lane は 1 人の相手の 4 成分を受け持つ。
  constexpr int kQuads = kRiverCell / 4;
  static_assert(kOpponents * kQuads <= kWave);
#pragma unroll
  for (int pass = 0; pass < kPairPasses; ++pass) {
    const SmallSet small(uniformKeys(members[pass]));
    if (!small.pair()) continue;
    if (at.lane < kOpponents * kQuads) {
      auto& lines = shared.sums[at.lane / kQuads];
      const int quad = at.lane % kQuads;
      const uint64_t low = reinterpret_cast<const uint64_t*>(lines[1 + small.low])[quad];
      const uint64_t high = reinterpret_cast<const uint64_t*>(lines[1 + small.high])[quad];
      float sum[4];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        sum[v] =
            (bf16Float(static_cast<uint16_t>(low >> (16 * v))) + bf16Float(static_cast<uint16_t>(high >> (16 * v)))) *
            small.scale;
      }
      reinterpret_cast<uint64_t*>(lines[kFirstUnion + pass * kBackwardWaves + at.wave])[quad] =
          static_cast<uint64_t>(roundedPair(sum[2], sum[3])) << 32 | roundedPair(sum[0], sum[1]);
    }
  }
  shareLocalWrites();

  // 相手についての和と、全部の牌についての和。
  const int all = uniform(familySet(indices, kFamilies));
  for (int v = tid; v < shape.sets * kCellOctets; v += kBackwardThreads) {
    const int set = v / kCellOctets, column = v % kCellOctets * 8;
    if (set == all) continue;
    float total[8] = {};
#pragma unroll
    for (int river = 0; river < kOpponents; ++river) {
      float values[8];
      unpack8(loadVector(&shared.sums[river][set][column]), values);
#pragma unroll
      for (int e = 0; e < 8; ++e) total[e] += values[e];
    }
    storeVector(&shared.sums[kOpponents][set][column], RoundedVector(total));
  }
  constexpr int kVectors = kCellStride / 8;
  if (tid < (kOpponents + 1) * kVectors) {
    const int river = tid / kVectors, column = tid % kVectors * 8;
    const bool one = river < kOpponents, inside = column < kRiverCell;
    float total[8] = {}, scaled[8];
    for (int k = one ? river : 0; inside && k < (one ? river + 1 : kOpponents); ++k) {
#pragma unroll
      for (int f = 0; f < kFamilies; ++f) {
        float values[8];
        loadRows(&shared.families[k][f][column], values);
#pragma unroll
        for (int v = 0; v < 8; ++v) total[v] += values[v];
      }
    }
    if (inside) {
#pragma unroll
      for (int v = 0; v < 8; ++v) scaled[v] = total[v] * share;
      const u32x4 packed = RoundedVector(scaled);
      storeVector(&shared.sums[river][all][column], packed);
      if (one) storeVector(args.cells, cellAt(river, kFirstFamily + kFamilies) + column, packed);
    }
    const uint32_t seat = row * kOpponents + river;
    const float inverse = one ? args.seatRms[seat] : args.roundRms[row];
#pragma unroll
    for (int v = 0; v < 8; ++v) scaled[v] = total[v] * inverse;
    storeVector(one ? args.gradSeats : args.gradRounds, (one ? seat : row) * kCellStride + column,
                RoundedVector(scaled));
  }
  shareLocalWrites();

  if (tid < kTiles * kVectors) {
    const int tile = tid / kVectors, part = tid % kVectors;
    const u32x4 count{bf16Round(static_cast<float>(kOpponents)), 0u, 0u, 0u};  // 足した相手の数
    storeVector(args.joint, firstTile * kCellStride + 8 * tid,
                part < kCellOctets ? loadVector(&shared.sums[kOpponents][1 + tile][8 * part]) : count);
  }
  // 牌の分。行は牌で、始めのウェーブが 32 枚まで、次が残りの牌を受け持つ。
  const auto addTiles = [&](int first, int m, bool inside, const f32x8& sum) {
    const uint32_t tile = firstTile + (inside ? first + m * kMatrixTile + at.column : 0);
    const float inverse = args.tileRms[tile];
    float scaled[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) scaled[v] = sum[v] * inverse;
    if (inside) storeVector(args.gradShared, tile * kTileStride + 8 * at.half, RoundedVector(scaled));
  };
  const tile::FragmentWeights tileWeight =
      tile::fragmentWeights(args.tiles, CellSteps::kAll * kMatrixTile, weightLine(at.column));
  if (at.wave == 0) {
    const int second = kHasEdge ? kMatrixTile + at.column : min(kMatrixTile + at.column, kTiles - 1);
    const TileGroups groups[kTileBlocks] = {{args.neighbors.mirrored, at.column}, {args.neighbors.mirrored, second}};
    SumFragment sum[kTileBlocks][1] = {};
    multiplyValues<kTileBlocks, 1, CellSteps::kAll>(
        sum, tileWeight, 0,
        [&](int m, int step) {
          return groupValues<kRiverCell, kTileGroups>(step, [&](int place, int part) {
            return loadVector(&shared.sums[kOpponents][groups[m][groupAt(place)]][8 * part]);
          });
        },
        bounds);
#pragma unroll
    for (int m = 0; m < kTileBlocks; ++m) {
      addTiles(0, m, kHasEdge || m * kMatrixTile + at.column < kTiles, f32x8(sum[m][0]));
    }
  } else if (kHasEdge && at.wave < kTileWaves) {
    const bool inside = at.column < kEdgeTiles;
    const TileGroups groups(args.neighbors.mirrored, inside ? kEdgeTile + at.column : 0);
    const auto values = [&](int step) {
      return groupValues<kRiverCell, kTileGroups>(step, [&](int place, int part) {
        return loadVector(&shared.sums[kOpponents][inside ? groups[groupAt(place)] : 0][8 * part]);
      });
    };
    // 近くの組では、同じ牌の組だけが空でない。
    SumFragment sum[1][1] = {};
    multiplyValues<1, 1, kCellTiles>(sum, tileWeight, 0, [&](int, int step) { return values(step); }, bounds);
    multiplyValues<1, 1, CellSteps::kFamily>(
        sum, tileWeight, CellSteps::kNear, [&](int, int step) { return values(CellSteps::kNear + step); }, bounds);
    addTiles(kEdgeTile, 0, inside, f32x8(sum[0][0]));
  }
  // イベントの分。行はイベントで、その牌を和に含む牌の勾配の和を読む。
  const tile::FragmentWeights eventWeight =
      tile::fragmentWeights(args.events, CellSteps::kAll * kMatrixTile, weightLine(at.column));
#pragma unroll 1
  for (int block = (at.wave + kBackwardWaves - kTileWaves) % kBackwardWaves; block * kMatrixTile < range.count;
       block += kBackwardWaves) {
    const int index = block * kMatrixTile + at.column;
    const uint32_t event = range.first + min(index, range.count - 1);
    const KeyNote note{args.notes[event]};
    const uint32_t content = args.groups.contents[event], place = args.groups.places[event];
    const int owner = note.owner() - kFirstRiver, tile = note.tile();
    const bool inside = index < range.count, valid = inside && owner >= 0 && tile >= 0;
    const int river = valid ? owner : 0;
    const TileGroups groups(args.neighbors.mirrored, valid ? tile : 0);
    const auto number = [&](int place) { return valid ? groups[groupAt(place)] : 0; };
    const uint64_t pair = args.neighbors.sets[number(kPairPlace)];
    const float inverse = args.eventRms[content];
    u32x4 units[kEventTiles];
#pragma unroll
    for (int j = 0; j < kEventTiles; ++j) {
      units[j] = loadVector(args.units, content * kEventStride + j * kMatrixTile + 8 * at.half);
    }
    SumFragment lowered[1][kEventTiles] = {};
    multiplyValues<1, kEventTiles, CellSteps::kAll>(
        lowered, eventWeight, 0,
        [&](int, int step) {
          return groupValues<kRiverCell, kTileGroups>(
              step, [&](int place, int part) { return loadVector(&shared.sums[river][number(place)][8 * part]); });
        },
        bounds);
#pragma unroll
    for (int j = 0; j < kEventTiles; ++j) {
      const int first = j * kMatrixTile + 8 * at.half;
      const f32x8 product(lowered[0][j]);
      float values[8], gradient[8];
      unpack8(units[j], values);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        gradient[v] = first < kEventCell ? siluSlope(values[v]) * product[v] * inverse : 0.0f;
        values[v] = first < kEventCell ? siluFast(values[v]) : 0.0f;
      }
      if (inside) {
        storeVector(args.gradUnits, place * kEventStride + first, RoundedVector(gradient));
        storeVector(args.activated, event * kEventStride + first, RoundedVector(values));
      }
    }
    if (inside) {
      const uint32_t none = firstPlace + river * kRiverPlaces;
      const auto placed = [&](int entry) -> uint32_t {
        if constexpr (!kFullSuits) {
          const bool single = pair != 0 && (pair & (pair - 1)) == 0;
          if (entry == kSingleEntry) return none + (single ? number(kPairPlace) : 0);
          if (single && (entry == kPairPlace || entry == kNearGroups)) return none;
        }
        if (entry == kPairPlace) return none + (pair == 0 ? 0 : __ffsll(static_cast<long long>(pair)));
        if (entry < kNearGroups) return none + number(entry);
        if (entry == kNearGroups) return none + (pair == 0 ? 0 : 64 - __clzll(static_cast<long long>(pair)));
        if (entry == kMarkEntry) return firstMark(shape.rows) + (valid ? 1 + tileKind(tile) : 0);
        if (entry > kMarkEntry) return none;
        const int family = entry == kMarkEntry - 1 ? kFamilies : familyOf(tile);
        return none + (number(entry - 1) == 0 ? 0 : kFirstFamily + family);
      };
      // 下の半分の lane は始めの、上の半分の lane は後の番号を書く。
      const int first = at.half * kPlacedEntries / 2;
#pragma unroll
      for (int i = 0; i < kPlacedEntries / 2; i += 4) {
        const u32x4 low{placed(i), placed(i + 1), placed(i + 2), placed(i + 3)};
        const u32x4 high{placed(kPlacedEntries / 2 + i), placed(kPlacedEntries / 2 + i + 1),
                         placed(kPlacedEntries / 2 + i + 2), placed(kPlacedEntries / 2 + i + 3)};
        *placeOf<u32x4>(args.places, event * kPlacedEntries + first + i) = at.half == 0 ? low : high;
      }
    }
  }
  bounds.trap();
}

// 入口の射影 1 つの逆伝播の区画。output [tokens, columns] は射影の出力、gradOutput はその勾配に 1/rms を掛けた物。gradient は、入力の勾配を足す先。
struct TokenGradient {
  TokenPlaces places;
  int tokens, columns;
  Span<const uint16_t> source, output, gradOutput, weight;
  Span<const float> inverseRms, gain, bias;
  Span<float> gradBias;
  Span<uint16_t> gradient;
};

struct TokenGradientArgs {
  TokenGradient sections[kMaxTokenProjections];
  int firstGroup[kMaxTokenProjections];
  int count;
};

// 区画の、トークン token0 から 16 個の逆伝播。lane & 15 がトークン、積の結果の要素が続きの 8 成分になる。正規化の逆伝播の、行の和 Σ_h dn·n は、射影の
// 勾配と、バイアスを除いた出力の積の和に等しい。Biased なら射影にバイアスがあり、Summed なら勾配の和を gradBias に足す。
template <int Steps, bool Biased, bool Summed>
__device__ __forceinline__ void addTokenGradient(const TokenGradient& section, int token0, TurnedRows<kTurned>& turned,
                                                 const TileThread& at, Bounds& bounds) {
  constexpr int kWidth = Steps * kMatrixTile, kOctets = 2 * Steps;
  const int last = section.tokens - 1 - token0;
  const PlacedTokens placed(section.places, token0);
  const auto place = [&](int token) { return placed(min(token, last)) * kHidden; };
  const float inverse =
      section.inverseRms.data[bounds.index(token0 + min(at.column, last), 1, section.inverseRms.limit)];
  u32x4 left[kOctets], raised[kOctets];
  turnRows<2 * kOctets>(
      turned, at,
      [&](int token, int octet) {
        const uint32_t from = static_cast<uint32_t>(token0 + min(token, last)) * kWidth + 8 * (octet % kOctets);
        return loadResult(octet < kOctets ? section.gradOutput : section.output, from, bounds);
      },
      [&](int, int) {
#pragma unroll
        for (int i = 0; i < kOctets; ++i) {
          left[i] = loadVector(turned.at(at.column, i));
          raised[i] = loadVector(turned.at(at.column, kOctets + i));
        }
      });
  float mean = 0.0f;
#pragma unroll
  for (int i = 0; i < kOctets; ++i) {
#pragma unroll
    for (int w = 0; w < 4; ++w) mean = dotPair(asPair(left[i][w]), asPair(raised[i][w]), mean);
  }
  if constexpr (Biased || Summed) {
    const float rms = at.column <= last ? fastReciprocal(inverse) : 0.0f;
#pragma unroll
    for (int step = 0; step < Steps; ++step) {
      float values[16];
      unpack8(left[2 * step], *reinterpret_cast<float (*)[8]>(&values[0]));
      unpack8(left[2 * step + 1], *reinterpret_cast<float (*)[8]>(&values[8]));
#pragma unroll
      for (int o = 0; o < 16; ++o) {
        const size_t output = step * kMatrixTile + o;
        if (Biased && output < section.bias.limit) mean -= values[o] * section.bias.data[output];
        values[o] = at.half == 0 ? values[o] * rms : 0.0f;
      }
      if constexpr (Summed) {
        // 上と下の半分の lane は同じトークンの同じ値を持つので、下の半分だけを足す。
        const float sum = sumColumns(values, at.lane);
        const int output = step * kMatrixTile + at.column;
        if (at.half == 0 && static_cast<size_t>(output) < section.gradBias.limit) {
          addGlobal(section.gradBias.data + output, sum);
        }
      }
    }
  }
  const float scale = mean * inverse / static_cast<float>(kHidden);
  Bf16Fragment gradient[Steps];
#pragma unroll
  for (int step = 0; step < Steps; ++step) {
    gradient[step] = rowFragment<Bf16Fragment>(left[2 * step], left[2 * step + 1]);
  }
  addInputGradient(
      gradient, tile::fragmentWeights(section.weight, kWidth, weightLine(at.column)), section.gain, scale,
      section.source, section.gradient, place, [&](int token) { return token <= last; }, turned, at, bounds);
}

// 正規化と射影の逆伝播。
__global__ __launch_bounds__(kWave) void tokenGradientKernel(TokenGradientArgs args) {
  constexpr int kTileSteps = kTileStride / kMatrixTile, kEventSteps = kEventStride / kMatrixTile;
  constexpr int kCellSteps = kCellStride / kMatrixTile;
  __shared__ TurnedRows<kTurned> turned;
  const TileThread at(threadIdx.x);
  const int index = sectionOf(args.firstGroup, args.count);
  const TokenGradient& section = args.sections[index];
  const int token0 = (blockIdx.x - args.firstGroup[index]) * kMatrixTile;
  Bounds bounds;
  if (section.columns == kTileStride) {
    addTokenGradient<kTileSteps, false, false>(section, token0, turned, at, bounds);
  } else if (section.columns == kEventStride) {
    addTokenGradient<kEventSteps, true, true>(section, token0, turned, at, bounds);
  } else if (section.gradBias.data == nullptr) {
    addTokenGradient<kCellSteps, false, false>(section, token0, turned, at, bounds);
  } else {
    addTokenGradient<kCellSteps, false, true>(section, token0, turned, at, bounds);
  }
  bounds.trap();
}

struct NearWeightArgs {
  const float* events;  // [kPlacedColumns, kEventCell]
  const float* tiles;   // [kRiverNearRows, kRiverNearColumns]
  BoardNeighbors neighbors;
  float *gradient, *center;
  float share;  // 入力の平均を取る時の、1 つの行の重み
};

// 近くの牌の射影の重みに、分けて求めた勾配を、重みの並びに合わせて足す。スレッドは、重みの列を 1 つ受け持つ。
__global__ __launch_bounds__(tile::kThreads) void nearWeightKernel(NearWeightArgs args) {
  const int input = blockIdx.x * tile::kThreads + threadIdx.x;
  if (input >= kNearInputs) return;
  const int place = input / kGroupCell, column = input - place * kGroupCell, group = groupAt(place);
  const int target = group * kGroupCell + column;
  const bool tiles = column >= kEventCell;
  const float* const from = args.tiles + group * kTileStride + (column - kEventCell);
  const auto eventAt = [&](int entry, int output) {
    return args.events[static_cast<size_t>(entry * kRiverCell + output) * kEventCell + column];
  };
#pragma unroll 4
  for (int output = 0; output < kRiverCell; ++output) {
    float value;
    if (tiles) {
      value = from[output * kRiverNearColumns];
    } else if (place == kPairPlace) {
      value = (eventAt(place, output) + eventAt(kNearGroups, output)) * inverseSqrt(2.0f);
      if constexpr (!kFullSuits) value += eventAt(kSingleEntry, output);
    } else {
      value = eventAt(place < kNearGroups ? place : place + 1, output);
    }
    addGlobal(args.gradient + output * kNearInputs + target, value);
  }
  if (args.center == nullptr) return;
  float total = 0.0f;
  if (tiles) {
    total = from[kRiverCell * kRiverNearColumns];
  } else {
    // 牌の種類ごとの値の和に、その牌を和に含む牌の数の、平方根を掛ける。
#pragma unroll 1
    for (int kind = 0; kind < kTileKinds; ++kind) {
      const uint64_t keys = args.neighbors.sets[args.neighbors.mirrored[kindTile(kind) * kTileGroups + group]];
      total += args.events[(kMarkEntry * kRiverCell + kind) * kEventCell + column] *
               sqrtf(static_cast<float>(__popcll(static_cast<unsigned long long>(keys))));
    }
  }
  addGlobal(args.center + target, total * args.share);
}

// イベントごとに、places が指す、盤の値の勾配の行を続けて並べた [イベント, kPlacedColumns]。
struct PlacedRows {
  static constexpr int kRun = 8;
  static constexpr int width = kPlacedColumns;
  Span<const uint16_t> array;
  const uint32_t* places;

  __device__ __forceinline__ size_t at(int token, int column) const {
    const int entry = column / kRiverCell;
    return static_cast<size_t>(places[static_cast<size_t>(token) * kPlacedEntries + entry]) * kRiverCell + column -
           entry * kRiverCell;
  }
};

// 牌ごとに、組の順の集合の、牌の分の和を続けて並べた [行·kTiles, kRiverNearColumns]。
struct RiverTileRows {
  static constexpr int kRun = kTileStride;
  static constexpr int width = kRiverNearColumns;
  Span<const uint16_t> array;
  const uint16_t* indices;
  int sets;

  __device__ __forceinline__ size_t at(int token, int column) const {
    const int row = token / kTiles, tile = token - row * kTiles;
    const int set = indices[tile * kTileGroups + column / kTileStride];
    return static_cast<size_t>(row * sets + set) * kTileStride + column % kTileStride;
  }
};

// 入口の射影 1 つ。
struct RiverEntry {
  TokenPlaces places;
  int tokens, columns, outputs;
  const LinearLayer* layer;
  const ParameterArray* norm;
  const float* bias = nullptr;
  float* gradBias = nullptr;
  uint16_t *output = nullptr, *gradient = nullptr;
  float *inverseRms = nullptr, *partial = nullptr;
};

constexpr int kEntries = 4;
static_assert(kTileCell + 2 * kRiverCell + kEventCell == kRiverEntryOutputs);

// 入口の射影を、牌・相手の席・局・イベントの中身の順に並べる。局の射影の勾配の和は、盤のバイアスの勾配にもなる。
void arrange(const TrunkShape& s, const RiverParameters& p, const RiverValues& v, const RiverGradients& g,
             RiverEntry (&entries)[kEntries]) {
  const RiverCounts n(s);
  const int tiles = static_cast<int>(n.tiles), seats = static_cast<int>(n.seats), fixed = s.fixed;
  const RiverEntry all[kEntries] = {
      {{kTiles, kLeadingTokens, fixed}, tiles, kTileStride, kTileCell, &p.shared, &p.tileNorm},
      {{kOpponents, kFirstRiver, fixed}, seats, kCellStride, kRiverCell, &p.seat, &p.seatNorm},
      {{1, 0, fixed}, s.rows, kCellStride, kRiverCell, &p.round, &p.roundNorm, nullptr, p.near.gradBias},
      {{0, 0, 0}, s.contents, kEventStride, kEventCell, &p.entry, &p.eventNorm, p.entry.bias, p.entry.gradBias}};
  uint16_t* const outputs[kEntries] = {v.shared, v.seats, v.rounds, v.units};
  uint16_t* const gradients[kEntries] = {g.shared, g.seats, g.rounds, g.units};
  float *inverse = v.inverseRms, *partial = g.partials;
  for (int i = 0; i < kEntries; ++i) {
    RiverEntry& e = entries[i];
    e = all[i];
    e.output = outputs[i];
    e.gradient = gradients[i];
    e.inverseRms = inverse;
    e.partial = partial;
    inverse += e.tokens;
    partial += e.outputs * kHidden;
  }
}

// rows トークンずつ受け持つ、区画の始めのワークグループの番号を並べる。返り値は、ワークグループの数。
template <class Section>
int arrangeGroups(const Section* sections, int count, int rows, int (&firstGroup)[kMaxTokenProjections]) {
  int groups = 0;
  for (int i = 0; i < count; ++i) {
    firstGroup[i] = groups;
    groups += blocks(sections[i].tokens, rows);
  }
  return groups;
}

template <int Steps, bool Normed, bool Added>
void launchProjections(const TokenProjection* projections, int count, float epsilon, gpu::Stream stream) {
  if (count <= 0 || count > kMaxTokenProjections) throw std::invalid_argument("invalid number of token projections");
  ProjectTokensArgs args{};
  for (int i = 0; i < count; ++i) {
    args.sections[i] = projections[i];
    if (projections[i].columns % kMatrixTile != 0) {
      throw std::invalid_argument("invalid width of a token projection " + std::to_string(projections[i].columns));
    }
  }
  args.count = count;
  args.epsilon = epsilon;
  const int groups = arrangeGroups(projections, count, kMatrixTile, args.firstGroup);
  projectTokensKernel<Steps, Normed, Added><<<dim3(groups), dim3(kWave), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

// 入口の射影の、重みの勾配の元の和（NormedGradient）。
template <int Outputs, class Input>
void entryGradient(const RiverEntry& e, const Input& input, gpu::Stream stream) {
  LinearGradientArgs<MarginRows, Input> args{};
  args.shape = {e.tokens, e.outputs, kHidden, 0};
  args.gradient = {{e.gradient, static_cast<size_t>(e.tokens) * e.columns + kGradientTile}, e.columns};
  args.input = input;
  args.weight = {e.partial, static_cast<size_t>(e.outputs) * kHidden};
  launchLinearGradient<Outputs, 256, false>(args, stream);
}

void check(const TrunkShape& s) {
  if (s.rows <= 0 || s.events < 0 || s.fixed != kFixed || s.sets != kBoardSetCount || s.river != kRiverWidth) {
    throw std::invalid_argument("invalid river board of " + std::to_string(s.rows) + " x " + std::to_string(s.fixed) +
                                " tokens and " + std::to_string(s.sets) + " sets");
  }
}

}  // namespace

void projectTokens(const TokenProjection* projections, int count, gpu::Stream stream) {
  launchProjections<kHidden / kMatrixTile, false, false>(projections, count, 0.0f, stream);
}

void riverForward(const TrunkShape& s, float epsilon, const RiverParameters& p, const TrunkInputs& inputs,
                  const uint32_t* notes, const uint16_t* events, const RiverValues& v, uint16_t* output,
                  gpu::Stream stream) {
  check(s);
  const RiverCounts n(s);
  RiverEntry entries[kEntries];
  arrange(s, p, v, {}, entries);
  TokenProjection projections[kEntries]{};
  for (int i = 0; i < kEntries; ++i) {
    const RiverEntry& e = entries[i];
    const size_t tokens = e.tokens, padded = blocks(e.outputs, kMatrixTile) * kMatrixTile;
    TokenProjection& t = projections[i];
    t.places = e.places;
    t.tokens = e.tokens;
    t.columns = e.columns;
    t.source = e.places.perRow == 0 ? Span<const uint16_t>{events, n.contents * kHidden}
                                    : Span<const uint16_t>{v.embedded, n.fixed * kHidden};
    t.weight = {e.layer->weight, padded * kHidden};
    t.gain = {e.norm->value, kHidden};
    t.bias = {e.bias, e.bias == nullptr ? 0 : static_cast<size_t>(e.outputs)};
    t.output = {e.output, tokens * e.columns};
    t.inverseRms = {e.inverseRms, tokens};
  }
  launchProjections<kHidden / kMatrixTile, true, false>(projections, kEntries, epsilon, stream);

  // 近くの牌の射影の写しは、イベントの分の後に、牌の分が続く。
  constexpr size_t kEventWeights = static_cast<size_t>(kCellTiles) * EventSteps::kAll * tile::kFragmentElements;
  constexpr size_t kTileWeights = static_cast<size_t>(kCellTiles) * TileSteps::kAll * tile::kFragmentElements;
  riverBoardKernel<<<dim3(s.rows), dim3(kForwardThreads), 0, stream>>>({s,
                                                                        inputs.rows,
                                                                        inputs.groups,
                                                                        inputs.neighbors,
                                                                        notes,
                                                                        v.units,
                                                                        v.shared,
                                                                        v.seats,
                                                                        v.rounds,
                                                                        {p.near.weight, kEventWeights},
                                                                        {p.near.weight + kEventWeights, kTileWeights},
                                                                        p.near.bias,
                                                                        inputs.river.values,
                                                                        v.slopes,
                                                                        v.sums,
                                                                        v.totals});
  PRISM_GPU(gpu::lastError());

  // 出口の射影。
  TokenProjection outputs[2]{};
  const size_t leading = n.rows * kLeadingTokens;
  outputs[0].places = {kTiles, kLeadingTokens, s.fixed};
  outputs[0].tokens = static_cast<int>(n.tiles);
  outputs[0].source = {inputs.river.values, n.tiles * kRiverRow};
  outputs[0].weight = {p.tileOutput.weight, static_cast<size_t>(kHidden) * kTileOutputWidth};
  outputs[1].places = {kLeadingTokens, 0, s.fixed};
  outputs[1].tokens = static_cast<int>(leading);
  outputs[1].source = {v.totals, leading * kCellStride};
  outputs[1].weight = {p.seatOutput.weight, static_cast<size_t>(kHidden) * kCellStride};
  for (TokenProjection& t : outputs) {
    t.columns = kHidden;
    t.base = {v.embedded, n.fixed * kHidden};
    t.output = {output, n.fixed * kHidden};
  }
  launchProjections<kTileOutputWidth / kMatrixTile, false, true>(&outputs[0], 1, 0.0f, stream);
  launchProjections<kCellStride / kMatrixTile, false, true>(&outputs[1], 1, 0.0f, stream);
}

void riverBackward(const TrunkShape& s, const RiverParameters& p, const TrunkInputs& inputs, const uint32_t* notes,
                   const uint16_t* events, const RiverValues& v, const RiverGradients& g, uint16_t* gradFixed,
                   uint16_t* gradEvents, std::vector<NormedGradient>& normed, gpu::Stream stream) {
  check(s);
  const RiverCounts n(s);
  const int tiles = static_cast<int>(n.tiles), leading = s.rows * kLeadingTokens;
  const Span<const uint16_t> fixed{gradFixed, n.fixed * kHidden};

  // 出口の射影。足した先の勾配は、このあと段の前の物に書き換える。
  LinearGradientArgs<TileRows, DenseRows> tileOutput{};
  tileOutput.shape = {tiles, kHidden, kOpponents * kRiverCell, 0};
  tileOutput.gradient = {fixed, s.fixed, kLeadingTokens, kHidden};
  tileOutput.input = {{inputs.river.values, n.tiles * kRiverRow}, kRiverRow};
  tileOutput.weight = {p.tileOutput.gradWeight, static_cast<size_t>(kHidden) * kOpponents * kRiverCell};
  launchLinearGradient<256, 128, false>(tileOutput, stream);
  LinearGradientArgs<FixedRows, MarginRows> seatOutput{};
  seatOutput.shape = {leading, kHidden, kRiverCell, 0};
  seatOutput.gradient = {fixed, s.fixed, 0, kLeadingTokens, kHidden};
  seatOutput.input = {{v.totals, static_cast<size_t>(leading) * kCellStride + kGradientTile}, kCellStride};
  seatOutput.weight = {p.seatOutput.gradWeight, static_cast<size_t>(kHidden) * kRiverCell};
  launchLinearGradient<256, 64, false>(seatOutput, stream);
  TokenProjection outputs[2]{};
  outputs[0].places = {kTiles, kLeadingTokens, s.fixed};
  outputs[0].tokens = tiles;
  outputs[0].columns = kRiverRow;
  outputs[0].weight = {p.tileOutput.turned, static_cast<size_t>(kTileOutputWidth) * kHidden};
  outputs[0].output = {g.tiles, n.tiles * kRiverRow};
  outputs[1].places = {kLeadingTokens, 0, s.fixed};
  outputs[1].tokens = leading;
  outputs[1].columns = kCellStride;
  outputs[1].weight = {p.seatOutput.turned, static_cast<size_t>(kCellStride) * kHidden};
  outputs[1].output = {g.totals, static_cast<size_t>(leading) * kCellStride};
  for (TokenProjection& output : outputs) output.source = fixed;
  projectTokens(outputs, 2, stream);

  RiverEntry entries[kEntries];
  arrange(s, p, v, g, entries);
  const RiverEntry &tile = entries[0], &seat = entries[1], &round = entries[2], &event = entries[3];
  constexpr size_t kEventWeights = static_cast<size_t>(kEventTiles) * CellSteps::kAll * tile::kFragmentElements;
  constexpr size_t kTileWeights = static_cast<size_t>(CellSteps::kAll) * tile::kFragmentElements;
  RiverGradientArgs board{};
  board.shape = s;
  board.rows = inputs.rows;
  board.groups = inputs.groups;
  board.neighbors = inputs.neighbors;
  board.notes = notes;
  board.units = v.units;
  board.slopes = v.slopes;
  board.events = {p.near.turned, kEventWeights};
  board.tiles = {p.near.turned + kEventWeights, kTileWeights};
  board.tileRms = tile.inverseRms;
  board.seatRms = seat.inverseRms;
  board.roundRms = round.inverseRms;
  board.eventRms = event.inverseRms;
  board.gradTiles = g.tiles;
  board.gradTotals = g.totals;
  board.gradCells = inputs.river.gradient;
  board.cells = g.cells;
  board.joint = g.joint;
  board.gradUnits = g.units;
  board.gradShared = g.shared;
  board.gradSeats = g.seats;
  board.gradRounds = g.rounds;
  board.activated = g.activated;
  board.places = g.places;
  riverBoardGradientKernel<<<dim3(s.rows), dim3(kBackwardThreads), 0, stream>>>(board);
  PRISM_GPU(gpu::lastError());
  addRepeatedRows(s, inputs.groups, kEventStride, g.units, stream);

  // 重みの勾配。
  PRISM_GPU(gpu::clear(g.partials, 0, kRiverPartials * sizeof(float), stream));
  float* const nearEvents = g.partials + static_cast<size_t>(kRiverEntryOutputs) * kHidden;
  float* const nearTiles = nearEvents + static_cast<size_t>(kPlacedColumns) * kEventCell;
  const Span<const uint16_t> embedded{v.embedded, n.fixed * kHidden};
  if (s.events > 0) {
    LinearGradientArgs<PlacedRows, MarginRows> args{};
    args.shape = {s.events, kPlacedColumns, kEventCell, 0};
    args.gradient = {{g.cells, n.places * kRiverCell}, g.places};
    args.input = {{g.activated, n.events * kEventStride + kGradientTile}, kEventStride};
    args.weight = {nearEvents, static_cast<size_t>(kPlacedColumns) * kEventCell};
    launchLinearGradient<256, 32, false>(args, stream);
    entryGradient<32>(event, DenseRows{{events, n.contents * kHidden}, kHidden}, stream);
  }
  LinearGradientArgs<MarginRows, RiverTileRows> shared{};
  shared.shape = {tiles, kRiverNearRows, kRiverNearColumns, 0};
  shared.gradient = {{g.joint, n.tiles * kCellStride + kGradientTile}, kCellStride};
  shared.input = {{v.sums, n.sums}, inputs.neighbors.indices, s.sets};
  shared.weight = {nearTiles, static_cast<size_t>(kRiverNearRows) * kRiverNearColumns};
  launchLinearGradient<64, 256, false>(shared, stream);
  entryGradient<32>(tile, TileRows{embedded, s.fixed, kLeadingTokens, kHidden}, stream);
  entryGradient<64>(seat, FixedRows{embedded, s.fixed, kFirstRiver, kOpponents, kHidden}, stream);
  entryGradient<64>(round, FixedRows{embedded, s.fixed, 0, 1, kHidden}, stream);
  for (const RiverEntry& e : entries) {
    normed.push_back({e.partial, e.layer->weight, e.norm->value, e.layer->gradWeight, e.norm->gradient, 0, e.outputs});
  }
  NearWeightArgs weights{};
  weights.events = nearEvents;
  weights.tiles = nearTiles;
  weights.neighbors = inputs.neighbors;
  weights.gradient = p.near.gradWeight;
  weights.center = p.near.center;
  weights.share = 1.0f / static_cast<float>(tiles * kOpponents);
  nearWeightKernel<<<dim3(blocks(kNearInputs, tile::kThreads)), dim3(tile::kThreads), 0, stream>>>(weights);
  PRISM_GPU(gpu::lastError());

  // 入力の勾配。
  TokenGradientArgs args{};
  args.count = kEntries;
  for (int i = 0; i < kEntries; ++i) {
    const RiverEntry& e = entries[i];
    const size_t tokens = e.tokens, columns = e.columns, outputs = e.outputs;
    const bool loose = e.places.perRow == 0;
    TokenGradient& t = args.sections[i];
    t.places = e.places;
    t.tokens = e.tokens;
    t.columns = e.columns;
    t.source = loose ? Span<const uint16_t>{events, n.contents * kHidden} : embedded;
    t.output = {e.output, tokens * columns};
    t.gradOutput = {e.gradient, tokens * columns};
    t.weight = {e.layer->turned, kHidden * columns};
    t.inverseRms = {e.inverseRms, tokens};
    t.gain = {e.norm->value, kHidden};
    t.bias = {e.bias, e.bias == nullptr ? 0 : outputs};
    t.gradBias = {e.gradBias, e.gradBias == nullptr ? 0 : outputs};
    t.gradient =
        loose ? Span<uint16_t>{gradEvents, n.contents * kHidden} : Span<uint16_t>{gradFixed, n.fixed * kHidden};
  }
  const int groups = arrangeGroups(args.sections, kEntries, kMatrixTile, args.firstGroup);
  tokenGradientKernel<<<dim3(groups), dim3(kWave), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
