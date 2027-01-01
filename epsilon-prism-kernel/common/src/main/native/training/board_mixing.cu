#include <stdexcept>
#include <type_traits>

#include "training/board_sets.h"
#include "training/gradient_tiles.h"
#include "inference/transition/board_facts.h"
#include "training/tile_products.h"

namespace prism::PRISM_RULE::training {
namespace {

// 盤の段の順伝播と逆伝播（入出力は BF16、統計・ゲイン・積の累積は FP32、⌊·⌉ は BF16 への 1 回の丸め）。牌 t の表現 x と、組 g の牌の集合 G_g(t) について
//
//   r = 1/rms(x)、u = [生の値 | ⌊⌊x·r·gain⌉·downᵀ⌉]、s[G] = ⌊Σ_{k ∈ G} u_k⌉
//   h = ⌊relu(Σ_g s[G_g(t)]·mix_gᵀ)⌉、y = ⌊x + ⌊h·upᵀ⌉⌉
//
// ワークグループは kBoardRows 行を受け持ち、ウェーブは、その色の牌か字牌を 16 枚ずつ、lane ごとに 1 枚の行をレジスタに持つ。和は、異なる集合ごとに
// 1 度だけ求めて共有メモリに置き、牌と組は集合の番号で引く。家族（色・風牌・三元牌）の組の集合は、同じ家族のどの牌でも同じなので、その積も家族ごとに
// 1 度だけ計算する。
//
// 組は、左右を入れ替えると「その牌を和に含む牌」の組になるので、逆伝播の u の勾配も、h の勾配の集合ごとの和と、転置した mix の積になる。逆伝播は、u の
// 勾配に r を掛けた物 d を作る。down の重みの勾配は gain·Σ_t d·x に、正規化の逆伝播の行の和は Σ d·u に等しいので、正規化した行は残さない。
constexpr int kBoardRows = 4;  // ワークグループが受け持つ行の数
constexpr int kHonorTiles = kTiles - kSuited;
constexpr int kSuitWaves = (kBoardRows * kSuited + kMatrixTile - 1) / kMatrixTile;  // 色の牌を受け持つウェーブの数
constexpr int kBoardWaves = kSuitWaves + (kBoardRows * kHonorTiles + kMatrixTile - 1) / kMatrixTile;
constexpr int kBoardThreads = kBoardWaves * kWave;
constexpr int kBoardVectors = kHidden / 8;        // 牌 1 枚の 16 バイトの組の数
constexpr int kBoardStride = kBoardChannels + 8;  // 行の間の bank の衝突を避ける
constexpr int kChannelOctets = kBoardChannels / 8;
constexpr int kBoardMixed = kTileGroups * kBoardChannels;
// 射影の入力と、和を取る成分の、16 成分ずつのステップの数。後ろの物は、和を取る成分を出力にする射影の、列のタイルの数でもある。
constexpr int kWidthSteps = kHidden / kMatrixTile, kChannelSteps = kBoardChannels / kMatrixTile;
constexpr int kNearSteps = kNearGroups * kChannelSteps;
constexpr int kPairGroup = kOtherSuits;
static_assert(kHidden / 8 == kWave, "a wave must hold one token");

struct BoardForwardArgs {
  BoardShape shape;
  BoardColumns columns;
  BoardNeighbors neighbors;
  BoardForward arrays;
  Span<const uint16_t> input, down, mix, up;
  Span<const float> gain;
};

struct BoardBackwardArgs {
  BoardShape shape;
  BoardNeighbors neighbors;
  BoardBackward arrays;
  Span<const uint16_t> down, mix, up;
  Span<const float> gain;
};

// 牌 1 枚ずつの値と、集合ごとの和を置く。その積が終わるまでは、家族ごとの積 offsets と、ウェーブごとに並びを入れ替える行 lines は使えない。
union alignas(16) BoardShared {
  uint16_t sums[kBoardRows][kBoardSets][kBoardStride];
  struct {
    float offsets[kBoardRows][kFamilies][kBoardStride];
    TurnedRows<kTurned> lines[kBoardWaves];
  };
};
static_assert(sizeof(BoardShared) <= device::kStaticSharedBytes, "the rows exceed the static shared memory");

// 牌の場所。
struct BoardPlace {
  int local, row, tile;  // local は、ワークグループの中の行の番号
  bool inGroup;          // 共有メモリに行を持つ（局面のない行も含む）
  bool inside;           // 出力に書く局面がある

  // 全部の行を通した、牌の番号。
  __device__ __forceinline__ uint32_t token() const { return static_cast<uint32_t>(row * kTiles + tile); }
  // 固定トークンの配列の、牌の行の始め。
  __device__ __forceinline__ uint32_t line(const BoardShape& shape) const {
    return static_cast<uint32_t>(row * shape.fixed + shape.first + tile) * kHidden;
  }
};

// ウェーブが受け持つ 16 枚の牌。始めの kSuitWaves 個のウェーブが色の牌を、残りが字牌を、行の順に 16 枚ずつ分け合う。余った所は、ほかの所と同じ牌に
// なる。
struct BoardTokens {
  bool suited;
  int start, size, first, rows;  // 始めの牌の番号と、行ごとの牌の数と、ワークグループの始めの行と、全部の行の数
  uint32_t reciprocal;           // size の逆数の 65536 倍

  __device__ __forceinline__ BoardTokens(int wave, int firstRow, int allRows)
      : suited(wave < kSuitWaves),
        start((suited ? wave : wave - kSuitWaves) * kMatrixTile),
        size(suited ? kSuited : kHonorTiles),
        first(firstRow),
        rows(allRows),
        reciprocal(suited ? 65536u / kSuited + 1u : 65536u / kHonorTiles + 1u) {}

  __device__ __forceinline__ BoardPlace operator()(int column) const {
    const int number = start + column;
    const int line = static_cast<int>(static_cast<uint32_t>(number) * reciprocal >> 16);
    BoardPlace place;
    place.local = min(line, kBoardRows - 1);
    place.row = min(first + place.local, rows - 1);
    place.tile = number - line * size + (suited ? 0 : kSuited);
    place.inGroup = line < kBoardRows;
    place.inside = place.inGroup && first + line < rows;
    return place;
  }
};

// スレッドが和を受け持つ、2 枚以上の集合の番号。どのスレッドも、行 1 つの、続きの数字 1 つの 8 成分を、始めの kBoardRows 個のウェーブは、行 1 つの家族の
// 8 成分も受け持つ。
struct BoardUnions {
  int octet, local, rank;
  int pairs[kSuits];     // 色ごとの、ほかの 2 色の数字 rank の牌
  int part;              // 色か、字牌（kSuits）
  int early, late, all;  // 色の全部か風牌、三元牌、全部の牌

  __device__ __forceinline__ BoardUnions(const uint16_t* indices, const TileThread& at)
      : octet(at.tid % kChannelOctets),
        local(at.tid / (kTripleRanks * kChannelOctets)),
        rank(at.tid / kChannelOctets % kTripleRanks * (kFullSuits ? 1 : kRanks - 1)),
        part(at.lane / kChannelOctets),
        early(familySet(indices, part)),
        late(familySet(indices, kFamilies - 1)),
        all(familySet(indices, kFamilies)) {
    static_assert(kBoardRows * kTripleRanks * kChannelOctets <= kBoardThreads && kBoardRows <= kBoardWaves);
    static_assert((kSuits + 1) * kChannelOctets == kWave && kFamilies == kSuits + 2);
#pragma unroll
    for (int suit = 0; suit < kSuits; ++suit) {
      const int token = kFullSuits ? rank + suit * kRanks : suitedToken(suit, rank);
      pairs[suit] = indices[token * kTileGroups + kPairGroup];
    }
  }
};

// 2 枚以上の集合の和を、牌 1 枚ずつの値から作って共有メモリに置く。
__device__ __forceinline__ void shareUnions(BoardShared& shared, const BoardUnions& unions, const TileThread& at) {
  const auto keep = [&](int local, int set, const float (&sum)[8]) {
    storeVector(&shared.sums[local][set][8 * unions.octet], RoundedVector(sum));
  };
  // 他の 2 色を足すのは、3 色がそろう数字だけ。1 枚の組は既に書いてある。
  if (kFullSuits || unions.local < kBoardRows) {
    float own[kSuits][8];
#pragma unroll
    for (int suit = 0; suit < kSuits; ++suit) {
      const int set = kFullSuits ? 1 + unions.rank + suit * kRanks : 1 + suitedToken(suit, unions.rank);
      unpack8(loadVector(&shared.sums[unions.local][set][8 * unions.octet]), own[suit]);
    }
#pragma unroll
    for (int suit = 0; suit < kSuits; ++suit) {
      float sum[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) sum[v] = own[suit == 0 ? 1 : 0][v] + own[suit == 2 ? 1 : 2][v];
      keep(unions.local, unions.pairs[suit], sum);
    }
  }
  if (at.wave >= kBoardRows) return;
  // 字牌は、始めの kWinds 枚が風牌、残りが三元牌。足りない牌の代わりに、0 の集合を足す。
  const int start = kFullSuits ? unions.part * kRanks : familyStart(unions.part);
  float early[8] = {}, late[8] = {};
#pragma unroll
  for (int i = 0; i < kRanks; ++i) {
    float values[8];
    const bool present = start + i < kTiles && (kFullSuits || unions.part != 0 || i < kTripleRanks);
    const int set = present ? 1 + start + i : 0;
    unpack8(loadVector(&shared.sums[at.wave][set][8 * unions.octet]), values);
#pragma unroll
    for (int v = 0; v < 8; ++v) (i < kWinds ? early : late)[v] += values[v];
  }
  float total[8];
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    total[v] = early[v] + late[v];
    if (unions.part < kSuits) early[v] = total[v];
    // 8 lane の組 4 つの和。
    total[v] += exchange<8>(total[v]);
    total[v] += swapHalves(total[v]);
  }
  keep(at.wave, unions.early, early);
  if (unions.part == kSuits) keep(at.wave, unions.late, late);
  if (unions.part == 0) keep(at.wave, unions.all, total);
}

// 空の集合の和を 0 にする。
__device__ __forceinline__ void clearEmptySet(BoardShared& shared, int tid) {
  if (tid < kBoardRows * kChannelOctets) {
    storeVector(&shared.sums[tid / kChannelOctets][0][tid % kChannelOctets * 8], u32x4{0u, 0u, 0u, 0u});
  }
}

// 行ごとに、番号が first から続く sets 個の集合の和を、始めの行が target の配列 [行, sets, 64] に書く。rows は、書く行の数。
template <int MaxSets>
__device__ __forceinline__ void storeSums(uint16_t* target, const BoardShared& shared, int first, int sets, int rows,
                                          int tid) {
  constexpr int kPasses = (kBoardRows * MaxSets * kChannelOctets + kBoardThreads - 1) / kBoardThreads;
  const int octet = tid % kChannelOctets;
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int item = (pass * kBoardThreads + tid) / kChannelOctets;
    int local = 0;
#pragma unroll
    for (int row = 1; row < kBoardRows; ++row) local += item >= row * sets;
    const int set = item - local * sets;
    if (set >= sets || local >= rows) break;
    storeVector(target, static_cast<uint32_t>(item * kChannelOctets + octet) * 8,
                loadVector(&shared.sums[local][first + set][8 * octet]));
  }
}

// 牌ごとの、近くの組の集合の和と重みの積を sum に足し、家族の組の分の積は共有メモリに置く。重みは、出力が Tiles 個の列のタイルの、入力が組ごとに並ぶ
// 写し。
template <int Tiles>
__device__ __forceinline__ void mixSums(SumFragment (&sum)[1][Tiles], BoardShared& shared,
                                        const tile::FragmentWeights& weight, const TileGroups& groups,
                                        const uint16_t* indices, const BoardPlace& own, bool suited,
                                        const TileThread& at, Bounds& bounds) {
  // 家族の行: 始めのウェーブは色、次のウェーブは風牌と三元牌の、行と家族の組。
  const bool suits = at.wave == kSuitWaves;
  const int families = suits ? kSuits : kFamilies - kSuits;
  const int line = suits ? at.column / kSuits : at.column / (kFamilies - kSuits);
  const int local = min(line, kBoardRows - 1), family = (suits ? 0 : kSuits) + at.column - line * families;
  const bool joined = !suited && line < kBoardRows;
  SumFragment wide[1][Tiles] = {};
  const auto multiply = [&](SumFragment(&target)[1][Tiles], int place, int row, int set) {
    multiplyValues<1, Tiles, kChannelSteps>(
        target, weight, place * kChannelSteps,
        [&](int, int step) {
          return groupValues<kBoardChannels, 1>(
              step, [&](int, int part) { return loadVector(&shared.sums[row][set][8 * part]); });
        },
        bounds);
  };
  // 近くの組のうち、字牌で空でないのは、始めの、同じ牌の組だけ。
  multiply(sum, 0, own.local, 1 + own.tile);
  if (suited) {
    multiplyValues<1, Tiles, kNearSteps - kChannelSteps>(
        sum, weight, kChannelSteps,
        [&](int, int step) {
          return groupValues<kBoardChannels, kNearGroups - 1>(step, [&](int place, int part) {
            return loadVector(&shared.sums[own.local][groups[groupAt(1 + place)]][8 * part]);
          });
        },
        bounds);
  } else {
    multiply(wide, kNearGroups + (suits ? 0 : 1), local, joined ? familySet(indices, family) : 0);
    multiply(wide, kTileGroups - 1, local, joined ? familySet(indices, kFamilies) : 0);
  }
  // 和は、ほかのウェーブの積が終わるまで残す。
  shareLocalWrites();
#pragma unroll
  for (int j = 0; j < Tiles; ++j) {
    const f32x8 product(wide[0][j]);
    float values[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) values[v] = product[v];
    if (joined) storeRows(&shared.offsets[local][family][j * kMatrixTile + 8 * at.half], values);
  }
}

// 近くの組の積 products と、mixSums が共有メモリに置いた、家族の組の分の積の和。
template <int Tiles>
__device__ __forceinline__ void addOffsets(f32x8 (&sum)[Tiles], const SumFragment (&products)[1][Tiles],
                                           const BoardShared& shared, const BoardPlace& own, const TileThread& at) {
#pragma unroll
  for (int j = 0; j < Tiles; ++j) {
    sum[j] = f32x8(products[0][j]);
    float offset[8];
    loadRows(&shared.offsets[own.local][familyOf(own.tile)][j * kMatrixTile + 8 * at.half], offset);
#pragma unroll
    for (int v = 0; v < 8; ++v) sum[j][v] += offset[v];
  }
}

// lane の牌の 64 成分を置いた turned から、成分 8·skipped からを、牌ごとに並ぶ配列 [牌, 64] に書く。
__device__ __forceinline__ void storeChannels(uint16_t* target, TurnedRows<kTurned>& turned, int skipped,
                                              const BoardTokens& tokens, int lane) {
  __syncwarp();
#pragma unroll
  for (int pass = 0; pass < RowItem<kChannelOctets>::kPasses; ++pass) {
    const RowItem<kChannelOctets> item(pass, lane);
    const u32x4 values = loadVector(turned.at(item.token, item.octet));
    const BoardPlace place = tokens(item.token);
    if (place.inside && item.octet >= skipped) {
      storeVector(target, (place.token() * kChannelOctets + item.octet) * 8, values);
    }
  }
  __syncwarp();
}

// 牌の入力の列から作る、和を取る成分の先頭の値。0 か 1 の成分は flags のビットに、数の成分は numbers に持つ。
struct RawChannels {
  static constexpr int kNumbers = 1, kFirstMeld = BoardFacts::kOwn;  // kNumbers は、数の成分がある 8 成分の番号
  uint32_t flags = 0;
  u32x4 numbers{0u, 0u, 0u, 0u};
  u32x4 facts[3] = {};

  RawChannels() = default;
  __device__ __forceinline__ RawChannels(const BoardColumns& columns, const uint8_t* source)
      : numbers{bf16Round(source[columns.dora] * 0.25f) | static_cast<uint32_t>(bf16Round(source[columns.red])) << 16,
                bf16Round(source[columns.green]), 0u, 0u} {
    const int hand = source[columns.hand], unseen = source[columns.unseen];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      flags |= static_cast<uint32_t>(hand > i) << i | static_cast<uint32_t>(unseen > i) << (4 + i);
    int next = kFirstMeld;
#pragma unroll
    for (int seat = 0; seat < kSeats; ++seat) {
      if (seat >= columns.seats) break;
      const uint32_t melds = source[columns.melds + seat];
      for (int kinds = columns.meldKinds; kinds != 0; kinds &= kinds - 1) {
        flags |= (melds >> (__ffs(kinds) - 1) & 1u) << next++;
      }
    }
  }

  // 成分 8·octet からの 8 個。octet は 4 より小さい。
  __device__ __forceinline__ u32x4 operator[](int octet) const {
    if constexpr (BoardFacts::kHasNuki) {
      return octet < 3 ? facts[octet] : u32x4{};
    } else {
      u32x4 values;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t pair = flags >> (8 * octet + 2 * w);
        values[w] = ((pair & 1u) != 0 ? 0x3f80u : 0u) | ((pair & 2u) != 0 ? 0x3f800000u : 0u);
      }
      return octet == kNumbers ? values | numbers : values;
    }
  }
};

__global__ __launch_bounds__(kBoardThreads) void boardForwardKernel(BoardForwardArgs args) {
  __shared__ BoardShared shared;
  const BoardShape& shape = args.shape;
  const BoardForward& a = args.arrays;
  TileThread at(threadIdx.x);
  const int first = blockIdx.x * kBoardRows, skipped = shape.raw / kMatrixTile;
  const BoardTokens tokens(at.wave, first, shape.rows);
  const BoardPlace own = tokens(at.column);
  TurnedRows<kTurned>& turned = shared.lines[at.wave];
  Bounds bounds;
  RawChannels raw;
  if (skipped > 0) {
    const BoardColumns& c = args.columns;
    if constexpr (BoardFacts::kHasNuki) {
      // 抜きドラは枚数を 4 で割って置く。北のドラも推論と同じ補正をする。
      const BoardFacts facts{{a.categories, static_cast<size_t>(shape.rows) * kTiles * c.width},
                             c.width,
                             {c.hand, c.unseen, c.dora, c.red, c.green, c.melds}};
      facts.read(own.token(), own.tile, bounds, [&](int index, float value) {
        raw.facts[index / 8][index / 2 % 4] |= static_cast<uint32_t>(bf16Round(value)) << (index % 2 * 16);
      });
    } else {
      raw = RawChannels(c, a.categories + own.token() * c.width);
    }
  }

  // 牌のほかのトークンは写す。
  constexpr int kCopied = kLeadingTokens * kBoardVectors;
  constexpr int kPasses = (kBoardRows * kCopied + kBoardThreads - 1) / kBoardThreads;
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int item = pass * kBoardThreads + at.tid, row = first + item / kCopied;
    if (item >= kBoardRows * kCopied || row >= shape.rows) break;
    const uint32_t vector = static_cast<uint32_t>(row * shape.fixed) * kHidden + item % kCopied * 8;
    storeVector(a.output, vector, loadVector(a.input, vector));
  }

  const auto keep = [&](int column, const u32x4& values) {
    if (own.inGroup) storeVector(&shared.sums[own.local][1 + own.tile][column], values);
  };
  {
    u32x4 part[kWidthSteps], line[kBoardVectors];
    turnRows<kBoardVectors>(
        turned, at,
        [&](int token, int octet) { return loadResult(args.input, tokens(token).line(shape) + 8 * octet, bounds); },
        [&](int start, int count) {
#pragma unroll
          for (int i = 0; i < count / 2; ++i) part[start / 2 + i] = loadVector(turned.at(at.column, 2 * i + at.half));
        });
    shareLocalWrites();
    clearEmptySet(shared, at.tid);
    const float inverse = normalizeLine(line, part, args.gain, shape.epsilon, at, bounds);
    if (own.inside && at.half == 0) a.inverseRms[own.token()] = inverse;
    Bf16Fragment values[kWidthSteps];
#pragma unroll
    for (int step = 0; step < kWidthSteps; ++step) {
      values[step] = rowFragment<Bf16Fragment>(line[2 * step], line[2 * step + 1]);
    }
    // 始めの列のタイルが生の値だけなら、積はその次から始まる。
    if (skipped > 0) keep(8 * at.half, raw[at.half]);
    projectLine(
        values, tile::fragmentWeights(args.down, kHidden, weightLine(at.column)), kChannelSteps - skipped, [](int) {},
        [&](int i, const f32x8& product) {
          const int tile = skipped + i;
          const u32x4 packed = RoundedVector(product);
          keep(tile * kMatrixTile + 8 * at.half, tile == 1 ? packed | raw[2 + at.half] : packed);
        },
        bounds);
  }
  const TileGroups groups(args.neighbors.indices, own.tile);
  const BoardUnions unions(args.neighbors.indices, at);
  shareLocalWrites();
  shareUnions(shared, unions, at);
  shareLocalWrites();
  storeSums<kBoardSets>(a.channels + static_cast<size_t>(first) * shape.sets * kBoardChannels, shared, 0, shape.sets,
                        shape.rows - first, at.tid);

  SumFragment products[1][kChannelSteps] = {};
  mixSums(products, shared, tile::fragmentWeights(args.mix, kBoardMixed, weightLine(at.column)), groups,
          args.neighbors.indices, own, tokens.suited, at, bounds);
  shareLocalWrites();
  f32x8 sum[kChannelSteps];
  addOffsets(sum, products, shared, own, at);
  device::recomputeAddress(at.lane);
  Bf16Fragment active[kChannelSteps];
#pragma unroll
  for (int j = 0; j < kChannelSteps; ++j) {
    float values[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) values[v] = fmaxf(0.0f, sum[j][v]);
    const u32x4 packed = RoundedVector(values);
    storeVector(turned.at(at.column, 2 * j + at.half), packed);
    active[j] = joinHalves(packed);
  }
  storeChannels(a.hidden, turned, 0, tokens, at.lane);
  u32x4 old[PartItem::kPasses];
  projectRows(
      active, tile::fragmentWeights(args.up, kBoardChannels, weightLine(at.column)), kWidthSteps, turned, at,
      [&](int pass, const PartItem& item, int column) {
        old[pass] = loadResult(args.input, tokens(item.token).line(shape) + column, bounds);
      },
      [](int, const f32x8& product) -> u32x4 { return RoundedVector(product); },
      [&](int pass, const PartItem& item, int column, const u32x4& change) {
        const BoardPlace place = tokens(item.token);
        if (place.inside) storeVector(a.output, place.line(shape) + column, roundedSum(old[pass], change));
      },
      bounds);
  bounds.trap();
}

// 逆伝播のうち、入力の勾配と、重みの勾配に要る途中の勾配を求める。Learned は、down が作る成分がある、列のタイルの数。
template <int Learned>
__global__ PRISM_BLOCK_BOUNDS(kBoardThreads, 2) void boardBackwardKernel(BoardBackwardArgs args) {
  constexpr int kSkipped = kChannelSteps - Learned;
  __shared__ BoardShared shared;
  const BoardShape& shape = args.shape;
  const BoardBackward& a = args.arrays;
  TileThread at(threadIdx.x);
  const int first = blockIdx.x * kBoardRows;
  const BoardTokens tokens(at.wave, first, shape.rows);
  const BoardPlace own = tokens(at.column);
  TurnedRows<kTurned>& turned = shared.lines[at.wave];
  Bounds bounds;

  // h の勾配。活性化で 0 になった成分には流さない。
  {
    uint32_t open = 0;  // lane の 32 成分の、0 でない物のビット
    turnRows<kChannelOctets>(
        turned, at,
        [&](int token, int octet) {
          return loadVector(a.hidden, (tokens(token).token() * kChannelOctets + octet) * 8);
        },
        [&](int, int count) {
#pragma unroll
          for (int i = 0; i < count / 2; ++i) {
            float gates[8];
            unpack8(loadVector(turned.at(at.column, 2 * i + at.half)), gates);
#pragma unroll
            for (int v = 0; v < 8; ++v) open |= static_cast<uint32_t>(gates[v] != 0.0f) << (8 * i + v);
          }
        });
    opaque(open);
    Bf16Fragment values[kWidthSteps];
    turnRows<kBoardVectors>(
        turned, at, [&](int token, int octet) { return loadVector(a.gradient, tokens(token).line(shape) + 8 * octet); },
        [&](int start, int count) {
#pragma unroll
          for (int i = 0; i < count / 2; ++i) {
            values[start / 2 + i] = rowFragment<Bf16Fragment>(loadVector(turned.at(at.column, 2 * i)),
                                                              loadVector(turned.at(at.column, 2 * i + 1)));
          }
        });
    shareLocalWrites();
    clearEmptySet(shared, at.tid);
    projectLine(
        values, tile::fragmentWeights(args.up, kHidden, weightLine(at.column)), kChannelSteps, [](int) {},
        [&](int tile, const f32x8& product) {
          float kept[8];
#pragma unroll
          for (int v = 0; v < 8; ++v) kept[v] = (open >> (8 * tile + v) & 1u) != 0 ? product[v] : 0.0f;
          if (own.inGroup) {
            const int column = tile * kMatrixTile + 8 * at.half;
            storeVector(&shared.sums[own.local][1 + own.tile][column], RoundedVector(kept));
          }
        },
        bounds);
  }
  const TileGroups groups(args.neighbors.mirrored, own.tile);
  const BoardUnions unions(args.neighbors.mirrored, at);
  shareLocalWrites();
  shareUnions(shared, unions, at);
  shareLocalWrites();
  storeSums<kTiles>(a.gradHidden + static_cast<size_t>(first) * kTiles * kBoardChannels, shared, 1, kTiles,
                    shape.rows - first, at.tid);

  // u の勾配に r を掛けた物。生の値の成分の勾配は 0 にする。
  SumFragment products[1][Learned] = {};
  mixSums(products, shared, tile::fragmentWeights(args.mix, kBoardMixed, weightLine(at.column)), groups,
          args.neighbors.mirrored, own, tokens.suited, at, bounds);
  device::recomputeAddress(at.lane);
  const float inverse = a.inverseRms[own.token()];
  u32x4 channels[Learned];
  turnRows<kChannelOctets>(
      turned, at,
      [&](int token, int octet) {
        const BoardPlace place = tokens(token);
        const uint32_t set = place.row * shape.sets + 1 + place.tile;
        return loadVector(a.channels, (set * kChannelOctets + octet) * 8);
      },
      [&](int, int) {
#pragma unroll
        for (int j = 0; j < Learned; ++j) {
          channels[j] = loadVector(turned.at(at.column, 2 * (kSkipped + j) + at.half));
        }
      });
  shareLocalWrites();
  f32x8 sum[Learned];
  addOffsets(sum, products, shared, own, at);
  Bf16Fragment lowered[Learned];
  float mean = 0.0f;
#pragma unroll
  for (int j = 0; j < Learned; ++j) {
    const int column = (kSkipped + j) * kMatrixTile + 8 * at.half;
    float values[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) values[v] = column + v < shape.raw ? 0.0f : sum[j][v] * inverse;
    const u32x4 packed = RoundedVector(values);
    storeVector(turned.at(at.column, column / 8), packed);
#pragma unroll
    for (int w = 0; w < 4; ++w) mean = dotPair(asPair(packed[w]), asPair(channels[j][w]), mean);
    lowered[j] = joinHalves(packed);
  }
  storeChannels(a.gradLearned, turned, 2 * kSkipped, tokens, at.lane);
  const size_t fixed = static_cast<size_t>(shape.rows) * shape.fixed * kHidden;
  addInputGradient(
      lowered, tile::fragmentWeights(args.down, kBoardChannels, weightLine(at.column)), args.gain,
      (mean + swapHalves(mean)) * inverse / static_cast<float>(kHidden), {a.input, fixed}, {a.gradient, fixed},
      [&](int token) { return tokens(token).line(shape); }, [&](int token) { return tokens(token).inside; }, turned, at,
      bounds);
  bounds.trap();
}

// 集合ごとの和 [rows, sets, 64] から、牌ごとの組の並び [rows·kTiles, 11·64] を読む。
struct GroupedRows {
  static constexpr int kRun = kBoardChannels;
  static constexpr int width = kBoardMixed;
  Span<const uint16_t> array;
  const uint16_t* indices;
  int sets;

  __device__ __forceinline__ size_t at(int token, int column) const {
    const int row = token / kTiles;
    const int tile = token - row * kTiles;
    const int set = indices[tile * kTileGroups + column / kBoardChannels];
    return static_cast<size_t>(row * sets + set) * kBoardChannels + column % kBoardChannels;
  }
};

void checkBoard(const BoardShape& s) {
  if (s.rows <= 0 || s.first != kLeadingTokens || s.first + kTiles != s.fixed || s.raw < 0 ||
      (s.raw > 0 && s.raw != BoardFacts::kCount) || s.sets != kBoardSetCount) {
    throw std::invalid_argument("invalid board shape");
  }
}

// 重みの写しの、始めの列のタイル・ステップ skipped 個を除いた残り。
Span<const uint16_t> weightSpan(const uint16_t* weight, size_t size, int skipped) {
  const size_t first = static_cast<size_t>(skipped) * tile::kFragmentElements;
  return {weight + first, size - first};
}

}  // namespace

void boardForward(const BoardShape& shape, const BoardColumns& columns, const BoardNeighbors& neighbors,
                  const BoardForward& arrays, gpu::Stream stream) {
  checkBoard(shape);
  constexpr size_t kProjected = static_cast<size_t>(kHidden) * kBoardChannels;
  BoardForwardArgs args{};
  args.shape = shape;
  args.columns = columns;
  args.neighbors = neighbors;
  args.arrays = arrays;
  args.input = {arrays.input, static_cast<size_t>(shape.rows) * shape.fixed * kHidden};
  args.down = weightSpan(arrays.down, kProjected, shape.raw / kMatrixTile * kWidthSteps);
  args.mix = {arrays.mix, static_cast<size_t>(kBoardChannels) * kBoardMixed};
  args.up = {arrays.up, kProjected};
  args.gain = {arrays.gain, kHidden};
  boardForwardKernel<<<dim3((shape.rows + kBoardRows - 1) / kBoardRows), dim3(kBoardThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void boardBackward(const BoardShape& shape, const BoardNeighbors& neighbors, const BoardBackward& arrays,
                   gpu::Stream stream) {
  checkBoard(shape);
  const int tokens = shape.rows * kTiles, skipped = shape.raw / kMatrixTile;
  const size_t narrow = static_cast<size_t>(tokens) * kBoardChannels;
  const size_t fixed = static_cast<size_t>(shape.rows) * shape.fixed * kHidden;

  // 出力の勾配は、次のカーネルが入力の勾配に書き換える。
  LinearGradientArgs<TileRows, DenseRows> up{};
  up.shape = {tokens, kHidden, kBoardChannels, 0};
  up.gradient = {{arrays.gradient, fixed}, shape.fixed, shape.first, kHidden};
  up.input = {{arrays.hidden, narrow}, kBoardChannels};
  up.weight = {arrays.gradUp, static_cast<size_t>(kHidden) * kBoardChannels};
  launchLinearGradient<256, 64, false>(up, stream);

  constexpr size_t kProjected = static_cast<size_t>(kHidden) * kBoardChannels;
  BoardBackwardArgs args{};
  args.shape = shape;
  args.neighbors = neighbors;
  args.arrays = arrays;
  args.down = weightSpan(arrays.down, kProjected, skipped);
  args.mix =
      weightSpan(arrays.mix, static_cast<size_t>(kBoardChannels) * kBoardMixed, skipped * kTileGroups * kChannelSteps);
  args.up = {arrays.up, kProjected};
  args.gain = {arrays.gain, kHidden};
  const dim3 groups((shape.rows + kBoardRows - 1) / kBoardRows);
  if (skipped == 0) {
    boardBackwardKernel<kChannelSteps><<<groups, dim3(kBoardThreads), 0, stream>>>(args);
  } else {
    boardBackwardKernel<kChannelSteps - 1><<<groups, dim3(kBoardThreads), 0, stream>>>(args);
  }
  PRISM_GPU(gpu::lastError());

  LinearGradientArgs<DenseRows, GroupedRows> mix{};
  mix.shape = {tokens, kBoardChannels, kBoardMixed, 0};
  mix.gradient = {{arrays.gradHidden, narrow}, kBoardChannels};
  mix.input = {
      {arrays.channels, static_cast<size_t>(shape.rows) * shape.sets * kBoardChannels}, neighbors.indices, shape.sets};
  mix.weight = {arrays.gradMix, static_cast<size_t>(kBoardChannels) * kBoardMixed};
  launchLinearGradient<64, 256, false>(mix, stream);

  const int first = skipped * kMatrixTile;
  LinearGradientArgs<MarginRows, TileRows> down{};
  down.shape = {tokens, kBoardChannels - first, kHidden, 0};
  down.gradient = {{arrays.gradLearned + first, narrow + kGradientTile - first}, kBoardChannels};
  down.input = {{arrays.input, fixed}, shape.fixed, shape.first, kHidden};
  down.weight = {arrays.partial + first * kHidden, static_cast<size_t>(kBoardChannels - first) * kHidden};
  launchLinearGradient<64, 256, false>(down, stream);
}

}  // namespace prism::PRISM_RULE::training
