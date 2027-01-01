#pragma once

#include <vector>

#include "inference/transition/river_layout.h"
#include "training/board_sets.h"
#include "training/trunk.h"
#include "training/transition_layer.h"
#include "training/table_attention.h"
#include "training/layer_launch.h"

namespace prism::PRISM_RULE::training {

// 配列での、イベントの分・牌の分・マスの値の幅。
constexpr int kRiverEventStride = 32, kRiverTileStride = 16, kRiverCellStride = 48;
// 活性化の前の盤の値の勾配の、相手ごとの行の数: 0 の行、牌、家族ごとの和、全部の牌の和。和は 1/√枚数 を掛けた物。
constexpr int kFirstFamily = 1 + kTiles;
constexpr int kRiverPlaces = kFirstFamily + kFamilies + 1;
// 近くの牌の射影の勾配の、イベントの分で、イベント 1 つが読む行の番号: 2 枚までの組が 1 つずつ（kPairPlace 番目は、2 枚の集合の 1 枚目）、
// 2 枚の集合の 2 枚目、家族の組、牌の種類の印。使わない番号は、0 の行を指す。
constexpr int kPairPlace = 5;
constexpr int kMarkEntry = kTileGroups + 1;
constexpr int kPlacedEntries = 16;
// 三麻の筒子・索子の 2〜8 では、他色の組は 1 枚。2 枚の組とは倍率が違うので別に足す。
constexpr int kSingleEntry = kMarkEntry + 1;
constexpr int kPlacedColumns = kFullSuits ? 512 : (kSingleEntry + 1) * kRiverCell;
static_assert((kPlacedColumns + kRiverCell - 1) / kRiverCell <= kPlacedEntries);
// 牌の種類: どの組の牌の数も同じになる牌をまとめた物（色の牌の数字と、風牌・三元牌）。印は、種類の番号の列だけが 1 の行で、始めに 0 の行を置く。
constexpr int kOrdinaryKinds = kRanks + kFamilies - kSuits;
constexpr int kTileKinds = kOrdinaryKinds + (kFullSuits ? 0 : kTripleRanks);
constexpr int kRiverMarks = 1 + kTileKinds;
__host__ __device__ constexpr int tileKind(int tile) {
  if constexpr (kFullSuits) return tile < kSuited ? tile % kRanks : kRanks - kSuits + familyOf(tile);
  if (tile < kTripleRanks) return kOrdinaryKinds + tile;
  return tile < kSuited ? faceOf(tile).rank : kRanks - kSuits + familyOf(tile);
}
__host__ __device__ constexpr int kindTile(int kind) {
  if (kind >= kOrdinaryKinds) return kind - kOrdinaryKinds;
  return kind < kRanks ? suitedToken(kFullSuits ? 0 : 1, kind) : familyStart(kind - kRanks + kSuits);
}
constexpr bool validKinds() {
  for (int tile = 0; tile < kTiles; ++tile) {
    const int kind = tileKind(tile);
    if (kind < 0 || kind >= kTileKinds || kindTile(kind) >= kTiles || tileKind(kindTile(kind)) != kind) return false;
  }
  return true;
}
static_assert(validKinds());
static_assert(kMarkEntry * kRiverCell + kTileKinds <= kPlacedColumns);
// 印の始めの行の番号。盤の値の勾配の後に続ける。
__host__ __device__ constexpr int firstMark(int rows) { return rows * kOpponents * kRiverPlaces; }
// 同じく牌の分の形。出力の後に、入力の和の行を 1 つ置く。
constexpr int kRiverNearRows = kRiverCell + 1;
constexpr int kRiverNearColumns = kTileGroups * kRiverTileStride;
// 入口の射影の出力の数の合計と、重みの勾配を分けて求める置き場の要素の数。
constexpr int kRiverEntryOutputs = kRiverTile + 2 * kRiverCell + kRiverEvent;
constexpr size_t kRiverPartials = static_cast<size_t>(kRiverEntryOutputs) * kHidden +
                                  static_cast<size_t>(kPlacedColumns) * kRiverEvent +
                                  static_cast<size_t>(kRiverNearRows) * kRiverNearColumns;
// 行の終わりより後も続けて読む配列の、終わりの余白。
constexpr int kRiverMargin = 64;

// 固定のトークンの、行ごとに first 番目から続く perRow 個の並び。perRow が 0 なら、続けて並ぶトークン（イベント）。
struct TokenPlaces {
  int perRow, first, fixed;

  __host__ __device__ __forceinline__ size_t operator()(int token) const {
    if (perRow == 0) return static_cast<size_t>(token);
    const int row = token / perRow;
    return static_cast<size_t>(row) * fixed + first + (token - row * perRow);
  }
};

// トークンの行の射影の区画。output [tokens, columns] の columns は 16 の倍数で、余白の列は読まない。入力は、source の places の行
// （幅 256）。正規化してから射影するなら、gain と、1/rms の書き先 inverseRms を置く。射影を足すなら、source は続けて並ぶ行で、base の places の行に
// 足した物を output の同じ場所に書く。
struct TokenProjection {
  TokenPlaces places;
  int tokens, columns;
  Span<const uint16_t> source, weight, base;
  Span<const float> gain, bias;
  Span<uint16_t> output;
  Span<float> inverseRms;
};

// 正規化しない射影の区画を 1 回の起動で計算する。区画は kMaxTokenProjections 個まで。
constexpr int kMaxTokenProjections = 4;
void projectTokens(const TokenProjection* projections, int count, gpu::Stream stream);

// 河の盤の段の順伝播が残し、逆伝播が読む値。embedded [rows, fixed, 256] は段の前の固定のトークン。inverseRms は、射影するトークンの 1/rms を、牌・
// 相手の席・局・イベントの中身の順に続けて置き、shared [rows·kTiles, 16]・seats [rows·kOpponents, 48]・
// rounds [rows, 48]・units [contents, 32] がその射影。
// sums [rows, sets, 16] は、集合ごとの、牌の分の和。slopes は盤の値と同じ並びの活性化の傾き、totals [rows, kLeadingTokens, 48] は、先頭のトークンへ足す、
// 相手ごとの盤の値の和（局と自分の席の行は 0）。
struct RiverValues {
  uint16_t *embedded, *shared, *seats, *rounds, *units, *sums, *slopes, *totals;
  float* inverseRms;
};

// 逆伝播の途中の値。tiles [rows·kTiles, kRiverRow] と totals [rows·kLeadingTokens, 48] は、出口の射影の逆伝播。cells は、活性化の前の盤の値の勾配
// [rows, kOpponents, kRiverPlaces, 40] の後に、牌の種類の印を置く。joint [rows·kTiles, 48] は、牌ごとの、相手についての和で、kRiverCell 番目の列には、足した
// 相手の数を置く。shared・seats・rounds・units は、同じ名前の射影の勾配に、入力の 1/rms を掛けた物で、units [events + repeated, 32] には
// EventGroups の places の行を置く。activated [events, 32] は活性化した units、
// places [events, kPlacedEntries] は、イベントが読む cells の行の番号。partials は、重みの勾配を分けて求める置き場。
struct RiverGradients {
  uint16_t *tiles, *totals, *cells, *joint, *shared, *seats, *rounds, *units, *activated;
  uint32_t* places;
  float* partials;
};

// 段の前の固定のトークン values.embedded と、イベントの中身の埋め込み events から、盤の値 inputs.river.values と、段の後の固定のトークン output を作る。
// notes は、イベントのキーの印。
void riverForward(const TrunkShape& shape, float epsilon, const RiverParameters& parameters, const TrunkInputs& inputs,
                  const uint32_t* notes, const uint16_t* events, const RiverValues& values, uint16_t* output,
                  gpu::Stream stream);

// 段の後の固定のトークンの勾配 gradFixed を、段の前の物に書き換え、イベントの中身の勾配 gradEvents に足す。盤の値の勾配 inputs.river.gradient は、
// 候補の層が書いた物。パラメーターの勾配は、書き先の値に足す。入口の射影の重みとゲインの勾配は、仕上げる物を normed に加えるだけにする。
void riverBackward(const TrunkShape& shape, const RiverParameters& parameters, const TrunkInputs& inputs,
                   const uint32_t* notes, const uint16_t* events, const RiverValues& values,
                   const RiverGradients& gradients, uint16_t* gradFixed, uint16_t* gradEvents,
                   std::vector<NormedGradient>& normed, gpu::Stream stream);

// 候補の層が、捨てる牌の所の盤の値と、その相手の席の状態を掛けて、FFN の前の残差へ足す段の値。threats [rows·kOpponents, 48] は席の状態の射影、gathered
// [transitions·kOpponents, 48] は読んだ盤の値、raised はその射影（48 遷移の束ごとの、積の結果のフラグメントの並び）、mixed [transitions, 48] は出口の
// 射影の入力、joined [transitions, 256] は足した後の残差。
struct RiverCostValues {
  uint16_t *threats, *gathered, *raised, *mixed, *joined;
};

// 逆伝播の途中の値。raised・cells・dangers [transitions·kOpponents, 48] は、raised・gathered の勾配と、席の射影の遷移ごとの勾配。threats
// [rows·kOpponents, 48] はその行ごとの和、leading [rows, kLeadingTokens, 256]（FP32）は先頭のトークンの状態の勾配。
struct RiverCostGradients {
  uint16_t *raised, *cells, *dangers, *threats;
  float* leading;
};

// residual [transitions, 256] に段の値を足した values.joined を作る。groups は遷移ごとの行。
void riverCostForward(const TransitionShape& shape, const RiverCostParameters& parameters,
                      const TransitionInputs& inputs, const int32_t* groups, const uint16_t* residual,
                      const RiverCostValues& values, gpu::Stream stream);

// 足した後の残差の勾配 gradJoined から、盤の値の勾配 inputs.river.gradient と、gradLeading（無ければ null）も足した先頭のトークンの勾配
// gradients.leading を書く。パラメーターの勾配は、書き先の値に足す。
void riverCostBackward(const TransitionShape& shape, const RiverCostParameters& parameters,
                       const TransitionInputs& inputs, const int32_t* groups, const uint16_t* gradJoined,
                       const float* gradLeading, const RiverCostValues& values, const RiverCostGradients& gradients,
                       gpu::Stream stream);

namespace {

// 段のトークンの数。
struct RiverCounts {
  size_t rows, tiles, seats, fixed, events, contents, sums, places;

  explicit RiverCounts(const TrunkShape& s)
      : rows(s.rows),
        tiles(rows * kTiles),
        seats(rows * kOpponents),
        fixed(rows * s.fixed),
        events(s.events),
        contents(s.contents),
        sums(rows * s.sets * kRiverTileStride),
        places(firstMark(s.rows) + kRiverMarks) {}
};

// 段の値の置き場を切り分ける。
inline RiverValues riverValues(const TrunkShape& s, Slices& slices) {
  RiverValues v{};
  const RiverCounts n(s);
  const size_t tokens = n.tiles + n.seats + n.rows + n.contents;
  v.embedded = slices.take<uint16_t>(n.fixed * kHidden);
  v.shared = slices.take<uint16_t>(n.tiles * kRiverTileStride);
  v.seats = slices.take<uint16_t>(n.seats * kRiverCellStride);
  v.rounds = slices.take<uint16_t>(n.rows * kRiverCellStride);
  v.units = slices.take<uint16_t>(n.contents * kRiverEventStride);
  v.sums = slices.take<uint16_t>(n.sums);
  v.slopes = slices.take<uint16_t>(n.tiles * kRiverRow);
  v.totals = slices.take<uint16_t>(n.rows * kLeadingTokens * kRiverCellStride + kRiverMargin);
  v.inverseRms = slices.take<float>(tokens);
  return v;
}

inline RiverGradients riverGradients(const TrunkShape& s, Slices& slices) {
  RiverGradients g{};
  const RiverCounts n(s);
  g.tiles = slices.take<uint16_t>(n.tiles * kRiverRow);
  g.totals = slices.take<uint16_t>(n.rows * kLeadingTokens * kRiverCellStride);
  g.cells = slices.take<uint16_t>(n.places * kRiverCell);
  g.joint = slices.take<uint16_t>(n.tiles * kRiverCellStride + kRiverMargin);
  g.shared = slices.take<uint16_t>(n.tiles * kRiverTileStride + kRiverMargin);
  g.seats = slices.take<uint16_t>(n.seats * kRiverCellStride + kRiverMargin);
  g.rounds = slices.take<uint16_t>(n.rows * kRiverCellStride + kRiverMargin);
  g.units = slices.take<uint16_t>((n.events + s.repeated) * kRiverEventStride + kRiverMargin);
  g.activated = slices.take<uint16_t>(n.events * kRiverEventStride + kRiverMargin);
  g.places = slices.take<uint32_t>(n.events * kPlacedEntries);
  g.partials = slices.take<float>(kRiverPartials);
  return g;
}

// 遷移の側の段の値の置き場を切り分ける。whole は、遷移の数を束の切り上げまで増やした物。
inline RiverCostValues riverCostValues(const TransitionShape& s, size_t whole, Slices& slices) {
  RiverCostValues v{};
  const size_t cells = static_cast<size_t>(s.transitions) * kOpponents * s.river;
  v.threats = slices.take<uint16_t>(static_cast<size_t>(s.rows) * kOpponents * s.river);
  v.gathered = slices.take<uint16_t>(cells);
  v.raised = slices.take<uint16_t>(whole * kOpponents * s.river);
  v.mixed = slices.take<uint16_t>(static_cast<size_t>(s.transitions) * s.river);
  v.joined = slices.take<uint16_t>(static_cast<size_t>(s.transitions) * kHidden);
  return v;
}

inline RiverCostGradients riverCostGradients(const TransitionShape& s, Slices& slices) {
  RiverCostGradients g{};
  const size_t cells = static_cast<size_t>(s.transitions) * kOpponents * s.river;
  g.raised = slices.take<uint16_t>(cells);
  g.cells = slices.take<uint16_t>(cells);
  g.dangers = slices.take<uint16_t>(cells);
  g.threats = slices.take<uint16_t>(static_cast<size_t>(s.rows) * kOpponents * s.river + kRiverMargin);
  g.leading = slices.take<float>(static_cast<size_t>(s.rows) * kLeadingTokens * kHidden);
  return g;
}

}  // namespace
}  // namespace prism::PRISM_RULE::training
