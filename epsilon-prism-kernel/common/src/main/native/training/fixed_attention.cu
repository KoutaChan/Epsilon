#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "training/device_lines.h"
#include "training/device_sum.h"
#include "training/key_note.h"
#include "backend/lane_transpose.h"
#include "training/layer_launch.h"
#include "training/fixed_attention.h"
#include "inference/exponent.h"
#include "inference/half_precision.h"
#include "inference/relation_terms.h"
#include "inference/width.h"
#include "training/split_products.h"
#include "backend/training_shared.h"

namespace prism::PRISM_RULE::training {
namespace {

// 固定のトークン（局・席・牌）だけをクエリにする、関係つき Attention の順伝播と逆伝播。
//
//   ℓ_ij = (q_i·k_j)·scale + Σ_s ρ[16s + c_s(i, j), h]、p_i = softmax_j(ℓ_i)、o_i = Σ_j p_ij v_j
//
// 固定のトークンの属性は、牌の安全度のほかは、どの行でも同じになる。関係の和を、行によらない 2 つの表と、安全度の項に分ける:
//
//   Σ_s ρ[16s + c_s(i, j), h] = pairs[u(j), i] + keys[k(j), g(i)] + 安全度の項（席と牌の対だけ）
//
//   u: 局・席のキーならその位置、牌のあるキーならその牌。牌は、行ごとの色の並べ替えを戻した、固定のトークンの順の番号。牌の関係の種類は、
//      色を入れ替えても変わらない。
//   k: イベントなら持ち主・立直との前後・時間の段の組、牌なら 1 つの行、局・席なら 0 の行（項は全て pairs に入れる）。
//   g: 牌、局、席（キーが席の最後の打牌より後かでも分ける）。
//
// ワークグループはヘッド 1 つと、飛び飛びの行を受け持ち、2 つの表を始めに 1 回だけ作る。逆伝播は、ℓ の勾配 dS を同じ形の 2 つの表に足していき、終わりに
// 1 回だけ ρ の行へ配る。ウェーブは、組の行を 1 つずつ受け取って最後まで計算するので、行の途中でほかのウェーブを待たない。
//
// 逆伝播（ウェーブは、キーのタイルごとに、クエリのタイルを順に計算する）:
//   S = Q·Kᵀ、dP = dO·Vᵀ、P = 2^(ℓ₂ − lse₂)、dS = P·(dP − δ)、δ_i = Σ_d do_id·o_id
//   dVᵀ += dOᵀ·P、dKᵀ += Qᵀ·dS、dQᵀ += Kᵀ·dSᵀ
// ℓ₂ は log₂e を掛けた ℓ、lse₂ は log₂ Σ_j 2^ℓ₂。−lse と −δ は、積和の初めの値として足す。P と dS は F16 の 2 項に分け、相手の BF16 も、2 の冪を
// 掛けた F16 にして掛けるので、FP32 のまま掛けるのとほぼ同じになる。四麻の最後のクエリのタイルは半分だけなので、2 項を 1 回の積にまとめる。
constexpr int kF = kHeadWidth;
constexpr int kQueryTiles = (kFixed + kMatrixTile - 1) / kMatrixTile;
constexpr bool kHalfLast = kAttentionFloors % kMatrixTile != 0;
static_assert(kQueryTiles == (kHalfLast ? 3 : 2));
constexpr int kGroupWaves = 8;
constexpr int kGroupThreads = kGroupWaves * kWave;

// ρ の行の番号。区分 s の値 c は 16s + c。kNoTerm から先は、項が無い事を表す 0 の行。
constexpr int kNoTerm = kRelationSegments * kRelationEntries;
constexpr int kTerms = kNoTerm + 2 * kRelationEntries;
constexpr int kSafetySegment = 6;

// 表 pairs。行は、局、席、牌の無いイベント、牌。
constexpr int kPairRows = kLeadingTokens + 1 + kTiles;
constexpr int kPairColumns = kAttentionFloors;
static_assert(kFixed <= kPairColumns && kPairColumns == kQueryTiles * kMatrixTile - (kHalfLast ? 8 : 0));

// 表 keys。行は、0 の行、牌、イベント（持ち主 × 立直との前後 × 時間の段）。列は、牌、局、席 × 最後の打牌の前後。
constexpr int kKeyRows = kFirstEventKey + kOwners * kPhases * kAges;
constexpr int kKeyColumns = 2 + 2 * kSeats;

// C のフラグメントの半分が持つ、クエリのタイル tile の要素の数。
constexpr int elements(int tile) { return !kHalfLast || tile + 1 < kQueryTiles ? 8 : 4; }

// 始めの 10 列は、局と偶数の席を前半の先頭、奇数の席を後半の先頭に置く。三麻では席 4 の位置にも牌が入る。
// ほかの列は固定のトークンの番号と同じ。
__device__ __forceinline__ int columnQuery(int column) {
  return column >= 10 ? column : column >= 8 ? 2 * column - 15 : column >= 3 ? column + 2 : 2 * column;
}

// C のフラグメントの半分 half が受け持つ、クエリのタイル tile の始めの列。要素 v の列は、その v 番目。
__device__ __forceinline__ int firstColumn(int tile, int half) { return kMatrixTile * tile + elements(tile) * half; }

// クエリのタイルを行列積の行にする時の、行 row の列。四麻の最後のタイルは、始めの 8 行だけを使い、残りの行は同じ列をくり返す。
__device__ __forceinline__ int columnOfRow(int tile, int row) {
  return firstColumn(tile, row & 1) + ((row >> 1) & (elements(tile) - 1));
}

// クエリのタイルを行列積の列にする時の、列 column の列。四麻の最後のタイルは、半分ずつの始めの 4 列が high の項、次の 4 列が、同じクエリの low の項を持つ。
__device__ __forceinline__ int columnOfColumn(int tile, int column) {
  return !kHalfLast || tile + 1 < kQueryTiles ? kMatrixTile * tile + column
                                              : firstColumn(tile, column >> 3) + (column & 3);
}
__device__ __forceinline__ bool lowTerm(int column) { return (column & 4) != 0; }

// 列 column の lane が、columnOfColumn の列を受け持つ、始めの lane か。
__device__ __forceinline__ bool leads(int tile, int column) {
  return !kHalfLast || tile + 1 < kQueryTiles || !lowTerm(column);
}

// キーのタイルを行列積の行にする時の、行 row のキー。C のフラグメントの半分は、続きの 8 つを受け持つ。
__device__ __forceinline__ int keyOfRow(int row) { return (row >> 1) + 8 * (row & 1); }

// pairs と、その勾配の、行の始まりの要素。続きの 8 行を別々の bank に置く（16 バイトずつ読む表と、1 要素ずつ足す表）。
__device__ __forceinline__ int pairRow(int row) { return kPairColumns * row + 4 * (row >> 2); }
__device__ __forceinline__ int gradPairRow(int row) { return (kPairColumns + 1) * row; }
constexpr int kPairValues = kPairColumns * kPairRows + 4 * ((kPairRows - 1) >> 2);
constexpr int kGradPairValues = (kPairColumns + 1) * kPairRows;

static_assert(kPairRows <= 64 && kKeyRows <= 128 && kSeats <= 4 && 17 + 5 * kOpponents <= 32);

// 関係の区分のうち、行によらない属性だけを持つトークン。
__device__ __forceinline__ RelationToken plainToken(int type, int owner, int tile) {
  return RelationToken{
      static_cast<uint32_t>(tile) | static_cast<uint32_t>(owner) << 8 | static_cast<uint32_t>(type) << 16, 0u, 0u};
}
__device__ __forceinline__ RelationToken fixedToken(int position) {
  return position == 0               ? plainToken(0, 0, 0)
         : position < kLeadingTokens ? plainToken(1, position, 0)
                                     : plainToken(2, 0, position - kLeadingTokens + 1);
}

// pairs の行 row・クエリ query の項を作る、ρ の行。牌のある行では牌の関係の 2 つの区分だけ、局・席の行では、安全度のほかの全ての区分。
__device__ __forceinline__ void pairTerms(int row, int query, int relation, int (&terms)[kRelationSegments]) {
  const bool leading = row < kLeadingTokens;
  const RelationToken key = leading ? fixedToken(row) : plainToken(2, 0, row - kLeadingTokens);
  int segments[kRelationSegments];
  relationSegments<BlockKind::FIXED, BlockKind::FIXED>(fixedToken(query), key, relation, kSeats, segments);
#pragma unroll
  for (int s = 0; s < kRelationSegments; ++s) {
    const bool safety = s == kSafetySegment && query >= kLeadingTokens && row > 1;
    const bool present = leading ? !safety : s == 1 || s == 2;
    terms[s] = present ? kRelationEntries * s + segments[s] : kNoTerm;
  }
}

// keys の行 row・列 column の項を作る、ρ の行。
__device__ __forceinline__ void keyTerms(int row, int column, int (&terms)[kRelationSegments]) {
  const int seat = (column - 2) / 2 + 1;
  const int after = (column - 2) & 1;
  const bool seated = column >= 2;
  RelationToken query = seated ? fixedToken(seat) : plainToken(column == 0 ? 2 : 0, 0, 0);
  query.b = seated ? 1u << 8 : 0u;  // 席の最後の打牌の番号は 1
  RelationToken key = plainToken(2, 0, 0);
  if (row >= kFirstEventKey) {
    const int kind = row - kFirstEventKey;
    key = plainToken(3, kind % kOwners, 0);
    key.a |= static_cast<uint32_t>(kind / kOwners % kPhases) << 18 | static_cast<uint32_t>(kind / kOwners / kPhases)
                                                                         << 20;
    key.b = 1u + (seated ? after : 0);
  }
  int segments[kRelationSegments];
  relationSegments<BlockKind::FIXED, BlockKind::MIXED>(query, key, 0, kSeats, segments);
#pragma unroll
  for (int s = 0; s < kRelationSegments; ++s) {
    const bool paired = s == 1 || s == 2;
    const bool safety = s == kSafetySegment && row == kTileKey && seated && seat > 1;
    terms[s] = row < kTileKey || paired || safety ? kNoTerm : kRelationEntries * s + segments[s];
  }
}

// キーの印を作る入力。
struct KeyNoteArgs {
  TokenLayout layout;
  RelationColumns attributes;
  int rowWidth, firstEvent, eventCount;
  Span<const uint8_t> relation;
  Span<const int32_t> columns;
  Span<uint32_t> notes;
};

// ワークグループは 1 行を受け持ち、行の全てのキーの印を書く。
constexpr int kNoteThreads = 2 * kWave;
static_assert(kNoteThreads >= kFixed, "the first pass must reach every fixed token");

struct KeyNoteShared {
  RelationToken token[kMaxRowTokens];
  int canonical[kTiles + 1];  // 牌の番号から、固定のトークンの順の番号（1 から）
};

__global__ __launch_bounds__(kNoteThreads) void keyNoteKernel(KeyNoteArgs args) {
  __shared__ KeyNoteShared shared;
  const TokenLayout layout = args.layout;
  const int row = blockIdx.x, tid = threadIdx.x;
  Bounds bounds;
  const size_t rowAt = static_cast<size_t>(row) * args.rowWidth;
  const int firstEvent = args.columns.data[bounds.index(rowAt + args.firstEvent, 1, args.columns.limit)];
  const int events = args.columns.data[bounds.index(rowAt + args.eventCount, 1, args.columns.limit)];
  const int tokens = min(kFixed + events, kMaxRowTokens);
  const int width = args.attributes.width;
  const int now = args.relation.data[bounds.index(
      static_cast<size_t>(layout.index(row, firstEvent, 0)) * width + args.attributes.event, 1, args.relation.limit)];
  if (tid == 0) shared.canonical[0] = 0;
  for (int p = tid; p < tokens; p += kNoteThreads) {
    const size_t at = static_cast<size_t>(layout.index(row, firstEvent, p)) * width;
    uint8_t attributes[kMaxAttributes];
#pragma unroll
    for (int c = 0; c < kMaxAttributes; ++c) {
      attributes[c] = c < width ? args.relation.data[bounds.index(at + c, 1, args.relation.limit)] : 0;
    }
    const RelationToken token = relationToken(layout.type(p), attributes, now, args.attributes);
    shared.token[p] = token;
    if (p >= kLeadingTokens && p < kFixed) {
      shared.canonical[token.tile()] = p - kLeadingTokens + 1;
    }
  }
  shareGroupWrites();
  for (int p = tid; p < tokens; p += kNoteThreads) {
    const RelationToken key = shared.token[p];
    int safety[kRelationOpponents] = {kRelationEntries, kRelationEntries, kRelationEntries};
    int pair = p, kind = 0;
    uint32_t after = 0;
    if (p >= kLeadingTokens) {
      const bool event = p >= kFixed;
      pair = kLeadingTokens + shared.canonical[key.tile()];
      kind = event ? kFirstEventKey + key.owner() + kOwners * (key.phase() + kPhases * key.ageStep()) : kTileKey;
#pragma unroll
      for (int seat = 1; seat <= kSeats; ++seat) {
        int segments[kRelationSegments];
        relationSegments<BlockKind::FIXED, BlockKind::MIXED>(shared.token[seat], key, 0, kSeats, segments);
        after |= event && segments[4] > kPhases ? 1u << (seat - 1) : 0u;
        if (seat > 1 && !event) safety[seat - 2] = segments[kSafetySegment];
      }
    }
    const size_t at = p < kFixed ? static_cast<size_t>(row) * kFixed + p
                                 : static_cast<size_t>(layout.rows - 1) * kFixed + firstEvent + p;
    args.notes.data[bounds.index(at, 1, args.notes.limit)] = KeyNote::pack(pair, kind, after, safety);
  }
  bounds.trap();
}

// ワークグループのヘッドの、関係の表。どれも log₂e を掛けた値。
struct alignas(16) RelationTables {
  float pairs[kPairValues];
  float keys[kKeyRows * kKeyColumns];
  float terms[kTerms];
};

// 順伝播と逆伝播に共通の入力。
struct FixedAttentionArgs {
  FixedAttention shape;
  int splits;  // ヘッドごとのワークグループの数
  Span<const uint16_t> query, keyValue;
  Span<const uint32_t> notes;
  Span<const int32_t> columns, tileRelations;
  Span<const float> table;
  Span<const int32_t> contents, places;  // EventGroups
};

// ワークグループが受け持つ行。束の行は、キーの少ない順に並ぶ。splits 行おきに受け持つと、組の仕事の量が揃い、後ろの行から順に計算すると、組の終わりの
// 待ちが短くなる。
struct GroupRows {
  int first, step, count;

  __device__ __forceinline__ explicit GroupRows(const FixedAttentionArgs& args)
      : first(blockIdx.y), step(args.splits), count((args.shape.rows - first + step - 1) / step) {}

  // taken 番目に計算する行。
  __device__ __forceinline__ int at(int taken) const { return first + (count - 1 - taken) * step; }
};

// 牌どうしの関係の種類。
__device__ __forceinline__ int tileRelation(const FixedAttentionArgs& args, int row, int query, Bounds& bounds) {
  const int key = row - kLeadingTokens - 1, tile = query - kLeadingTokens;
  const bool paired = key >= 0 && tile >= 0 && tile < kTiles;
  const int relation = args.tileRelations.data[bounds.index(
      static_cast<size_t>(max(min(tile, kTiles - 1), 0)) * kTiles + max(key, 0), 1, args.tileRelations.limit)];
  return paired ? relation : 0;
}

// ヘッドの ρ を読み、2 つの表を作る。スレッドで表の要素を分け合う。
__device__ __forceinline__ void buildTables(RelationTables& tables, const FixedAttentionArgs& args, int head, int tid,
                                            Bounds& bounds) {
  for (int e = tid; e < kTerms; e += kGroupThreads) {
    float value = 0.0f;
    if (e < kNoTerm) {
      const size_t at = static_cast<size_t>(e) * args.shape.heads + head;
      value = args.table.data[bounds.index(at, 1, args.table.limit)] * kLog2e;
    }
    tables.terms[e] = value;
  }
  shareLocalWrites();
  auto sum = [&](const int (&terms)[kRelationSegments]) {
    float value = 0.0f;
#pragma unroll
    for (int s = 0; s < kRelationSegments; ++s) value += tables.terms[terms[s]];
    return value;
  };
  for (int e = tid; e < kPairRows * kPairColumns; e += kGroupThreads) {
    const int row = e / kPairColumns, column = e % kPairColumns;
    const int query = min(columnQuery(column), kFixed - 1);
    int terms[kRelationSegments];
    pairTerms(row, query, tileRelation(args, row, query, bounds), terms);
    tables.pairs[pairRow(row) + column] = sum(terms);
  }
  for (int e = tid; e < kKeyRows * kKeyColumns; e += kGroupThreads) {
    int terms[kRelationSegments];
    keyTerms(e / kKeyColumns, e % kKeyColumns, terms);
    tables.keys[e] = sum(terms);
  }
  shareLocalWrites();
}

// 組の、まだ誰も受け持っていない次の行（ウェーブで一様）。
__device__ __forceinline__ int takeRow(int* next, int lane) {
  int row = 0;
  if (lane == 0) row = atomicAdd(next, 1);
  return uniform(row);
}

// トークン token の、イベントごとの番号 numbers が指す行。固定のトークンの行の後に、numbers の行が続く。
__device__ __forceinline__ uint32_t rowOf(const FixedAttentionArgs& args, const Span<const int32_t>& numbers,
                                          uint32_t token, Bounds& bounds) {
  const uint32_t fixed = static_cast<uint32_t>(args.shape.rows * kFixed);
  if (token < fixed) return token;
  return fixed + static_cast<uint32_t>(*placeOf<int32_t>(numbers, token - fixed, bounds));
}

// 行のキーの番号。全ての行の固定のトークンの後に、全ての行のイベントが行の順に続く。
struct RowKeys {
  int count;              // 行のキーの数
  uint32_t fixed, event;  // 固定のトークンの先頭と、イベントの先頭から固定のトークンの数を引いた番号

  // 行の列を読み始める。count と event は、settle の後で使う。その間に始めた読み出しは、待ちが重なる。
  __device__ __forceinline__ RowKeys(const FixedAttentionArgs& args, int row, Bounds& bounds) {
    const size_t at = static_cast<size_t>(row) * args.shape.rowWidth;
    const int first = args.columns.data[bounds.index(at + args.shape.firstEvent, 1, args.columns.limit)];
    const int events = args.columns.data[bounds.index(at + args.shape.eventCount, 1, args.columns.limit)];
    count = kFixed + events;
    fixed = static_cast<uint32_t>(row * kFixed);
    event = static_cast<uint32_t>((args.shape.rows - 1) * kFixed + first);
  }
  __device__ __forceinline__ void settle() {
    count = uniform(count);
    event = static_cast<uint32_t>(uniform(static_cast<int>(event)));
  }

  // key 番目のキーの、配列の中の番号。最後のキーを越える所は、最後のキーを読む。
  __device__ __forceinline__ uint32_t at(int key) const {
    const int held = min(key, count - 1);
    return static_cast<uint32_t>(held) + (held < kFixed ? fixed : event);
  }
};

// ヘッドの列から始まる範囲。
template <class T>
__device__ __forceinline__ Span<T> headSpan(const Span<T>& span, int head) {
  return {span.data + head * kF, span.limit - head * kF};
}

// lane のキー 1 つの、全体メモリから読む値。
struct LoadedKey {
  uint32_t place;  // 勾配を書く行
  bf16x16 key, value;
  KeyNote note;

  // token 番目のトークンを読む。row は、キーとバリューの行。
  __device__ __forceinline__ LoadedKey(const FixedAttentionArgs& args, const Span<const uint16_t>& keyValues,
                                       uint32_t token, uint32_t row, Bounds& bounds) {
    const uint32_t width = args.shape.heads * kF, at = row * 2 * width;
    key = fragment(placeOf<uint16_t[kF]>(keyValues, at, bounds)[0]);
    value = fragment(placeOf<uint16_t[kF]>(keyValues, at + width, bounds)[0]);
    note = KeyNote{*placeOf<uint32_t>(args.notes, token, bounds)};
    place = rowOf(args, args.places, token, bounds);
  }
};

// 続きの Tokens（16 か 8）トークンの 16 成分の F16 を、成分ごとの行に入れ替えた写し。行は続きの 8 トークンの塊で、塊 part の位置は、row(成分) と
// 16·part の xor。16 バイトずつの読み書きは 8 lane ごとに進むので、書く時に並ぶ続きの 8 行と、読む時に並ぶ 8 行を、どちらも別々の bank に置く。
template <int Tokens>
struct alignas(16) TurnedTile {
  static constexpr bool kWhole = Tokens == kMatrixTile;
  static_assert(kWhole || Tokens == kMatrixTile / 2, "a tile holds one or two octets");
  char bytes[kF * Tokens * sizeof(uint16_t)];

  __device__ __forceinline__ static uint32_t row(int component) {
    return kWhole ? 32u * component + 16u * (((component >> 2) ^ (component >> 3)) & 1)
                  : 16u * (component ^ ((component >> 3) << 2));
  }

  // lane が受け持つ成分。
  __device__ __forceinline__ static int component(int lane) { return (lane & kMatrixTile) / 2 + lane % 8; }

  // 続きの 8 lane が 1 トークンずつ持つ 16 成分から、lane が受け持つ成分の 8 トークンを集める。
  __device__ __forceinline__ static u32x4 gather(const u32x8& tokens, int lane) {
    const bool upper = (lane & kMatrixTile) != 0;
    u32x4 own;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      // 隠さないと、選んだ添字で配列を引く形にまとめられ、8 成分との比較の連なりに展開される。
      uint32_t first = tokens[w], second = tokens[4 + w];
      opaque(first);
      opaque(second);
      own[w] = upper ? second : first;
    }
    return transposeOctet(own, lane);
  }

  // lane がトークン lane & 15 の成分を持つ時に、入れ替えて置く。
  __device__ __forceinline__ void storeColumns(const u32x8& tokens, int lane) {
    static_assert(kWhole, "a tile of columns holds two octets");
    const uint32_t place = row(component(lane)) ^ static_cast<uint32_t>(16 * ((lane >> 3) & 1));
    *reinterpret_cast<u32x4*>(bytes + place) = gather(tokens, lane);
  }

  // lane が、行列積の行 lane & 15 のトークンの成分を持つ時に、入れ替えて置く。行 2v + half のトークンは、Tokens / 2 · half + v 番目。
  __device__ __forceinline__ void storeRows(const u32x8& tokens, int lane) {
    const u32x4 turned = gather(tokens, lane);
    const uint32_t a = turned[0], b = turned[1], c = turned[2], d = turned[3];
    const uint32_t place = row(component(lane)), octet = (lane >> 3) & 1;
    if constexpr (kWhole) {
      *reinterpret_cast<u32x2*>(bytes + place + 8 * octet) = u32x2{lowerHalves(a, b), lowerHalves(c, d)};
      *reinterpret_cast<u32x2*>(bytes + (place ^ 16u) + 8 * octet) = u32x2{upperHalves(a, b), upperHalves(c, d)};
    } else if (octet == 0) {
      *reinterpret_cast<u32x4*>(bytes + place) =
          u32x4{lowerHalves(a, b), lowerHalves(c, d), upperHalves(a, b), upperHalves(c, d)};
    }
  }

  // A のフラグメント。行 r は成分 (r >> 1) + 8·(r & 1) で、積の結果の半分は、続きの 8 成分を持つ。8 トークンの時は、4 トークンずつを 2 回くり返す。
  __device__ __forceinline__ Fp16Fragment fragment(int column) const {
    const uint32_t place = row((column >> 1) + 8 * (column & 1));
    const u32x4& low = *reinterpret_cast<const u32x4*>(bytes + place);
    if constexpr (kWhole) {
      return sharedFragment<Fp16Fragment>(low, *reinterpret_cast<const u32x4*>(bytes + (place ^ 16u)));
    } else {
      return repeatQuads(low);
    }
  }
};

// 下の 16 lane が始めの 8 要素を、上の 16 lane が次の 8 要素を持つ時の、B のフラグメント。
__device__ __forceinline__ Fp16Fragment joinHalfWords(const uint32_t (&own)[4]) {
  return half::joinHalves(u32x4{own[0], own[1], own[2], own[3]});
}

// FP32 の Count（8 か 4）値を 2 項に分けた、行列積ごとの 4 ワード。8 値なら、項ごとに 1 回掛ける（low が先）。4 値なら、high と low の順に並べて 1 回で掛ける。
template <int Count>
struct HalfPasses {
  static constexpr int kPasses = Count / 4;
  uint32_t words[kPasses][4];

  __device__ __forceinline__ explicit HalfPasses(const float (&values)[Count]) {
    uint32_t terms[2][Count / 2];
    splitHalves(values, terms);
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll
      for (int w = 0; w < 4; ++w) words[p][w] = kPasses == 2 ? terms[1 - p][w] : terms[w / 2][w % 2];
    }
  }
};

// sum + A·B。B の 16 行のうち、lane の半分が受け持つ行を values が持つ。
template <int Count>
__device__ __forceinline__ SumFragment multiplyPasses(const Fp16Fragment& a, const HalfPasses<Count>& values,
                                                      SumFragment sum) {
#pragma unroll
  for (int p = 0; p < HalfPasses<Count>::kPasses; ++p) sum = mma(a, joinHalfWords(values.words[p]), sum);
  return sum;
}

// 8 値に scale を掛け、BF16 に丸めて詰める。
__device__ __forceinline__ u32x4 packScaled(const f32x8& values, float scale) {
  u32x4 packed;
#pragma unroll
  for (int w = 0; w < 4; ++w) packed[w] = roundedPair(values[2 * w] * scale, values[2 * w + 1] * scale);
  return packed;
}

// lane のキーの、クエリの種類ごとの項の場所。要素 v は、始めのタイルの半分の v 番目のクエリ（種類 2v + half。局、席、牌の順）。
struct KeyPlaces {
  int columns[3];  // keys の列
  int safety[3];   // 区分 6 の値

  __device__ __forceinline__ KeyPlaces(const KeyNote& note, int half) {
    const int middle = 1 + half;
    columns[0] = half == 0 ? 1 : 2 + note.after(0);
    columns[1] = 2 + 2 * middle + note.after(middle);
    columns[2] = kSeats == 4 && half == 0 ? 2 + 2 * 3 + note.after(3) : 0;
    safety[0] = kRelationEntries;
    safety[1] = note.safety(half);
    safety[2] = kSeats == 4 && half == 0 ? note.safety(2) : kRelationEntries;
  }
};

// 相手の席がキーの時の、行ごとの対の表。牌のクエリには、席から見た安全度の項を足す。
using SeatRows = float[kOpponents][kPairColumns];

__device__ __forceinline__ bool opponentSeat(int pair) { return pair > 1 && pair < kLeadingTokens; }

// 席のキーの、行ごとの対の表の列 column を置く。note は、その列のクエリの印。
__device__ __forceinline__ void stageSeatColumn(SeatRows& rows, const RelationTables& tables, const KeyNote& note,
                                                int column) {
#pragma unroll
  for (int seat = 0; seat < kOpponents; ++seat) {
    rows[seat][column] = tables.pairs[pairRow(2 + seat) + column] +
                         tables.terms[kRelationEntries * kSafetySegment + 4 + note.safety(seat)];
  }
}

// FP32 の 8 値。
__device__ __forceinline__ f32x8 loadEight(const float* source) {
  const f32x4 first = *reinterpret_cast<const f32x4*>(source);
  const f32x4 second = *reinterpret_cast<const f32x4*>(source + 4);
  return joinFloats(first, second);
}

// 始めの Count（8 か 4）個。残りの要素は、値を決めない。
template <int Count>
__device__ __forceinline__ f32x8 loadLeading(const float* source) {
  if constexpr (Count == 8) {
    return loadEight(source);
  } else {
    static_assert(Count == 4, "one or two vectors of four");
    const f32x4 four = *reinterpret_cast<const f32x4*>(source);
    return leadingFloats(four);
  }
}

struct alignas(16) ForwardWave {
  TurnedTile<kMatrixTile> values;
  SeatRows seats;
  float own[6][kMatrixTile];  // 局、席、牌の項を 2 列ずつ置く。三麻では最後の 2 列がともに牌
  int rows[kMatrixTile];      // キーの、pairs の行の始まり（バイト）
};

struct alignas(16) FixedForwardShared {
  RelationTables tables;
  ForwardWave waves[kGroupWaves];
  int next;
};

struct FixedForwardArgs {
  FixedAttentionArgs common;
  Span<uint16_t> attended;
  Span<float> values, floors, squares;
};

__global__ PRISM_BLOCK_BOUNDS(kGroupThreads, 2) void fixedForwardKernel(FixedForwardArgs args) {
  static_assert(sizeof(FixedForwardShared) <= device::kStaticSharedBytes, "the group exceeds the static shared memory");
  __shared__ FixedForwardShared shared;
  const FixedAttention shape = args.common.shape;
  const int head = blockIdx.x, tid = threadIdx.x;
  const int lane = tid % kWave, wave = uniform(tid / kWave);
  const int column = fragmentColumnOfLane(lane), half = fragmentParityOfLane(lane);
  const GroupRows rows(args.common);
  const int width = shape.heads * kF;
  const float scale = shape.scale * kLog2e;
  Bounds bounds;
  const Span<const uint16_t> queries = headSpan(args.common.query, head);
  const Span<const uint16_t> keyValues = headSpan(args.common.keyValue, head);
  const Span<uint16_t> attended = headSpan(args.attended, head);
  const Span<float> values = headSpan(args.values, head);
  ForwardWave& own = shared.waves[wave];

  if (tid == 0) shared.next = 0;
  buildTables(shared.tables, args.common, head, tid, bounds);
  for (int taken = takeRow(&shared.next, lane); taken < rows.count; taken = takeRow(&shared.next, lane)) {
    const int row = rows.at(taken);
    RowKeys keys(args.common, row, bounds);
    bf16x16 query[kQueryTiles];
    KeyNote queryNotes[kQueryTiles];
#pragma unroll
    for (int q = 0; q < kQueryTiles; ++q) {
      const uint32_t token = keys.fixed + min(columnQuery(columnOfColumn(q, column)), kFixed - 1);
      query[q] = fragment(placeOf<uint16_t[kF]>(queries, token * width, bounds)[0]);
      queryNotes[q] = KeyNote{*placeOf<uint32_t>(args.common.notes, token, bounds)};
    }
    // 三麻では 2 つ目のタイルの最後に、イベントが入り得る。
    const int at = keyOfRow(column);
    LoadedKey next(args.common, keyValues, keys.fixed + at, keys.fixed + at, bounds);
    uint32_t nextRow = keys.fixed + kMatrixTile + at;
    if constexpr (kFixed < 2 * kMatrixTile) {
      nextRow = rowOf(args.common, args.common.contents, keys.at(kMatrixTile + at), bounds);
    }
    device::scheduleLoads();
    keys.settle();
    Bf16Fragment queryFragments[kQueryTiles];
    SumFragment sum[kQueryTiles] = {};
    float base[kQueryTiles], total[kQueryTiles];
    float querySquare = 0.0f, keySquare = 0.0f, valueSquare = 0.0f;
#pragma unroll
    for (int q = 0; q < kQueryTiles; ++q) {
      querySquare = fmaxf(querySquare, squareSum(query[q]));
      queryFragments[q] = rowFragment<Bf16Fragment>(query[q]);
      if (half == 0 && leads(q, column)) {
        stageSeatColumn(own.seats, shared.tables, queryNotes[q], columnOfColumn(q, column));
      }
      base[q] = -INFINITY;
      total[q] = 0.0f;
    }
    // sum は Σ_j 2^(ℓ₂ − base)·v_j·2^lift、total は Σ_j 2^(ℓ₂ − base)。どの積の値も、2^kHalfExponent を越えない。
    int lift = 0;
    const int blocks = (keys.count + kMatrixTile - 1) / kMatrixTile;
    for (int block = 0; block < blocks; ++block) {
      const int index = kMatrixTile * block + at;
      const Bf16Fragment key = rowFragment<Bf16Fragment>(next.key);
      const bf16x16 value = next.value;
      const KeyNote note = next.note;
      keySquare = fmaxf(keySquare, squareSum(next.key));
      valueSquare = fmaxf(valueSquare, waveMaximum(squareSum(value)));
      const int raised = kHalfExponent - lengthExponent(valueSquare);
      const float turn = ldexpf(1.0f, raised - lift);
      lift = raised;
      own.values.storeRows(scaledHalves(value, ldexpf(1.0f, lift)), lane);
      {
        const float floor = index < keys.count ? 0.0f : -INFINITY;
        const KeyPlaces places(note, half);
#pragma unroll
        for (int v = 0; v < 3; ++v) {
          own.own[2 * v + half][at] = shared.tables.keys[note.key() * kKeyColumns + places.columns[v]] +
                                      shared.tables.terms[kRelationEntries * kSafetySegment + places.safety[v]] + floor;
        }
        const float* source =
            opponentSeat(note.pair()) ? own.seats[note.pair() - 2] : shared.tables.pairs + pairRow(note.pair());
        if (half == 0) {
          own.rows[at] =
              static_cast<int>(reinterpret_cast<const char*>(source) - reinterpret_cast<const char*>(&shared));
        }
      }
      waveSync();
      const Fp16Fragment valueFragment = own.values.fragment(column);
      const f32x8 tileTerms = loadEight(&own.own[kLeadingTokens][8 * half]);
      const u32x4 rowsLow = *reinterpret_cast<const u32x4*>(&own.rows[8 * half]);
      const u32x4 rowsHigh = *reinterpret_cast<const u32x4*>(&own.rows[8 * half + 4]);
      f32x8 scores[kQueryTiles];
#pragma unroll
      for (int q = 0; q < kQueryTiles; ++q) {
        scores[q] = f32x8(mma(key, queryFragments[q], SumFragment{}));
        opaque(scores[q]);
      }
      // 次のタイルを読み始める。届くまでの間に、このタイルの残りを計算する。
      next = LoadedKey(args.common, keyValues, keys.at(index + kMatrixTile), nextRow, bounds);
      nextRow = rowOf(args.common, args.common.contents, keys.at(index + 2 * kMatrixTile), bounds);
      device::scheduleLoads();
#pragma unroll
      for (int q = 0; q < kQueryTiles; ++q) {
        const int cell = columnOfColumn(q, column);
        const f32x8 terms = q == 0 ? loadEight(&own.own[min(columnQuery(cell), kLeadingTokens)][8 * half]) : tileTerms;
        float logits[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const uint32_t place = v < 4 ? rowsLow[v] : rowsHigh[v - 4];
          const float pair = *reinterpret_cast<const float*>(reinterpret_cast<const char*>(&shared) + place + 4 * cell);
          logits[v] = fusedMultiplyAdd(scores[q][v], scale, pair + terms[v]);
        }
        float highest = logits[0];
#pragma unroll
        for (int v = 1; v < 8; ++v) highest = fmaxf(highest, logits[v]);
        highest = fmaxf(highest, swapHalves(highest));
        const float previous = base[q];
        base[q] = fmaxf(highest - kHalfExponent, previous);
        const float decay = fastExp2(previous - base[q]);
        const float kept = decay * turn;
        float weights[8], part = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          weights[v] = fastExp2(logits[v] - base[q]);
          part += weights[v];
        }
        scaleColumns(sum[q], kept);
        total[q] = fusedMultiplyAdd(total[q], decay, part);
        HalfPasses<8> passes(weights);
        if (!kHalfLast || q + 1 < kQueryTiles) {
          sum[q] = multiplyPasses(valueFragment, passes, sum[q]);
        } else {
          uint32_t term[4];
#pragma unroll
          for (int w = 0; w < 4; ++w) term[w] = lowTerm(column) ? passes.words[0][w] : passes.words[1][w];
          sum[q] = mma(valueFragment, joinHalfWords(term), sum[q]);
        }
      }
      waveSync();
    }
#pragma unroll
    for (int q = 0; q < kQueryTiles; ++q) {
      const int cell = columnOfColumn(q, column), index = columnQuery(cell);
      const float mass = total[q] + swapHalves(total[q]);
      const float inverse = 1.0f / mass * ldexpf(1.0f, -lift);
      f32x8 result(sum[q]);
      if (kHalfLast && q + 1 == kQueryTiles) {
#pragma unroll
        for (int v = 0; v < 8; ++v) result[v] += exchange<4>(result[v]);
      }
      if (index < kFixed && leads(q, column)) {
        const uint32_t place = (keys.fixed + index) * width + 8 * half;
        const f32x8 outputs = result * inverse;
        *placeOf<u32x4>(attended, place, bounds) = packScaled(outputs, 1.0f);
        f32x4* const target = placeOf<f32x4>(values, place, bounds);
        target[0] = f32x4{outputs[0], outputs[1], outputs[2], outputs[3]};
        target[1] = f32x4{outputs[4], outputs[5], outputs[6], outputs[7]};
      }
      if (half == 0 && leads(q, column)) {
        *placeOf<float>(args.floors, (row * shape.heads + head) * kAttentionFloors + cell, bounds) =
            index < kFixed ? -(base[q] + log2f(mass)) / scale : -INFINITY;
      }
    }
    querySquare = waveMaximum(querySquare);
    keySquare = waveMaximum(keySquare);
    if (lane == 0) {
      *placeOf<f32x4>(args.squares, (row * shape.heads + head) * kAttentionSquares, bounds) =
          f32x4{querySquare, keySquare, valueSquare, 0.0f};
    }
  }
  bounds.trap();
}

// 席と牌の対の、安全度の項の勾配の行。区分 6 の値と、項の無い対の行。
constexpr int kSafetyRows = kRelationEntries + 4 + 1;
// 固定のトークンとイベントが混ざる、キーのタイル。
constexpr int kMixedBlock = kFixed / kMatrixTile;

// クエリのタイル 1 つの、行とヘッドごとの値。
struct QueryTile {
  Bf16Fragment query, gradient;  // クエリと、2 の冪を掛けた出力の勾配
  SumFragment floor, shift;      // S と dP の初めの値。半分が持つ、始めの elements(q) 行だけを使う
  SumFragment sum;               // dQᵀ
};

// クエリの全てのタイルの、入れ替えた写し。
struct TurnedQueries {
  TurnedTile<kMatrixTile> whole[kQueryTiles - 1];
  TurnedTile<kHalfLast ? kMatrixTile / 2 : kMatrixTile> last;

  template <int Tile>
  __device__ __forceinline__ auto& tile() {
    if constexpr (Tile + 1 < kQueryTiles) {
      return whole[Tile];
    } else {
      return last;
    }
  }
};

struct alignas(16) BackwardWave {
  TurnedQueries query, gradient;
  TurnedTile<kMatrixTile> key;
  char score[kMatrixTile * kMatrixTile * sizeof(uint16_t)];  // dSᵀ の 1 回の積の分。行は、積の列
  SeatRows seats;
  uint8_t safety[kOpponents][kPairColumns];  // seats の要素の、安全度の項の勾配の行
};

// 勾配の表は、2 の冪を掛けた dS を、2^-32 の刻みの整数で足した物。
struct alignas(16) FixedBackwardShared {
  RelationTables tables;
  BackwardWave waves[kGroupWaves];
  int64_t gradPairs[kGradPairValues];
  int64_t gradKeys[kKeyRows * kKeyColumns];  // イベントの行だけを使う
  int64_t gradSafety[kSafetyRows];
  int64_t gradTerms[kNoTerm];
  float longest[kGroupWaves][kAttentionSquares];  // ‖q‖²・‖k‖²・‖v‖²・‖do‖² の最大
  int next;
};

struct FixedBackwardArgs {
  FixedAttentionArgs common;
  Span<const uint16_t> gradAttended;
  Span<const float> values, floors, squares;
  Span<uint16_t> gradQuery, gradKeyValue;
  Span<float> gradTable;
};

// dSᵀ の行 row の、始めの塊の位置（バイト）。塊 part の位置は、16·part との xor。続きの 8 行を読む時も、2 行ずつを上と下の lane が書く時も、
// 別々の bank に触れる。
__device__ __forceinline__ uint32_t scoreRow(int row) {
  return 32u * (row ^ 2 * ((row >> 3) & 1)) + 16u * ((row >> 2) & 1);
}

// n 以上の、一番小さい 2 の冪の指数。
__device__ __forceinline__ int ceilingLog2(int n) { return n <= 1 ? 0 : 32 - __clz(n - 1); }

// 積の相手を F16 に入れるために掛ける 2 の冪の指数。成分の絶対値が、2^kHalfExponent を越えない。score は dS の分で、P は 2^kHalfExponent 倍にする。
struct Raises {
  int query, key, upstream, score;

  // longest は ‖q‖²・‖k‖²・‖v‖²・‖do‖² の最大。Σ_j P_ij ≤ 1 と δ_i = do_i·Σ_j P_ij v_j から、クエリ i の dS は、どのキーを集めた和も
  // 2·‖do_i‖·max‖v‖ を越えない。queries 個のクエリの和も、2^-32 の刻みの int64 に入れる。
  __device__ __forceinline__ Raises(const float (&longest)[kAttentionSquares], int queries)
      : query(kHalfExponent - lengthExponent(longest[0])),
        key(kHalfExponent - lengthExponent(longest[1])),
        upstream(kHalfExponent - lengthExponent(longest[3])),
        score(kHalfExponent - (1 + lengthExponent(longest[3]) + lengthExponent(longest[2])) -
              max(0, ceilingLog2(queries) - (30 - kHalfExponent))) {}
};

__global__ __launch_bounds__(kGroupThreads) void fixedBackwardKernel(FixedBackwardArgs args) {
  PRISM_TRAINING_SHARED(FixedBackwardShared, shared);
  const FixedAttention shape = args.common.shape;
  const int head = blockIdx.x, tid = threadIdx.x;
  const int lane = tid % kWave, wave = uniform(tid / kWave);
  const int column = fragmentColumnOfLane(lane), half = fragmentParityOfLane(lane);
  const GroupRows rows(args.common);
  const int width = shape.heads * kF;
  const float scale = shape.scale * kLog2e;
  Bounds bounds;
  const Span<const uint16_t> queries = headSpan(args.common.query, head);
  const Span<const uint16_t> keyValues = headSpan(args.common.keyValue, head);
  const Span<const uint16_t> gradAttended = headSpan(args.gradAttended, head);
  const Span<const float> values = headSpan(args.values, head);
  const Span<uint16_t> gradQuery = headSpan(args.gradQuery, head);
  const Span<uint16_t> gradKeyValue = headSpan(args.gradKeyValue, head);
  BackwardWave& own = shared.waves[wave];

  for (int e = tid; e < kGradPairValues; e += kGroupThreads) shared.gradPairs[e] = 0;
  for (int e = tid; e < kKeyRows * kKeyColumns; e += kGroupThreads) shared.gradKeys[e] = 0;
  if (tid < kSafetyRows) shared.gradSafety[tid] = 0;
  if (tid < kNoTerm) shared.gradTerms[tid] = 0;
  if (tid == 0) shared.next = 0;
  float longest[kAttentionSquares] = {};
  for (int taken = tid; taken < rows.count; taken += kGroupThreads) {
    const f32x4 squares =
        *placeOf<f32x4>(args.squares, (rows.at(taken) * shape.heads + head) * kAttentionSquares, bounds);
#pragma unroll
    for (int i = 0; i < 3; ++i) longest[i] = fmaxf(longest[i], squares[i]);
  }
  constexpr int kAhead = 4;  // 続けて読むクエリの数
  const int count = rows.count * kFixed;
  for (int first = tid; first < count; first += kAhead * kGroupThreads) {
    bf16x16 upstream[kAhead];
#pragma unroll
    for (int a = 0; a < kAhead; ++a) {
      const int item = min(first + a * kGroupThreads, count - 1);
      const uint32_t token = rows.at(item / kFixed) * kFixed + item % kFixed;
      upstream[a] = fragment(placeOf<uint16_t[kF]>(gradAttended, token * width, bounds)[0]);
    }
#pragma unroll
    for (int a = 0; a < kAhead; ++a) longest[3] = fmaxf(longest[3], squareSum(upstream[a]));
  }
  storeWaveMaxima(shared.longest[wave], longest, lane);
  buildTables(shared.tables, args.common, head, tid, bounds);
#pragma unroll
  for (int w = 0; w < kGroupWaves; ++w) {
#pragma unroll
    for (int i = 0; i < kAttentionSquares; ++i) longest[i] = fmaxf(longest[i], shared.longest[w][i]);
  }
  const Raises raises(longest, count);
  const float raisedQuery = ldexpf(1.0f, raises.query), raisedKey = ldexpf(1.0f, raises.key),
              raisedUpstream = ldexpf(1.0f, raises.upstream);
  const float scoreUpstream = ldexpf(1.0f, raises.score - kHalfExponent), raisedFloor = kHalfExponent / scale;
  // 積の結果を、元の大きさへ戻す係数。
  const float queryScale = ldexpf(shape.scale, -raises.score - raises.key);
  const float keyScale = ldexpf(shape.scale, -raises.score - raises.query);
  const float valueScale = ldexpf(1.0f, -kHalfExponent - raises.upstream);

  const uint32_t neighbor = neighborSelect(lane);
  // 隣の lane と持ち寄った後の、2 値の組 w の書き先。dSᵀ の行は 8·half + 2w + (lane & 1)、キーの組は column >> 1。
  const auto scorePlace = [&](int w) {
    return (scoreRow(8 * half + 2 * w + (lane & 1)) ^ static_cast<uint32_t>(16 * (column >> 3))) +
           4 * ((column >> 1) & 3);
  };
  const uint32_t scoreTargets[4] = {scorePlace(0), scorePlace(1), scorePlace(2), scorePlace(3)};
  const uint32_t scoreSource = scoreRow(column);

  for (int taken = takeRow(&shared.next, lane); taken < rows.count; taken = takeRow(&shared.next, lane)) {
    const int row = rows.at(taken);
    RowKeys keys(args.common, row, bounds);
    QueryTile tiles[kQueryTiles];
    bf16x16 query[kQueryTiles], upstream[kQueryTiles];
    f32x8 floors[kQueryTiles], outputs[kQueryTiles];
    KeyNote queryNotes[kQueryTiles];
    float* const shifts = reinterpret_cast<float*>(own.score);
    const auto load = [&](auto selected) {
      constexpr int q = decltype(selected)::value;
      const uint32_t token = keys.fixed + min(columnQuery(columnOfRow(q, column)), kFixed - 1);
      query[q] = fragment(placeOf<uint16_t[kF]>(queries, token * width, bounds)[0]);
      upstream[q] = fragment(placeOf<uint16_t[kF]>(gradAttended, token * width, bounds)[0]);
      floors[q] = loadLeading<elements(q)>(placeOf<float[elements(q)]>(
          args.floors, (row * shape.heads + head) * kAttentionFloors + firstColumn(q, half), bounds)[0]);
      outputs[q] = loadEight(placeOf<float[8]>(values, token * width + 8 * half, bounds)[0]);
      queryNotes[q] = KeyNote{*placeOf<uint32_t>(args.common.notes, token, bounds)};
    };
    load(std::integral_constant<int, 0>{});
    load(std::integral_constant<int, 1>{});
    if constexpr (kHalfLast) load(std::integral_constant<int, kQueryTiles - 1>{});
    // 三麻では 2 つ目のタイルの最後に、イベントが入り得る。
    LoadedKey next(args.common, keyValues, keys.fixed + column, keys.fixed + column, bounds);
    uint32_t nextRow = keys.fixed + kMatrixTile + column;
    if constexpr (kFixed < 2 * kMatrixTile) {
      nextRow = rowOf(args.common, args.common.contents, keys.at(kMatrixTile + column), bounds);
    }
    device::scheduleLoads();
    keys.settle();
    const auto prepare = [&](auto selected) {
      constexpr int q = decltype(selected)::value;
      QueryTile& tile = tiles[q];
      const int cell = columnOfRow(q, column);
      const bf16x16 gradient = scaledValues(upstream[q], scoreUpstream);
      tile.query = rowFragment<Bf16Fragment>(query[q]);
      tile.gradient = rowFragment<Bf16Fragment>(gradient);
#pragma unroll
      for (int v = 0; v < elements(q); ++v) floors[q][v] += raisedFloor;
      tile.floor = SumFragment(floors[q]);
      const u32x8 words = device::bits<u32x8>(gradient);
      float shift = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t word = half == 0 ? words[w] : words[4 + w];
        shift = fusedMultiplyAdd(lowFloat(word), outputs[q][2 * w], shift);
        shift = fusedMultiplyAdd(highFloat(word), outputs[q][2 * w + 1], shift);
      }
      shift += swapHalves(shift);
      own.query.template tile<q>().storeRows(scaledHalves(query[q], raisedQuery), lane);
      own.gradient.template tile<q>().storeRows(scaledHalves(upstream[q], raisedUpstream), lane);
      if (half == 0 && column < 2 * elements(q)) {
        shifts[cell] = -shift;
        stageSeatColumn(own.seats, shared.tables, queryNotes[q], cell);
#pragma unroll
        for (int seat = 0; seat < kOpponents; ++seat) {
          own.safety[seat][cell] = static_cast<uint8_t>(4 + queryNotes[q].safety(seat));
        }
      }
      tile.sum = SumFragment{};
    };
    prepare(std::integral_constant<int, 0>{});
    prepare(std::integral_constant<int, 1>{});
    if constexpr (kHalfLast) prepare(std::integral_constant<int, kQueryTiles - 1>{});
    waveSync();
    const auto loadShift = [&](auto selected) {
      constexpr int q = decltype(selected)::value;
      tiles[q].shift = SumFragment(loadLeading<elements(q)>(shifts + firstColumn(q, half)));
    };
    loadShift(std::integral_constant<int, 0>{});
    loadShift(std::integral_constant<int, 1>{});
    if constexpr (kHalfLast) loadShift(std::integral_constant<int, kQueryTiles - 1>{});
    waveSync();

    const int blocks = (keys.count + kMatrixTile - 1) / kMatrixTile;
    for (int block = 0; block < blocks; ++block) {
      const int index = kMatrixTile * block + column;
      const bool present = index < keys.count;
      const uint32_t place = next.place;
      const Bf16Fragment key = rowFragment<Bf16Fragment>(next.key), value = rowFragment<Bf16Fragment>(next.value);
      const KeyNote note = next.note;

      const float floor = present ? 0.0f : -INFINITY;
      const KeyPlaces places(note, half);
      const float* const keyRow = shared.tables.keys + note.key() * kKeyColumns;
      const float tileTerm = keyRow[0] + floor;
      float terms[3];
#pragma unroll
      for (int v = 0; v < 3; ++v) {
        terms[v] = keyRow[places.columns[v]] + floor;
        if (v > 0) terms[v] += shared.tables.terms[kRelationEntries * kSafetySegment + places.safety[v]];
      }
      const bool seat = opponentSeat(note.pair());
      const float* const pairs = seat ? own.seats[note.pair() - 2] : shared.tables.pairs + pairRow(note.pair());
      int64_t* const gradPairs = shared.gradPairs + gradPairRow(note.pair());
      own.key.storeColumns(scaledHalves(next.key, raisedKey), lane);
      waveSync();
      const Fp16Fragment keyT = own.key.fragment(column);

      SumFragment gradKey = {}, gradValue = {};
      float leading[3] = {}, rest = 0.0f;
      const auto accumulate = [&](auto selected) {
        constexpr int q = decltype(selected)::value;
        constexpr int kLive = elements(q);
        QueryTile& tile = tiles[q];
        f32x8 score(mma(tile.query, key, tile.floor));
        f32x8 product(mma(tile.gradient, value, tile.shift));
        if constexpr (q + 1 == kQueryTiles) {
          // キーとバリューを使い終わったので、次のタイルを読み始める。
          opaque(score);
          opaque(product);
          next = LoadedKey(args.common, keyValues, keys.at(index + kMatrixTile), nextRow, bounds);
          nextRow = rowOf(args.common, args.common.contents, keys.at(index + 2 * kMatrixTile), bounds);
          device::scheduleLoads();
        }
        const int first = firstColumn(q, half);
        float bias[kLive], probability[kLive], gradient[kLive];
#pragma unroll
        for (int v = 0; v < kLive; v += 4) {
          const f32x4 part = *reinterpret_cast<const f32x4*>(pairs + first + v);
#pragma unroll
          for (int i = 0; i < 4; ++i) bias[v + i] = part[i];
        }
#pragma unroll
        for (int v = 0; v < kLive; ++v) {
          const float term = q == 0 && v < 3 ? terms[v] : tileTerm;
          probability[v] = fastExp2(fusedMultiplyAdd(score[v], scale, bias[v] + term));
          gradient[v] = probability[v] * product[v];
        }
        const HalfPasses<kLive> weights(probability), scores(gradient);
        gradValue = multiplyPasses(own.gradient.template tile<q>().fragment(column), weights, gradValue);
        gradKey = multiplyPasses(own.query.template tile<q>().fragment(column), scores, gradKey);
        constexpr int kPasses = HalfPasses<kLive>::kPasses;
        Fp16Fragment turned[kPasses];
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            *reinterpret_cast<uint32_t*>(own.score + scoreTargets[w]) = joinNeighbors(scores.words[p][w], neighbor);
          }
          waveSync();
          turned[p] = sharedFragment<Fp16Fragment>(*reinterpret_cast<const u32x4*>(own.score + scoreSource),
                                                   *reinterpret_cast<const u32x4*>(own.score + (scoreSource ^ 16u)));
          waveSync();
        }
#pragma unroll
        for (int p = 0; p < kPasses; ++p) tile.sum = mma(keyT, turned[p], tile.sum);
        int64_t counts[kLive];
#pragma unroll
        for (int v = 0; v < kLive; ++v) {
          counts[v] = wideFixedPoint(gradient[v], 0);
          addShared(gradPairs + first + v, counts[v]);
          if (q == 0 && v < 3) {
            leading[v] = gradient[v];
          } else {
            rest += gradient[v];
          }
        }
        // 積の結果を使うのは、全てのタイルの後。使う所まで積を遅らせると、タイルごとの項を持ち続ける事になる。
        opaque(gradKey);
        opaque(gradValue);
        opaque(tile.sum);
        opaque(rest);
        // 席のキーは、始めのタイルだけにある。
        if (block == 0 && seat) {
          int rows[kLive];
#pragma unroll
          for (int v = 0; v < kLive; ++v) rows[v] = own.safety[note.pair() - 2][first + v];
#pragma unroll
          for (int v = 0; v < kLive; ++v) addShared(shared.gradSafety + rows[v], counts[v]);
        }
        device::scheduleLoads();
      };
      accumulate(std::integral_constant<int, 0>{});
      accumulate(std::integral_constant<int, 1>{});
      if constexpr (kHalfLast) accumulate(std::integral_constant<int, kQueryTiles - 1>{});

      int64_t counts[3];
#pragma unroll
      for (int v = 0; v < 3; ++v) counts[v] = wideFixedPoint(leading[v], 0);
      if (block <= kMixedBlock) {
#pragma unroll
        for (int v = 1; v < 3; ++v) addShared(shared.gradSafety + places.safety[v], counts[v]);
      }
      if (block >= kMixedBlock) {
        int64_t* const gradKeys = shared.gradKeys + note.key() * kKeyColumns;
        addShared(gradKeys, wideFixedPoint(rest, 0));
#pragma unroll
        for (int v = 0; v < 3; ++v) addShared(gradKeys + places.columns[v], counts[v]);
      }
      const f32x8 keySums(gradKey), valueSums(gradValue);
      if (present) {
        const uint32_t at = place * 2 * width + 8 * half;
        *placeOf<u32x4>(gradKeyValue, at, bounds) = packScaled(keySums, keyScale);
        *placeOf<u32x4>(gradKeyValue, at + width, bounds) = packScaled(valueSums, valueScale);
      }
    }
    waveSync();
#pragma unroll
    for (int q = 0; q < kQueryTiles; ++q) {
      const int index = columnQuery(columnOfColumn(q, column));
      f32x8 sum(tiles[q].sum);
      if (kHalfLast && q + 1 == kQueryTiles) {
#pragma unroll
        for (int v = 0; v < 8; ++v) sum[v] += exchange<4>(sum[v]);
      }
      if (index < kFixed && leads(q, column)) {
        const uint32_t at = (keys.fixed + index) * width + 8 * half;
        *placeOf<u32x4>(gradQuery, at, bounds) = packScaled(sum, queryScale);
      }
    }
    waveSync();
  }

  // 表の勾配を、ρ の行へ配る。牌のキーは keys の 1 つの行を引き、その勾配は、pairs の牌の行の和から、イベントの分を引いた物になる。
  shareLocalWrites();
  const auto scatter = [&](const int (&terms)[kRelationSegments], int64_t gradient) {
#pragma unroll
    for (int s = 0; s < kRelationSegments; ++s) {
      if (terms[s] < kNoTerm) addShared(shared.gradTerms + terms[s], gradient);
    }
  };
  for (int e = tid; e < kPairRows * kPairColumns; e += kGroupThreads) {
    const int pair = e / kPairColumns, cell = e % kPairColumns;
    const int query = columnQuery(cell);
    if (query >= kFixed) continue;
    int terms[kRelationSegments];
    pairTerms(pair, query, tileRelation(args.common, pair, query, bounds), terms);
    const int64_t gradient = shared.gradPairs[gradPairRow(pair) + cell];
    scatter(terms, gradient);
    if (pair < kLeadingTokens) continue;
    keyTerms(kTileKey, query == 0 ? 1 : query < kLeadingTokens ? 2 * query : 0, terms);
    scatter(terms, gradient);
  }
  for (int e = kFirstEventKey * kKeyColumns + tid; e < kKeyRows * kKeyColumns; e += kGroupThreads) {
    const int column = e % kKeyColumns;
    int terms[kRelationSegments];
    keyTerms(e / kKeyColumns, column, terms);
    scatter(terms, shared.gradKeys[e]);
    keyTerms(kTileKey, column < 2 ? column : column & ~1, terms);
    scatter(terms, -shared.gradKeys[e]);
  }
  if (tid < kRelationEntries) {
    addShared(shared.gradTerms + kRelationEntries * kSafetySegment + tid, shared.gradSafety[tid]);
  }
  shareLocalWrites();
  if (tid < kNoTerm) {
    const size_t at = static_cast<size_t>(tid) * shape.heads + head;
    addGlobal(args.gradTable.data + bounds.index(at, 1, args.gradTable.limit),
              ldexpf(static_cast<float>(shared.gradTerms[tid]), -32 - raises.score));
  }
  bounds.trap();
}

// ヘッドごとのワークグループの数の、GPU に依らない選び方。
constexpr int kForwardSplits = 18, kBackwardSplits = 12;

void check(const FixedAttention& d) {
  const int64_t tokens = static_cast<int64_t>(d.rows) * kFixed + d.events + d.repeated;
  if (d.rows <= 0 || d.events < d.contents || d.contents < d.repeated || d.repeated < 0 || d.heads != kHeads ||
      !(d.scale > 0.0f) || tokens * 2 * d.heads * kF * static_cast<int64_t>(sizeof(uint16_t)) > UINT32_MAX) {
    throw std::invalid_argument("invalid fixed attention " + std::to_string(d.rows) + " rows, " +
                                std::to_string(d.events) + " events, " + std::to_string(d.heads) + " heads");
  }
}

// 配列の要素の数。
struct FixedCounts {
  size_t fixed, tokens, contents, places, columns, squares, floors;

  explicit FixedCounts(const FixedAttention& d)
      : fixed(static_cast<size_t>(d.rows) * kFixed),
        tokens(fixed + d.events),
        contents(fixed + d.contents),
        places(tokens + d.repeated),
        columns(static_cast<size_t>(d.rows) * d.rowWidth),
        squares(static_cast<size_t>(d.rows) * d.heads * kAttentionSquares),
        floors(static_cast<size_t>(d.rows) * d.heads * kAttentionFloors) {}
};

FixedAttentionArgs commonArgs(const FixedAttention& d, const FixedAttentionArrays& a, int splits) {
  const FixedCounts n(d);
  const size_t width = static_cast<size_t>(d.heads) * kF;
  return {d,
          std::min(splits, d.rows),
          {a.query, n.fixed * width},
          {a.keyValue, n.contents * 2 * width},
          {a.notes, n.tokens},
          {a.rows, n.columns},
          {a.tileRelations, static_cast<size_t>(kTiles) * kTiles},
          {a.table, static_cast<size_t>(kNoTerm) * d.heads},
          {a.groups.contents, static_cast<size_t>(d.events)},
          {a.groups.places, static_cast<size_t>(d.events)}};
}

}  // namespace

void keyNotes(const FixedAttention& d, const RelationColumns& attributes, const uint8_t* relation, const int32_t* rows,
              uint32_t* notes, gpu::Stream stream) {
  check(d);
  const FixedCounts n(d);
  keyNoteKernel<<<dim3(d.rows), dim3(kNoteThreads), 0, stream>>>({{d.rows, kSeats, kTiles},
                                                                  attributes,
                                                                  d.rowWidth,
                                                                  d.firstEvent,
                                                                  d.eventCount,
                                                                  {relation, n.tokens * attributes.width},
                                                                  {rows, n.columns},
                                                                  {notes, n.tokens}});
  PRISM_GPU(gpu::lastError());
}

void fixedAttentionForward(const FixedAttention& d, const FixedAttentionArrays& arrays, uint16_t* attended,
                           const FixedAttentionValues& saved, gpu::Stream stream) {
  check(d);
  const FixedCounts n(d);
  const size_t outputs = n.fixed * d.heads * kF;
  static const int groups =
      gpu::filledGroups(fixedForwardKernel, kGroupThreads, sizeof(FixedForwardShared), kHeads, kForwardSplits * kHeads);
  const FixedAttentionArgs common = commonArgs(d, arrays, groups / kHeads);
  fixedForwardKernel<<<dim3(d.heads, common.splits), dim3(kGroupThreads), 0, stream>>>(
      {common, {attended, outputs}, {saved.values, outputs}, {saved.floors, n.floors}, {saved.squares, n.squares}});
  PRISM_GPU(gpu::lastError());
}

void fixedAttentionBackward(const FixedAttention& d, const FixedAttentionArrays& arrays,
                            const FixedAttentionBackward& g, gpu::Stream stream) {
  check(d);
  const FixedCounts n(d);
  const size_t outputs = n.fixed * d.heads * kF;
  static const int groups = gpu::filledGroups(fixedBackwardKernel, kGroupThreads, sizeof(FixedBackwardShared), kHeads,
                                              kBackwardSplits * kHeads);
  const FixedAttentionArgs common = commonArgs(d, arrays, groups / kHeads);
  const size_t sharedBytes = trainingSharedBytes<FixedBackwardShared>(fixedBackwardKernel);
  fixedBackwardKernel<<<dim3(d.heads, common.splits), dim3(kGroupThreads), sharedBytes, stream>>>(
      {common,
       {g.gradAttended, outputs},
       {g.saved.values, outputs},
       {g.saved.floors, n.floors},
       {g.saved.squares, n.squares},
       {g.gradQuery, outputs},
       {g.gradKeyValue, n.places * 2 * d.heads * kF},
       {g.gradTable, static_cast<size_t>(kNoTerm) * d.heads}});
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
