// 局・席・牌だけをクエリに、行の全てのトークンをキーにする Attention。キーとバリューは表（event_table.h）から読む。
//
//   ℓ_ij = (q_i·k_j)·scale + Σ_s ρ[16s + c_s(i, j)]、o_i = Σ_j softmax_j(ℓ_i) v_j
//
// 局・席・牌の属性は、牌の安全度のほかは、どの行でも同じになる。関係の項の和を、次の 3 つに分ける。
//
//   Σ_s ρ[16s + c_s(i, j)] = bias[行(i の種類, j), i] + t(j) + 安全度の項（牌のクエリと、相手の席のキーの対だけ）
//
//   bias  重みだけで決まる表。行は、クエリの種類（局、それぞれの席、牌）ごとに、キーの組を分ける。牌どうしの関係の種類は、色を入れ替えても変わらないので、
//         牌は、その牌のトークンの位置で表す。
//   t     イベントのキーの持ち主・立直との前後・時間の段で決まり、クエリに依らない。ほかのキーでは 0。係数 e^t を、キーのバリューと、確率の和に掛ける。
//
// 重みを公開するときに層とヘッドごとの表を、提出ごとに、行のキーがどの行と項を引くか（キーの印）を作る。
#pragma once

#include "inference/input_batch.h"
#include "inference/rule.h"

namespace prism::PRISM_RULE::transition {

inline constexpr int kFirstTile = 1 + kSeats;
inline constexpr int kKeyTile = 16;  // タイルのキーの数
inline constexpr int kKeyTiles = kMaxRowTokens / kKeyTile;
inline constexpr int kKinds = 1 + kSeats + 1;  // クエリの種類: 局、それぞれの席、牌

// bias の行。どの種類のクエリでも、局と席のキーは、その位置の行を引く。
// 局のクエリ: 牌のキーと、イベントのキー。
inline constexpr int kNowTileRow = kFirstTile;
inline constexpr int kNowEventRow = kNowTileRow + 1;
// 席のクエリ: 牌のキーは、席から見た安全度ごと。イベントのキーは、持ち主 × 席の最後の打牌の前か、後の立直との前後。
inline constexpr int kSafeties = 4;
inline constexpr int kSeatEventRow = kFirstTile + kSafeties;
// 牌のクエリ: 牌のあるキーは、その牌のトークンの位置。牌の無いイベントは最後の行。
inline constexpr int kNoTileRow = kFixed;
inline constexpr int kBiasRows = kNoTileRow + 1;
inline constexpr int kBiasColumns = (kFixed + 15) / 16 * 16;

// キーだけで決まる項の番号。イベントは、持ち主 × 立直との前後 × 時間の段。
inline constexpr int kOwners = kSeats + 1;
inline constexpr int kPhases = 4;
inline constexpr int kAges = 4;
inline constexpr int kUnitFactor = kOwners * kPhases * kAges;  // 局・席・牌のキー
inline constexpr int kNoFactor = kUnitFactor + 1;              // 行の外のキー
static_assert(kSeatEventRow + kOwners * (1 + kPhases) <= kBiasRows, "the seat rows fit the table");

// 層とヘッドごとの表。bias と安全度の項は scale で割った値。
struct alignas(16) HeadTables {
  float bias[kBiasRows][kBiasColumns];
  uint32_t factor[kNoFactor + 1];  // e^t を 2 の冪で割って 1 以下にした値。同じ FP16 を 2 つ並べる
  float safety[kSafeties + 1];     // 最後は、項の無い対の 0
};

// キーのタイル 1 つの印。row と factor は、キー 2v + half を v + 8·half 番目に置く。
struct alignas(16) KeyTileNotes {
  uint16_t row[kKinds][kKeyTile];  // クエリの種類ごとの、bias の行の位置（バイト）
  uint16_t factor[kKeyTile];
  uint32_t source[kKeyTile];  // キーとバリューの表の行
};

// 1 行のキーの印。
struct alignas(16) RowNotes {
  // lane が、先頭のキーのタイルの要素 1・2 に足す安全度の項の番号。クエリのタイル q は、2q 番目と 2q + 1 番目。
  uint8_t safety[kWave][8];
  int tiles;  // キーのタイルの数
  KeyTileNotes keys[kKeyTiles];
};

struct HeadTableArgs {
  Span<const float> rho;             // [関係の行, ヘッド]
  Span<const uint8_t> tileRelation;  // [牌²]
  Span<HeadTables> tables;           // [ヘッド]
  int heads;
  float scale;
};

struct KeyNoteArgs {
  Span<const uint8_t> relation;  // 関係の属性 [トークン, 幅]
  RelationColumns columns;
  RowTable rows;
  Span<const int> eventRows;  // イベントごとの、キーとバリューの表の行
  Span<RowNotes> notes;       // [行]
  TokenLayout layout;
  int firstFixed;  // キーとバリューの表で、局・席・牌の行が始まる位置。行の順に [行, F]
};

struct AttentionArgs {
  Span<const uint16_t> query;     // [行, F, A]
  Span<const uint16_t> keyValue;  // キーとバリューの表 [表の行, 2A]
  Span<const RowNotes> notes;     // [行]
  Span<const HeadTables> tables;  // [ヘッド]
  Span<uint16_t> output;          // [トークン, A]
  TokenLayout layout;
  float scale;
};

void launchHeadTables(const HeadTableArgs& args, gpu::Stream stream);
void launchKeyNotes(const KeyNoteArgs& args, gpu::Stream stream);
void launchAttention(const AttentionArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
