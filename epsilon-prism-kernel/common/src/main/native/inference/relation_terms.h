// トークンの対（クエリ i、キー j）の、関係のバイアスのコード。区分 s のコード c は、ρ の行 16s + c を引く。属性の値は入力のまま（0 はなし、番号は
// 番号 + 1）。型は 0 が局、1 が席、2 が牌、3 がイベント。
//
//   0 型の対:       4·型(i) + 型(j)
//   1・2 牌:        両方に牌があり、牌の関係の種類 c が 15 未満なら区分 1 に c + 1、15 以上なら区分 2 に c − 14
//   3 席:           両方に持ち主がいれば 1 + (持ち主(j) − 持ち主(i) + S) mod S、j だけなら S + 持ち主(j)、i だけなら 2S + 持ち主(i)
//                   （S は席の数）
//   4 立直:         キーがイベント: 1 + 前後(番号(j), 立直(j)) + 4·[最後の打牌(i) > 0 かつ 番号(j) > 最後の打牌(i)]
//                   クエリがイベントでキーが席: 9 + 前後(番号(i), 立直(j))。前後は、立直なし 0、宣言より前 1、宣言 2、宣言より後 3
//   5 時間:         両方がイベント: 5 + 符号(δ)·段(|δ|)（δ = 番号(j) − 番号(i)。段は 1・2・4・8 のうち |δ| 以下のものの数）
//                   クエリがイベントでなくキーがイベント: 10 + [d ≥ 5] + [d ≥ 9] + [d ≥ 17]（d = 番号(局) − 番号(j)）
//   6 繋がり・安全: 両方がイベント: i の繋がりが j なら 1、そうでなく j の繋がりが i なら 2
//                   席 → 牌で席が相手: 3 + その相手から見た牌の安全度、牌 → 席で席が相手: 7 + その相手から見た牌の安全度
//
// 行のトークンごとに属性を 3 ワード（RelationToken）に詰め、対のコードを、2 つのトークンのワードと牌の関係の種類から、選択だけで作る。キーの側だけで
// 決まる前後と時間の段は、トークンのワードに入れておく。
#pragma once

#include "backend/device.h"
#include "inference/relation_layout.h"

namespace prism {

inline constexpr int kTileRelationFirstHalf = kRelationEntries - 1;  // 区分 1 に入る、牌の関係の種類の数

// 立直との前後: 立直なし 0、宣言より前 1、宣言 2、宣言より後 3。
__device__ __forceinline__ int phaseRelativeToRiichi(int number, int riichi) {
  return riichi > 0 ? (number >= riichi) + (number > riichi) + 1 : 0;
}

// 1 トークンの属性を詰めた 3 ワード（行ごとに 1 回作る。フィールドは属性のバイトそのままか、キーの側だけで決まる値）:
//   a: 牌（bit 0〜7）、持ち主（8〜15）、型（16〜17）、前後(番号, 立直)（18〜19）、時間の段 [d ≥ 5] + [d ≥ 9] + [d ≥ 17]（20〜21、
//      d = 番号(局) − 番号）
//   b: 番号（0〜7）、最後の打牌（8〜15）、立直（16〜23）、繋がり（24〜31）
//   c: 相手 o（持ち主 2 + o）から見た牌の安全度をバイト o に置く（安全度の列のない相手は 0）
struct RelationToken {
  uint32_t a;
  uint32_t b;
  uint32_t c;

  __device__ __forceinline__ int tile() const { return static_cast<int>(a & 0xffu); }
  __device__ __forceinline__ int owner() const { return static_cast<int>((a >> 8) & 0xffu); }
  __device__ __forceinline__ int type() const { return static_cast<int>((a >> 16) & 3u); }
  __device__ __forceinline__ int phase() const { return static_cast<int>((a >> 18) & 3u); }
  __device__ __forceinline__ int ageStep() const { return static_cast<int>((a >> 20) & 3u); }
  __device__ __forceinline__ int event() const { return static_cast<int>(b & 0xffu); }
  __device__ __forceinline__ int lastDiscard() const { return static_cast<int>((b >> 8) & 0xffu); }
  __device__ __forceinline__ int riichi() const { return static_cast<int>((b >> 16) & 0xffu); }
  __device__ __forceinline__ int link() const { return static_cast<int>(b >> 24); }

  // 牌の関係の表の行・列の番号（牌がなければ 0 を引くが、その種類は区分 1・2 の式が捨てる）。
  __device__ __forceinline__ int tileIndex() const { return tile() > 0 ? tile() - 1 : 0; }

  // 席 owner から見たこの牌の安全度（owner が相手でなければ 0）。
  __device__ __forceinline__ int safetyFrom(int owner) const {
    const int opponent = owner - 2;
    return opponent >= 0 && opponent < kRelationOpponents ? static_cast<int>((c >> (8 * opponent)) & 0xffu) : 0;
  }
};

// トークンのワードを作る。attributes はそのトークンの属性の行（列は c のとおり。パディングの位置は全て 0）、type は位置の型、now は
// 行の局のトークンの番号。
__device__ __forceinline__ RelationToken relationToken(int type, const uint8_t* attributes, int now,
                                                       const RelationColumns& c) {
  const int event = attributes[c.event];
  const int riichi = attributes[c.riichi];
  const int age = now - event;
  const uint32_t ageStep = (age >= 5) + (age >= 9) + (age >= 17);
  uint32_t safety = 0;
#pragma unroll
  for (int opponent = 0; opponent < kRelationOpponents; ++opponent) {
    if (opponent < c.safeties) {
      safety |= static_cast<uint32_t>(attributes[c.safety + opponent]) << (8 * opponent);
    }
  }
  RelationToken token;
  token.a = static_cast<uint32_t>(attributes[c.tile]) | static_cast<uint32_t>(attributes[c.owner]) << 8 |
            static_cast<uint32_t>(type) << 16 | static_cast<uint32_t>(phaseRelativeToRiichi(event, riichi)) << 18 |
            ageStep << 20;
  token.b = static_cast<uint32_t>(event) | static_cast<uint32_t>(attributes[c.lastDiscard]) << 8 |
            static_cast<uint32_t>(riichi) << 16 | static_cast<uint32_t>(attributes[c.link]) << 24;
  token.c = safety;
  return token;
}

#if PRISM_CHECKED
// 範囲外の牌を検出したら、検査結果を通知するまで牌の関係の表の先頭を参照する。
__device__ __forceinline__ void checkRelationTile(RelationToken& token, int tiles, Bounds& bounds) {
  constexpr uint32_t kTileMask = 0xffu;
  const auto tile = bounds.index(token.a & kTileMask, 1, static_cast<size_t>(tiles) + 1);
  token.a = (token.a & ~kTileMask) | static_cast<uint32_t>(tile);
}
#endif

// イベントのトークンの型。
inline constexpr int kEventType = 3;

// 続きのトークンの型のそろい方。FIXED は局・席・牌だけ、EVENT はイベントだけ、MIXED はどちらもありうる。
enum class BlockKind { FIXED, MIXED, EVENT };

// 対（クエリ q、キー k）の区分ごとのコードを segments に書く。relation は牌の関係の種類 tileRelation[q.tileIndex()·tiles + k.tileIndex()]、
// seats は席の数 S。Query・Key で型のそろい方が分かれば、0 と決まる項をコンパイル時に落とす（コードは MIXED の時と同じ）。
template <BlockKind Query, BlockKind Key>
__device__ __forceinline__ void relationSegments(const RelationToken& q, const RelationToken& k, int relation,
                                                 int seats, int (&segments)[kRelationSegments]) {
  const int typeQ = Query == BlockKind::EVENT ? kEventType : q.type();
  const int typeK = Key == BlockKind::EVENT ? kEventType : k.type();
  segments[0] = 4 * typeQ + typeK;

  const bool bothTiles = q.tile() > 0 && k.tile() > 0;
  segments[1] = bothTiles && relation < kTileRelationFirstHalf ? relation + 1 : 0;
  segments[2] = bothTiles && relation >= kTileRelationFirstHalf ? relation - (kTileRelationFirstHalf - 1) : 0;

  // 後の選択ほど優先する: i だけ、j だけ、両方の順に上書きする。持ち主は 1〜S なので、両方にいるときの差 + S は 1〜2S − 1 になり、
  // mod S は S 以上なら S を引くだけで済む（割り算を作らない）。
  const int ownerQ = q.owner();
  const int ownerK = k.owner();
  const int turn = ownerK - ownerQ + seats;
  int seat = ownerQ > 0 ? ownerQ + 2 * seats : 0;
  seat = ownerK > 0 ? ownerK + seats : seat;
  seat = ownerQ > 0 && ownerK > 0 ? (turn >= seats ? turn - seats : turn) + 1 : seat;
  segments[3] = seat;

  const int eventQ = q.event();
  const int eventK = k.event();
  const bool keyEvent = Key == BlockKind::MIXED ? typeK == kEventType : Key == BlockKind::EVENT;
  const bool queryEvent = Query == BlockKind::MIXED ? typeQ == kEventType : Query == BlockKind::EVENT;
  const int lastDiscardQ = q.lastDiscard();
  const bool afterDiscard = lastDiscardQ > 0 && eventK > lastDiscardQ;
  segments[4] = (keyEvent ? k.phase() + 1 + 4 * afterDiscard : 0) +
                (queryEvent && typeK == 1 ? phaseRelativeToRiichi(eventQ, k.riichi()) + 9 : 0);

  const bool bothEvents = queryEvent && keyEvent;
  const int delta = eventK - eventQ;
  const int magnitude = delta < 0 ? -delta : delta;
  const int step = (magnitude >= 1) + (magnitude >= 2) + (magnitude >= 4) + (magnitude >= 8);
  const int sign = (delta > 0) - (delta < 0);
  segments[5] = (bothEvents ? sign * step + 5 : 0) + (!queryEvent && keyEvent ? 10 + k.ageStep() : 0);

  const int linkQ = q.link();
  const int linkK = k.link();
  const bool forward = linkQ > 0 && linkQ == eventK;
  const bool backward = linkK > 0 && linkK == eventQ && !forward;
  const int link = bothEvents ? (forward ? 1 : 0) + (backward ? 2 : 0) : 0;
  const bool seatToTile = typeQ == 1 && typeK == 2 && ownerQ > 1;
  const bool tileToSeat = typeQ == 2 && typeK == 1 && ownerK > 1;
  segments[6] = link + (seatToTile ? k.safetyFrom(ownerQ) + 3 : 0) + (tileToSeat ? q.safetyFrom(ownerK) + 7 : 0);
}

// 区分のコードを 1 ワードに詰める（区分 s は bit 4s から 4 bit）。
__device__ __forceinline__ uint32_t packCode(const int (&segments)[kRelationSegments]) {
  uint32_t code = 0;
#pragma unroll
  for (int s = 0; s < kRelationSegments; ++s) {
    code |= static_cast<uint32_t>(segments[s]) << (4 * s);
  }
  return code;
}

}  // namespace prism
