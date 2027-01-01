#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "inference/relation_layout.h"
#include "training/board_mixing.h"
#include "training/event_groups.h"
#include "training/tensors.h"

namespace prism::PRISM_RULE::training {

// 幹のトークンの型（局・席・牌・イベントの順）の数と、型ごとのフィールドの数の上限。
constexpr int kTokenTypes = 4;
constexpr int kMaxTokenFields = 24;
// 最初の層より前の盤の段の数と、層の数の上限。
constexpr int kEntryStages = 2;
constexpr int kMaxTrunkLayers = 4;

// 1 つの型のトークンの入力の並べ方。埋め込むフィールドの表の行（dimension 成分ずつ）、数値のまま使うフィールド（units で割った値）、数値の配列
// の順に並ぶ。固定のトークンは、行ごとに first 番目から perRow 個が続く。イベントは perRow が 0。
struct TokenFields {
  int perRow, first;
  int width, scalars;  // フィールドと数値の配列の幅
  int dimension, tableRows, embedded, dense;
  int embeddedColumns[kMaxTokenFields], offsets[kMaxTokenFields];
  int denseColumns[kMaxTokenFields], units[kMaxTokenFields];
};

// 幹の形。longest は最も長い行のトークンの数、events はイベントの数の合計。contents は違う中身のイベントの数、repeated は、そのうち 2 つ以上の
// イベントが持つ物の数（EventGroups）。どの層もイベントを埋め込みのまま読む。raw は
// 入口の盤の段の、入力の列から作る成分の数。river は、河の盤を候補の層が読む幅。
struct TrunkShape {
  int rows, fixed, events, contents, repeated, longest;
  int layers, heads, ffn;
  int reserved;                          // JNI とカーネルで後続の位置を固定する。常に 0。
  int segments, entries;                 // 関係の表の区分と、区分ごとの行の数
  int rowWidth, firstEvent, eventCount;  // 行の列の幅と、イベントの始まり・イベントの数の列
  int sets, raw;
  BoardColumns columns;
  RelationColumns relation;
  TokenFields tokens[kTokenTypes];
  int river;
};

// 盤の段の重み。フラグメントの順の写し weight と、転置した行列の写し turned、勾配の書き先。
struct BoardWeight {
  const uint16_t *weight, *turned;
  float* gradient;
};

struct BoardParameters {
  BoardWeight down, mix, up;
  ParameterArray gain;
};

// 層のパラメーター。qkv の入力の平均は、q の側と k・v の側で別に測る。
struct EncoderParameters {
  LinearLayer qkv, output, up, down;
  float* centerKeyValue;
  ParameterArray attentionGain, relation, gain;
};

struct TokenParameters {
  LinearLayer project;
  ParameterArray table;
};

// 河の盤を作り、牌と相手の席へ足す段のパラメーター。near は、近くの牌の組ごとの和を読む射影 [kRiverCell, 組·38] の、フラグメントの順の写し weight と、
// 転置した行列の写し turned。どちらも、組の中のイベントの列の分と牌の列の分を、別の写しにして続けて置く。
struct RiverParameters {
  LinearLayer entry, shared, seat, round, tileOutput, seatOutput, near;
  ParameterArray eventNorm, tileNorm, seatNorm, roundNorm;
};

// 幹のパラメーター。盤の段は入口の 2 つから、層と層の後の段は前から順に並べ、残りは null。
struct TrunkParameters {
  TokenParameters tokens[kTokenTypes];
  BoardParameters boards[kEntryStages + kMaxTrunkLayers];
  EncoderParameters layers[kMaxTrunkLayers];
  ParameterArray gain;
  RiverParameters river;
};

// 幹の入力。categories は型ごとの [トークン, width]（U8）、scalars は [トークン, scalars]（BF16。無い型は null）で、イベントの型では、トークンの
// 代わりに中身を並べる。relation は関係の属性 [トークン, relation.width]（U8）、rows は行の列 [rows, rowWidth]。tileRelations は牌どうしの関係の
// 種類 [tiles, tiles]。
struct TrunkInputs {
  const uint8_t* categories[kTokenTypes];
  const uint16_t* scalars[kTokenTypes];
  const uint8_t* relation;
  const int32_t *rows, *tileRelations;
  EventGroups groups;
  BoardNeighbors neighbors;
  RiverCells river;
};

// 入力から、固定のトークンの状態 [rows, fixed, 256]（BF16）を作る幹。saved と scratch は trunkMemory の大きさの領域。逆伝播は、状態の勾配から、
// パラメーターの勾配を書き先の値に足す。
LayerMemory trunkMemory(const TrunkShape& shape);
void trunkForward(const TrunkShape& shape, float epsilon, float scale, const TrunkParameters& parameters,
                  const TrunkInputs& inputs, void* saved, uint16_t* states, gpu::Stream stream);
void trunkBackward(const TrunkShape& shape, float epsilon, float scale, const TrunkParameters& parameters,
                   const TrunkInputs& inputs, void* saved, void* scratch, const uint16_t* gradStates,
                   gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
