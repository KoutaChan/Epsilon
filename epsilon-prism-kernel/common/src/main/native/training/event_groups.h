#pragma once

#include <cstdint>

#include "backend/runtime.h"

namespace prism::PRISM_RULE::training {

// 束のイベントを、中身（フィールドと数値）が同じ物どうしでまとめた番号。更新しないイベントの、埋め込み・キー・バリューと、その勾配は、中身ごとに 1 度だけ
// 計算する。2 つ以上のイベントが持つ中身を先に並べる。contents [イベント] は中身の番号。places [イベント] は、勾配を書く行で、1 つのイベントだけが持つ中身
// なら中身の番号、ほかは、中身の数の後に、中身ごとに続けて並ぶ。starts [2 つ以上のイベントが持つ中身の数 + 1] は、その行の、中身ごとの始まり。
struct EventGroups {
  const int32_t *contents, *places, *starts;
};

struct TrunkShape;

// 中身ごとに 1 度だけ計算するイベントの、逆伝播の続き。addRepeatedRows は、BF16 の列 rows [events + repeated, width] の、2 つ以上のイベントが持つ
// 中身の行に、イベントごとの行の和を書く（EventGroups）。addRepeatedMean は、中身を 1 つずつ数えて averaged で割った入力 rows [contents, width] の始めの
// inputs 列の平均に、同じ中身の 2 つ目からのイベントの分を足す。mean が null なら何もしない。
void addRepeatedRows(const TrunkShape& shape, const EventGroups& groups, int width, uint16_t* rows, gpu::Stream stream);
void addRepeatedMean(const TrunkShape& shape, const EventGroups& groups, const uint16_t* rows, int width, int inputs,
                     int averaged, float* mean, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
