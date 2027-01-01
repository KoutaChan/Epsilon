#pragma once

#include <cstdint>

#include "backend/runtime.h"
#include "training/adam_step.h"

namespace prism::PRISM_RULE::training {

// 主軸の座標で進める行列の区画。値はどれも、列の中の要素の番号か数。
struct AxisBlock {
  int weight, stride;  // 重みの列の中の始まりと、行の間の要素の数
  int rows, columns;
  int moment;       // モーメント・学習率・途中の値の列の中の始まり
  int left, right;  // 主軸と二乗平均の列の中の、出力の側と入力の側の始まり
  int offset;       // 偏りの項の、重みの列の中の始まり。無ければ -1
  int center;       // 入力の平均の始まり。偏りの項が無ければ -1
  int scale;        // 列の倍率の始まり
};

// ウェーブ 1 つが受け持つ、区画の中の範囲の始まり。side は二乗平均だけが使い、0 なら出力の側、1 なら入力の側。
struct AxisTile {
  int block, row, column, side;
};

// tiles は区画の範囲、flips は転置した区画の範囲、squares は二乗平均の範囲の数。並べ替えた列の先頭 turned 個が主軸で進む重みで、続きは元の座標で
// 進む。
struct AxisCounts {
  int tiles, flips, squares, turned, total;
};

// gradient・weights・rounded は全テンソルをつないだ列、first・second・rates・order と、途中の値の work・turned は、区画の順に並べ替えた列。
// bases は主軸、means は主軸を求めるための二乗平均、centers は入力の平均、scales は列の倍率。shifts は、重みの列と同じ並びの、偏りの項から
// 引く値の置き場で、普段は 0。
struct AxisArrays {
  const AxisBlock* blocks;
  const AxisTile *tiles, *flips, *squares;
  float *gradient, *weights;
  uint16_t* rounded;
  const float *centers, *scales, *bases;
  float *means, *first, *second;
  const float* rates;
  float *work, *turned, *shifts;
  const int32_t* order;
};

// 行列を主軸の座標で、ほかの重みを元の座標で、Adam で 1 歩進める。keep が 0 以上なら、先に主軸を求めるための二乗平均へ勾配を足す。
void axisStep(const AxisCounts& counts, const AdamStep& step, float keep, const AxisArrays& arrays, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::training
