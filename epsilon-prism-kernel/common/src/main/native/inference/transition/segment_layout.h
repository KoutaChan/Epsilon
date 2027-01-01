// 牌のキーに付く、区分のコードの置き場所。
//
// 遷移のコードの行には、固定のトークンごとの基本のコードの後に、牌ごとの区分のコードが、区分の順に続く。区分ごとに、コードから引く補正の表の行の範囲を
// 分ける。
#pragma once

#include "inference/int_reader.h"

namespace prism {

inline constexpr int kMaxSegments = 6;

struct SegmentSpan {
  int32_t column;    // 区分のコードの、最初の牌の列
  int32_t firstRow;  // 補正の表の、区分の最初の行
  int32_t rows;      // コードの種類の数
};

struct SegmentLayout {
  int32_t codeWidth = 0;  // 遷移 1 つのコードの数
  int32_t tableRows = 0;
  int32_t count = 0;
  SegmentSpan spans[kMaxSegments]{};

  SegmentLayout() = default;
  // 区分の数と、区分ごとのコードの種類の数を読む。
  SegmentLayout(IntReader& declaration, int fixed, int tiles) {
    count = declaration.read(0, kMaxSegments, "the number of key code segments");
    for (int i = 0; i < count; ++i) {
      const int rows = declaration.read(1, 256, "the number of codes of a segment");
      spans[i] = {fixed + i * tiles, tableRows, rows};
      tableRows += rows;
    }
    codeWidth = fixed + count * tiles;
  }
};

}  // namespace prism
