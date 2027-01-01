// 全てのキーとバリューを層ごとに置く表。前の行はイベントの分で、提出をまたいで使い回す。その後ろに、局・席・牌の分を [行, F] の順に提出ごとに書く。
//
// どの層もイベントを更新しないので、イベントのキーとバリューは、埋め込みが読むイベントの列だけで決まる。列の値の組から 1 対 1 に決まる番号で行を引く。
// 提出の始めに全てのイベントの行を決め、表になかったイベントを並べる。埋め込みと launchEventKeyValues が並べた分だけを計算して行へ書き、
// Attention は行から読む。同じ番号のイベントの値はいつ計算してもビットまで同じなので、答えは使い回しに依らない。
//
// 行の印は [番号 | 最後に使った提出] の 64 bit。番号から決まる組の中に同じ番号がなければ、最も長く使っていない行を替える。今の提出が使う行は
// 替えないので、提出の間は行の中身が変わらない。
#pragma once

#include "inference/device_memory.h"
#include "inference/embedding.h"
#include "inference/input_batch.h"
#include "inference/rule.h"
#include "inference/width.h"

namespace prism::PRISM_RULE::transition {

// 表になかったイベント。event は入力の中の番号、row はキーとバリューを書く表の行。
struct MissingEvent {
  int event;
  int row;
};

// 計算するイベントの並び。数はデバイスにある。
struct MissingEvents {
  const int* count;
  Span<const MissingEvent> events;
};

// イベントの番号 = Σ カテゴリの列·掛け数 + Σ 数値の列の BF16 の 16 bit·掛け数。
struct EventNumber {
  static constexpr int kCategories = 16;
  static constexpr int kScalars = 2;
  int categories = 0;
  int scalars = 0;
  int submissionBits = 0;  // 行の印のうち、番号の下に置く提出の番号の幅。0 なら番号が印に収まらず、行を使い回さない
  int category[kCategories]{};
  int scalar[kScalars]{};
  unsigned long long categoryScale[kCategories]{};
  unsigned long long scalarScale[kScalars]{};

  EventNumber() = default;
  // 埋め込みが読む列から、番号の作り方を決める。
  explicit EventNumber(const EmbeddingSpec& spec);
};

class EventTable {
 public:
  // events と rows は、1 回の提出のイベントと行の数の上限。
  EventTable(const EmbeddingSpec& spec, int events, int rows, int layers);

  // 全ての行を空ける。重みを替えた時と、行を書き終えないまま提出が失敗した時に呼ぶ。
  void discard() { submission_ = 0; }
  // 入力のイベントの行を決める。
  void find(const InputView& input, gpu::Stream stream);
  // 直前の find が決めた、イベントごとの行と、表になかったイベントの並び。
  Span<const int> rows() const { return rows_.span(); }
  MissingEvents missing() const { return {missingCounts_.data() + submission_ % 2, missing_.span()}; }
  // 層のキーとバリュー [行, 2A]。局・席・牌の行は firstFixed() から続く。
  Span<uint16_t> keyValues(int layer) const {
    const size_t elements = keyValues_.count() / layers_;
    return {keyValues_.data() + layer * elements, elements};
  }
  Span<uint16_t> fixedKeyValues(int layer) const {
    return keyValues(layer).from(static_cast<size_t>(capacity_) * 2 * kAttention);
  }
  int firstFixed() const { return capacity_; }

 private:
  int layers_;
  int capacity_;  // イベントの行の数（2 の冪）
  EventNumber number_;
  unsigned submission_ = 0;  // 直前の提出の番号。0 なら、次の提出の前に全ての行を空ける
  DeviceArray<uint16_t> keyValues_;
  DeviceArray<unsigned long long> marks_;
  DeviceArray<int> missingCounts_;  // 提出の番号の偶奇ごとの、表になかったイベントの数
  DeviceArray<int> rows_;
  DeviceArray<MissingEvent> missing_;
};

}  // namespace prism::PRISM_RULE::transition
