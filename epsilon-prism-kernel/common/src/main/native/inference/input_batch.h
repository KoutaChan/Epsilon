// 入力のバイト列の領域と、行・手・遷移の列。領域と列の順は、Java の InputBlob・RowColumn・ActionColumn と同じ。
#pragma once

#include "inference/int_reader.h"
#include "inference/relation_layout.h"
#include "inference/tokens.h"

namespace prism {

enum class Section : int {
  kRoundCategory,
  kRoundScalar,
  kSeatCategory,
  kSeatScalar,
  kTileCategory,
  kEventCategory,
  kEventScalar,
  kRelation,
  kTransitionCategory,
  kTransitionScalar,
  kTransitionCode,
  kDiscardExact,
  kActionColumn,
  kActionExact,
  kRowColumn,
  kCount
};
inline constexpr int kSections = static_cast<int>(Section::kCount);

// 行の表の列。
struct RowColumns {
  int firstEvent;
  int events;
  int firstAction;
  int actions;
  int firstTransition;
  int transitions;
};

// 手の表の列。
struct ActionColumns {
  int row;
  int firstTransition;
  int transitions;
  int role;
  int base;
  int representative;
};

// 遷移のカテゴリの列。
struct TransitionColumns {
  int callDiscard;  // 鳴いた後に捨てる牌
  int mainTile;
};

// 入力の領域の幅と、列の番号。
struct InputSchema {
  int seats;
  int tiles;
  int width[kSections];
  RowColumns row;
  ActionColumns action;
  RelationColumns relation;
  TransitionColumns transition;

  explicit InputSchema(IntReader& declaration);

  int widthOf(Section section) const { return width[static_cast<int>(section)]; }
};

// 1 回分の入力の個数と、領域の始まり（バイト）。
struct Batch {
  int rows;
  int events;
  int transitions;
  int actions;
  size_t bytes;
  size_t section[kSections];

  explicit Batch(IntReader& counts);

  // 領域の行の数。
  size_t items(const InputSchema& schema, Section of) const;
};

// 行の表 [行, 幅]。
struct RowTable {
  Span<const int32_t> cells;
  int width;
  RowColumns column;

  __device__ __forceinline__ int read(int row, int field, Bounds& bounds) const {
    return cells.data[bounds.index(static_cast<size_t>(row) * width + field, 1, cells.limit)];
  }

  // 遷移 t が属する行。rows 行から、行の最初の遷移を 2 分探索する。
  __device__ __forceinline__ int ofTransition(int t, int rows, Bounds& bounds) const {
    int low = 0;
    int high = rows - 1;
    while (low < high) {
      const int middle = (low + high + 1) >> 1;
      if (read(middle, column.firstTransition, bounds) <= t) {
        low = middle;
      } else {
        high = middle - 1;
      }
    }
    return low;
  }
};

// 手の表 [手, 幅]。
struct ActionTable {
  Span<const int32_t> cells;
  int width;
  ActionColumns column;

  __device__ __forceinline__ int read(int action, int field, Bounds& bounds) const {
    return cells.data[bounds.index(static_cast<size_t>(action) * width + field, 1, cells.limit)];
  }
};

// 遷移のカテゴリ [遷移, 幅]。
struct TransitionTable {
  Span<const uint8_t> cells;
  int width;
  TransitionColumns column;

  // 遷移 t の牌 τ。鳴いた後に捨てる牌、なければ主牌（番号 + 1。0 はなし）。
  __device__ __forceinline__ int tile(int t, Bounds& bounds) const {
    const size_t at = static_cast<size_t>(t) * width;
    const int afterCall = cells.data[bounds.index(at + column.callDiscard, 1, cells.limit)];
    const int primary = cells.data[bounds.index(at + column.mainTile, 1, cells.limit)];
    return afterCall > 0 ? afterCall : primary;
  }
};

// デバイスに写した 1 回分の入力。
class InputView {
 public:
  InputView(const InputSchema& schema, const Batch& batch, const uint8_t* data)
      : schema_(schema), batch_(batch), data_(data) {}

  const Batch& batch() const { return batch_; }
  const uint8_t* data() const { return data_; }
  TokenLayout tokens() const { return {batch_.rows, schema_.seats, schema_.tiles}; }
  int widthOf(Section section) const { return schema_.widthOf(section); }

  template <class T>
  Span<const T> span(Section section) const {
    const int s = static_cast<int>(section);
    return {reinterpret_cast<const T*>(data_ + batch_.section[s]), batch_.items(schema_, section) * schema_.width[s]};
  }

  RowTable rows() const { return {span<int32_t>(Section::kRowColumn), widthOf(Section::kRowColumn), schema_.row}; }
  ActionTable actions() const {
    return {span<int32_t>(Section::kActionColumn), widthOf(Section::kActionColumn), schema_.action};
  }
  TransitionTable transitions() const {
    return {span<uint8_t>(Section::kTransitionCategory), widthOf(Section::kTransitionCategory), schema_.transition};
  }

 private:
  const InputSchema& schema_;
  const Batch& batch_;
  const uint8_t* data_;
};

// 計画が 1 回に受け取る個数の上限。
struct Capacity {
  int rows;
  int events;
  int transitions;
  int actions;
  size_t bytes;

  explicit Capacity(IntReader& declaration);
  // 個数が上限に、領域が入力の中に収まることを確かめる。
  void check(const InputSchema& schema, const Batch& batch) const;
};

// 行の表が入力の中に収まり、手と遷移を行の順に隙間なく分けていることを確かめる。input はホストの入力。行ごとに visit(行, 行の列) を呼ぶ。
template <class Visit>
void checkRows(const InputSchema& schema, const Batch& batch, const void* input, Visit visit) {
  const auto* cells = reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(input) +
                                                       batch.section[static_cast<int>(Section::kRowColumn)]);
  const RowColumns& column = schema.row;
  int actions = 0;
  int transitions = 0;
  for (int row = 0; row < batch.rows; ++row, cells += schema.widthOf(Section::kRowColumn)) {
    const int firstEvent = cells[column.firstEvent];
    const int events = cells[column.events];
    if (firstEvent < 0 || events < 0 || firstEvent > batch.events || events > batch.events - firstEvent ||
        cells[column.firstAction] != actions || cells[column.actions] <= 0 ||
        cells[column.firstTransition] != transitions || cells[column.transitions] < 0) {
      throw std::invalid_argument("row " + std::to_string(row) + " does not follow the previous row of the batch");
    }
    actions += cells[column.actions];
    transitions += cells[column.transitions];
    visit(row, cells);
  }
  require(actions == batch.actions && transitions == batch.transitions, "the rows do not cover the batch");
}

}  // namespace prism
