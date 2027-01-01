#include "inference/input_batch.h"

#include <climits>

namespace prism {

InputSchema::InputSchema(IntReader& declaration) {
  seats = declaration.read(3, 4, "the number of seats");
  tiles = declaration.read(1, 34, "the number of tiles");
  for (int& columns : width) columns = declaration.read(0, 255, "the width of an input section");
  const auto column = [&](Section section) { return declaration.read(0, widthOf(section) - 1, "an input column"); };
  for (int* field :
       {&row.firstEvent, &row.events, &row.firstAction, &row.actions, &row.firstTransition, &row.transitions}) {
    *field = column(Section::kRowColumn);
  }
  for (int* field : {&action.row, &action.firstTransition, &action.transitions, &action.role, &action.base,
                     &action.representative}) {
    *field = column(Section::kActionColumn);
  }
  relation.width = widthOf(Section::kRelation);
  for (int* field : {&relation.tile, &relation.owner, &relation.event, &relation.riichi, &relation.lastDiscard,
                     &relation.link, &relation.safety}) {
    *field = column(Section::kRelation);
  }
  relation.safeties = seats - 1;
  require(relation.safety + relation.safeties <= relation.width && relation.width <= kMaxAttributes,
          "the relation attributes do not fit their section");
  transition.callDiscard = column(Section::kTransitionCategory);
  transition.mainTile = column(Section::kTransitionCategory);
}

namespace {

size_t elementBytes(Section section) {
  switch (section) {
    case Section::kRoundScalar:
    case Section::kSeatScalar:
    case Section::kEventScalar:
    case Section::kTransitionScalar:
      return sizeof(uint16_t);
    case Section::kDiscardExact:
    case Section::kActionExact:
      return sizeof(float);
    case Section::kActionColumn:
    case Section::kRowColumn:
      return sizeof(int32_t);
    default:
      return sizeof(uint8_t);
  }
}

}  // namespace

Batch::Batch(IntReader& counts)
    : rows(counts.read(0, INT_MAX, "the rows of a batch")),
      events(counts.read(0, INT_MAX, "the events of a batch")),
      transitions(counts.read(0, INT_MAX, "the transitions of a batch")),
      actions(counts.read(0, INT_MAX, "the actions of a batch")),
      bytes(counts.read(0, INT_MAX, "the input bytes of a batch")) {
  for (size_t& start : section) start = counts.read(0, INT_MAX, "the start of an input section");
}

size_t Batch::items(const InputSchema& schema, Section of) const {
  switch (of) {
    case Section::kRoundCategory:
    case Section::kRoundScalar:
    case Section::kRowColumn:
      return rows;
    case Section::kSeatCategory:
    case Section::kSeatScalar:
      return static_cast<size_t>(rows) * schema.seats;
    case Section::kTileCategory:
      return static_cast<size_t>(rows) * schema.tiles;
    case Section::kEventCategory:
    case Section::kEventScalar:
      return events;
    case Section::kRelation:
      return static_cast<size_t>(rows) * TokenLayout{rows, schema.seats, schema.tiles}.fixed() + events;
    case Section::kTransitionCategory:
    case Section::kTransitionScalar:
    case Section::kTransitionCode:
    case Section::kDiscardExact:
      return transitions;
    case Section::kActionColumn:
    case Section::kActionExact:
      return actions;
    case Section::kCount:
      break;
  }
  return 0;
}

Capacity::Capacity(IntReader& declaration)
    : rows(declaration.read(1, 65535, "the most rows of a batch")),
      events(declaration.read(1, INT_MAX, "the most events of a batch")),
      transitions(declaration.read(1, INT_MAX, "the most transitions of a batch")),
      actions(declaration.read(1, INT_MAX, "the most actions of a batch")),
      bytes(declaration.read(1, INT_MAX, "the most input bytes of a batch")) {}

void Capacity::check(const InputSchema& schema, const Batch& batch) const {
  require(batch.rows > 0 && batch.rows <= rows && batch.events >= 0 && batch.events <= events &&
              batch.transitions > 0 && batch.transitions <= transitions && batch.actions > 0 &&
              batch.actions <= actions && batch.bytes <= bytes,
          "the batch exceeds the capacity of the plan");
  for (int s = 0; s < kSections; ++s) {
    const Section section = static_cast<Section>(s);
    const size_t length = batch.items(schema, section) * schema.width[s] * elementBytes(section);
    require(batch.section[s] % 16 == 0 && batch.section[s] <= batch.bytes && length <= batch.bytes - batch.section[s],
            "an input section does not fit the input");
  }
}

}  // namespace prism
