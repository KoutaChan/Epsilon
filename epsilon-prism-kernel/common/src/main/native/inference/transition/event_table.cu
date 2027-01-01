#include "inference/transition/event_table.h"

#include <algorithm>

#include "inference/host_bits.h"
#include "inference/transition/scatter.h"

namespace prism::PRISM_RULE::transition {
namespace {

constexpr int kThreads = 256;
constexpr int kWays = 8;  // 組の行の数
constexpr int kMinSubmissionBits = 8;
constexpr int kMaxSubmissionBits = 24;

struct EventRowArgs {
  Span<const uint8_t> categories;  // [イベント, categoryWidth]
  Span<const uint16_t> scalars;    // [イベント, scalarWidth]
  int categoryWidth;
  int scalarWidth;
  int events;
  int sets;             // 組の数（2 の冪）
  unsigned submission;  // 1 から
  EventNumber number;
  unsigned long long* marks;  // [組, kWays]。0 なら空き
  int* rows;                  // [イベント]
  int* missingCounts;         // [2]
  MissingEvent* missing;      // [イベント]
};

__device__ __forceinline__ unsigned long long eventNumber(const EventRowArgs& args, int event, Bounds& bounds) {
  const EventNumber& n = args.number;
  const uint8_t* categories = args.categories.data + bounds.index(static_cast<size_t>(event) * args.categoryWidth,
                                                                  args.categoryWidth, args.categories.limit);
  const uint16_t* scalars = args.scalars.data + bounds.index(static_cast<size_t>(event) * args.scalarWidth,
                                                             args.scalarWidth, args.scalars.limit);
  // 使わない番号は列 0・掛け数 0 なので、分岐せずに全ての列を 1 往復で読む。
  uint32_t category[EventNumber::kCategories];
  uint32_t scalar[EventNumber::kScalars];
#pragma unroll
  for (int i = 0; i < EventNumber::kCategories; ++i) category[i] = categories[n.category[i]];
#pragma unroll
  for (int i = 0; i < EventNumber::kScalars; ++i) scalar[i] = i < n.scalars ? scalars[n.scalar[i]] : 0u;
  unsigned long long number = 0;
#pragma unroll
  for (int i = 0; i < EventNumber::kCategories; ++i) number += category[i] * n.categoryScale[i];
#pragma unroll
  for (int i = 0; i < EventNumber::kScalars; ++i) number += scalar[i] * n.scalarScale[i];
  return number;
}

// スレッドは 1 つのイベントの行を決める。同じ番号のイベントは、先に行を取ったスレッドの行を使う。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void eventRowKernel(EventRowArgs args) {
  const int event = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const unsigned members = device::ballot(0xffffffffu, event < args.events);
  // 次の提出が数える場所を空にしておく。
  if (event == 0) args.missingCounts[1 - args.submission % 2] = 0;
  if (event >= args.events) return;

  Bounds bounds;
  const int bits = args.number.submissionBits;
  const unsigned long long number = eventNumber(args, event, bounds);
  const unsigned long long mark = number << bits | args.submission;
  int set = static_cast<int>(scatter(number)) & (args.sets - 1);
  int row = bits != 0 ? -1 : event;
  bool missing = bits == 0;
  while (row < 0) {
    unsigned long long marks[kWays];
#pragma unroll
    for (int w = 0; w < kWays; ++w) marks[w] = device::loadTag(args.marks + set * kWays + w);
    int way = -1;
    bool found = false;
    unsigned long long seen = 0;
    unsigned oldest = args.submission;
#pragma unroll
    for (int w = 0; w < kWays; ++w) {
      const bool same = marks[w] != 0 && marks[w] >> bits == number;
      const unsigned used = static_cast<unsigned>(marks[w]) & ((1u << bits) - 1u);
      if (same || (!found && used < oldest)) {
        way = w;
        found = same;
        seen = marks[w];
        oldest = used;
      }
    }
    if (way < 0) {
      set = (set + 1) & (args.sets - 1);
      continue;
    }
    // 今の提出の番号が付いた行は替わらない。ほかのスレッドが先に替えた行なら、組を読み直す。
    const int at = set * kWays + way;
    if (seen == mark || atomicCAS(args.marks + at, seen, mark) == seen) {
      row = at;
      missing = !found;
    }
  }
  args.rows[event] = row;

  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const unsigned mask = device::ballot(members, missing);
  int first = 0;
  if (lane == 0 && mask != 0) first = atomicAdd(args.missingCounts + args.submission % 2, __popc(mask));
  first = device::shuffle(members, first, 0);
  if (missing) args.missing[first + __popc(mask & ((1u << lane) - 1u))] = {event, row};
  bounds.trap();
}

int rowCapacity(int events) {
  int capacity = kWays;
  while (capacity < events) capacity *= 2;
  return capacity;
}

}  // namespace

EventNumber::EventNumber(const EmbeddingSpec& spec) {
  constexpr unsigned long long kMaxNumbers = 1ull << (64 - kMinSubmissionBits);
  EventNumber number;
  unsigned long long numbers = 1;  // ここまでの列の値の組の数
  bool fits = spec.exact < 0;
  const auto extend = [&](unsigned long long values) {
    fits = fits && values <= kMaxNumbers / numbers;
    numbers = fits ? numbers * values : 1;
  };
  const auto readCategory = [&](int column, unsigned long long columnScale) {
    fits = fits && number.categories < kCategories;
    if (!fits) return;
    number.category[number.categories] = column;
    number.categoryScale[number.categories++] = columnScale;
  };
  for (int t = 0; t < spec.tables; ++t) {
    const EmbeddingTable& table = spec.table[t];
    for (int m = 0; m < table.members; ++m) readCategory(table.column[m], numbers * table.stride[m]);
    extend(table.rows);
  }
  for (int k = 0; k < spec.dense; ++k) {
    const int column = spec.source[k] & 0xffff;
    if (spec.source[k] >> 16 == static_cast<int>(DenseSource::kFlag)) {
      readCategory(column, numbers);
      extend(2);
      continue;
    }
    fits = fits && number.scalars < kScalars;
    if (!fits) break;
    number.scalar[number.scalars] = column;
    number.scalarScale[number.scalars++] = numbers;
    extend(1ull << 16);
  }
  if (!fits) return;
  number.submissionBits =
      numbers > 1 ? std::min(kMaxSubmissionBits, host::leadingZeros(numbers - 1)) : kMaxSubmissionBits;
  *this = number;
}

EventTable::EventTable(const EmbeddingSpec& spec, int events, int rows, int layers)
    : layers_(layers),
      capacity_(rowCapacity(events)),
      number_(spec),
      keyValues_(static_cast<size_t>(layers) * (capacity_ + static_cast<size_t>(rows) * kFixed) * 2 * kAttention,
                 "the key and value table"),
      marks_(capacity_, "the event table"),
      missingCounts_(2, "the event table"),
      rows_(events, "the event table"),
      missing_(events, "the event table") {}

void EventTable::find(const InputView& input, gpu::Stream stream) {
  const int events = input.batch().events;
  if (events == 0) return;
  if (submission_ == 0 || submission_ + 1 == 1u << number_.submissionBits) {
    PRISM_GPU(gpu::clear(marks_.data(), 0, marks_.count() * sizeof(unsigned long long), stream));
    PRISM_GPU(gpu::clear(missingCounts_.data(), 0, missingCounts_.count() * sizeof(int), stream));
    submission_ = 0;
  }
  const EventRowArgs args{input.span<uint8_t>(Section::kEventCategory),
                          input.span<uint16_t>(Section::kEventScalar),
                          input.widthOf(Section::kEventCategory),
                          input.widthOf(Section::kEventScalar),
                          events,
                          capacity_ / kWays,
                          ++submission_,
                          number_,
                          marks_.data(),
                          rows_.data(),
                          missingCounts_.data(),
                          missing_.data()};
  eventRowKernel<<<dim3((events + kThreads - 1) / kThreads), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
