#include "inference/transition/offset_table.h"

#include "inference/transition/head_rows.h"
#include "inference/transition/scatter.h"

namespace prism::PRISM_RULE::transition {
namespace {

constexpr int kThreads = 256;
constexpr int kTupleRows = 1 << 14;  // 組の行の数（2 の冪）
constexpr int kWays = 4;             // 続けて見る行の数
constexpr int kProbes = 8;           // 空きを探す、続きの kWays 行の数
constexpr unsigned kPeriod = 128;    // 組の行を空けておく間隔（提出）
constexpr unsigned long long kTaken = 1ull << 63;
constexpr int kRowElements = 2 * kAttention;
static_assert(8 * (kMaxSegments + 1) < 64, "the codes of a key leave a bit of the tag");
static_assert(kTupleRows + 256 <= static_cast<int>(kNoOffsetRow), "a row number leaves the missing bit");

struct OffsetRowArgs {
  OffsetWeights weights;
  Span<const uint8_t> codes;  // [遷移, codeWidth]
  int transitions;
  int tupleRow;                   // 組の行の始まり
  Span<uint16_t> table;           // [行, 2A]
  Span<unsigned long long> tags;  // [kTupleRows]。組の番号に kTaken を付けた印。0 なら空き
  Span<uint16_t> rows;            // [遷移, kOffsetStride]
};

// 組の行の番号。空いた行を取った時は claimed を立てる。どの lane も同じ順に見て、最初の空きを取るので、同じ組が 2 つの行を取ることはない。
// 先に取られた行がまだ空きに見えても、取る命令が今の印を返す。
__device__ __forceinline__ int findRow(const OffsetRowArgs& args, unsigned long long codes, bool& claimed,
                                       Bounds& bounds) {
  const unsigned long long tag = codes | kTaken;
  int first = static_cast<int>(scatter(codes)) & (kTupleRows - kWays);
#pragma unroll 1
  for (int probe = 0; probe < kProbes; ++probe) {
    unsigned long long* tags = args.tags.data + bounds.index(first, kWays, args.tags.limit);
    unsigned long long seen[kWays];
#pragma unroll
    for (int w = 0; w < kWays; ++w) seen[w] = device::loadTag(tags + w);
#pragma unroll
    for (int w = 0; w < kWays; ++w) {
      unsigned long long found = seen[w];
      if (found == 0) found = atomicCAS(tags + w, 0ull, tag);
      if (found == 0 || found == tag) {
        claimed = found == 0;
        return args.tupleRow + first + w;
      }
    }
    first = (first + kWays) & (kTupleRows - 1);
  }
  return static_cast<int>(kNoOffsetRow);
}

// 補正の行 row のうち、lane の受け持つ列を書く。
__device__ __forceinline__ void writeRow(const OffsetWeights& weights, const Span<uint16_t>& table, int row,
                                         unsigned long long codes, int count, int lane, Bounds& bounds) {
  for (int at = lane * 8; at < kRowElements; at += kWave * 8) {
    const bool value = at >= kAttention;
    const u32x4 words = offsetWords(weights, codes, count, value, heads::columnAt(at % kAttention), bounds);
    *reinterpret_cast<u32x4*>(table.data + bounds.index(static_cast<size_t>(row) * kRowElements + at, 8, table.limit)) =
        words;
  }
}

// ワークグループは基本のコード 1 つの行を作る。
__global__ PRISM_BLOCK_BOUNDS(kWave, 1) void baseRowKernel(OffsetWeights weights, Span<uint16_t> table) {
  Bounds bounds;
  writeRow(weights, table, blockIdx.x, blockIdx.x, 0, threadIdx.x, bounds);
  bounds.trap();
}

// スレッドは遷移 1 つのキー 1 つの行を決める。表になかった組の行は、行を取った lane のウェーブが作る。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void offsetRowKernel(OffsetRowArgs args) {
  constexpr int kFirstTile = 1 + kSeats;
  const int at = blockIdx.x * kThreads + threadIdx.x;
  const int transition = at / kOffsetStride;
  const int key = at % kOffsetStride;
  const int lane = threadIdx.x % kWave;
  const SegmentLayout& layout = args.weights.layout;
  Bounds bounds;
  unsigned long long codes = 0;
  int row = 0;
  bool claimed = false;
  if (transition < args.transitions) {
    if (key < kFirstTile) {
      row =
          args.codes.data[bounds.index(static_cast<size_t>(transition) * layout.codeWidth + key, 1, args.codes.limit)];
    } else if (key < kFixed) {
      codes = offsetCodes(args.codes, layout, transition, key - kFirstTile, bounds);
      row = findRow(args, codes, claimed, bounds);
    }
    args.rows.data[bounds.index(at, 1, args.rows.limit)] = static_cast<uint16_t>(row);
  }
  for (unsigned owners = device::ballot(claimed); owners != 0; owners &= owners - 1) {
    const int owner = __ffs(owners) - 1;
    const uint32_t low = device::laneWord(static_cast<uint32_t>(codes), owner);
    const uint32_t high = device::laneWord(static_cast<uint32_t>(codes >> 32), owner);
    writeRow(args.weights, args.table, static_cast<int>(device::laneWord(static_cast<uint32_t>(row), owner)),
             static_cast<unsigned long long>(high) << 32 | low, layout.count, lane, bounds);
  }
  bounds.trap();
}

}  // namespace

OffsetTable::OffsetTable(int baseCodes, int transitions)
    : baseCodes_(baseCodes),
      table_((2 * static_cast<size_t>(baseCodes) + kTupleRows) * kRowElements, "the key offset table"),
      tags_(kTupleRows, "the key offset table"),
      rows_(static_cast<size_t>(transitions) * kOffsetStride, "the key offset rows") {}

void OffsetTable::publish(const OffsetWeights& weights, const OffsetWeights& reread, gpu::Stream stream) {
  submissions_ = 0;
  const auto fill = [&](const OffsetWeights& source, Span<uint16_t> rows) {
    baseRowKernel<<<dim3(baseCodes_), dim3(kWave), 0, stream>>>(source, rows);
  };
  fill(weights, table_.span());
  fill(reread, table_.from((static_cast<size_t>(baseCodes_) + kTupleRows) * kRowElements));
  PRISM_GPU(gpu::lastError());
}

Span<const uint16_t> OffsetTable::reread() const {
  return table_.from((static_cast<size_t>(baseCodes_) + kTupleRows) * kRowElements);
}

CandidateOffsets OffsetTable::find(const OffsetWeights& weights, Span<const uint8_t> codes, int transitions,
                                   gpu::Stream stream) {
  if (submissions_ == 0) {
    PRISM_GPU(gpu::clear(tags_.data(), 0, tags_.count() * sizeof(unsigned long long), stream));
  }
  submissions_ = (submissions_ + 1) % kPeriod;
  const OffsetRowArgs args{weights, codes, transitions, baseCodes_, table_.span(), tags_.span(), rows_.span()};
  const int threads = transitions * kOffsetStride;
  offsetRowKernel<<<dim3((threads + kThreads - 1) / kThreads), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
  return {weights, codes, table_.span(), rows_.span()};
}

}  // namespace prism::PRISM_RULE::transition
