#include "inference/transition/board.h"

#include <type_traits>

#include "inference/transition/fp16_tiles.h"

namespace prism::PRISM_RULE::transition {
namespace {

// 積は、左に重みを、右に牌の行を置く。重みの写しは fp16::outputLine の順に並べてあるので、lane & 15 が牌の行に、結果の要素 v が列のタイルの
// 8·half + v 番目の出力になり、続きの 8 列をまとめて読み書きできる。
constexpr int kThreads = kBlockWaves * kWave;
constexpr int kChannelRows = kFirstSum + kSums;
constexpr int kMixSteps = kBoardChannels / 16;
constexpr int kSideColumns = kMixSteps / kSides;  // ウェーブが持つ、混ぜる列のタイルの数
static_assert(kSides == 2 || kSides == 4, "unsupported number of waves per band");

using Channels = uint16_t[kChannelRows][kChannelStride];
using Mixed = uint16_t[kBlockSlots][kChannelStride];  // 混ぜた後の値。Channels と同じ場所に置く
static_assert(sizeof(Mixed) <= sizeof(Channels));

// lane の受け持ち。行は、帯の 3 つのタイルの、それぞれ row 番目。
struct Share {
  int lane;
  int row;   // タイルの中の行
  int half;  // 列のタイルの前半と後半
  int wave;  // ウェーブで一様
  int side;  // 帯の列を分け持つ中の番号
  int band;
  int tile0;  // 帯の最初のタイル

  __device__ __forceinline__ explicit Share(int tid)
      : lane(tid % kWave),
        row(lane & 15),
        half(lane >> 4),
        wave(device::firstLane(tid / kWave)),
        side(wave & (kSides - 1)),
        band(static_cast<unsigned>(wave) / kSides),
        tile0(band * kBandTiles) {}

  __device__ __forceinline__ int slot(int m) const { return (tile0 + m) * 16 + row; }
};

// lane が持つ行の残差の場所。
struct Rows {
  uint32_t place[kBandTiles];  // 残差の先頭からのバイト
  bool held[kBandTiles];       // 盤の牌がある枠か。無ければ place は先頭の行を指す
};

__device__ __forceinline__ Rows locateRows(const BoardArgs& args, int start, int count, const Share& share) {
  Rows rows;
#pragma unroll
  for (int m = 0; m < kBandTiles; ++m) {
    const int index = args.tables.slots[share.slot(m)];
    rows.held[m] = index < count;
    rows.place[m] = uint32_t(start + (rows.held[m] ? index : 0)) * uint32_t(kHidden * sizeof(uint16_t));
  }
  return rows;
}

// 行の並び base の、バイト place から始まる行の列 column。
template <class T>
__device__ __forceinline__ T* rowAt(T* base, uint32_t place, int column) {
  using Bytes = std::conditional_t<std::is_const_v<T>, const char, char>;
  return reinterpret_cast<T*>(reinterpret_cast<Bytes*>(base) + place) + column;
}

// 残差の行 × ゲインを掛けた down の積を取り、行の 1/rms を掛けて丸める。残差は正規化せずに読み、二乗の和は積と同時に足す。
template <int Columns>
__device__ __forceinline__ void projectDown(const BoardArgs& args, const Rows& rows, int column0, const Share& share,
                                            Channels& channels, Bounds& bounds) {
  constexpr int kSteps = kHidden / 16;
  constexpr int kAhead = 2;
  constexpr int kRing = kAhead + 1;
  const tile::FragmentWeights weight = tile::fragmentWeights(args.weights.down, kHidden, share.row);
  int base[Columns];
#pragma unroll
  for (int j = 0; j < Columns; ++j) base[j] = tile::fragmentBase<kSteps>(weight, column0 + j, 0, bounds);
  half::RowOperands residual[kBandTiles];
#pragma unroll
  for (int m = 0; m < kBandTiles; ++m) residual[m] = half::RowOperands(args.residual.data, rows.place[m]);
  Fp16Fragment w[kRing][Columns];
  Fp16Fragment x[kRing][kBandTiles];
  const auto load = [&](int step) {
#pragma unroll
    for (int m = 0; m < kBandTiles; ++m) x[step % kRing][m] = residual[m].at(16 * step);
#pragma unroll
    for (int j = 0; j < Columns; ++j) w[step % kRing][j] = fp16::fragmentAt(weight, base[j], step);
  };
#pragma unroll
  for (int s = 0; s < kAhead; ++s) load(s);
  SumFragment acc[kBandTiles][Columns]{};
  half::RowSquares squares[kBandTiles]{};
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    if (k + kAhead < kSteps) load(k + kAhead);
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < kBandTiles; ++m) {
#pragma unroll
      for (int j = 0; j < Columns; ++j) acc[m][j] = mma(w[k % kRing][j], x[k % kRing][m], acc[m][j]);
      squares[m].add(x[k % kRing][m]);
    }
    device::scheduleLoads();
  }
#pragma unroll
  for (int m = 0; m < kBandTiles; ++m) {
    const float inverse = rsqrtf(tile::meanPlusEpsilon<kHidden>(squares[m].total(), args.epsilon));
    uint16_t* const out = &channels[kFirstSlot + share.slot(m)][column0 * 16 + 8 * share.half];
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      const f32x8 sums(acc[m][j]);
      u32x4 scaled;
#pragma unroll
      for (int v = 0; v < 4; ++v) scaled[v] = half::pack(sums[2 * v] * inverse, sums[2 * v + 1] * inverse);
      *reinterpret_cast<u32x4*>(out + 16 * j) = scaled;
    }
  }
}

// 牌の事実を、down の積の無い列に書く。事実は 2 つ目の列のタイルの途中まで続くので、そのタイルを持つウェーブが、帯の行を受け持つ。
constexpr int kFactSide = 1 / kSideColumns;
__device__ __forceinline__ void placeFacts(const BoardArgs& args, int start, int count, const Share& share,
                                           Channels& channels, Bounds& bounds) {
  // 同じウェーブが、同じ行の 16 バイトずつの書き込みの後に書く。
  waveSync();
#pragma unroll 1
  for (int m = share.half; m < kBandTiles; m += 2) {
    const int index = args.tables.slots[share.slot(m)];
    uint16_t* const out = channels[kFirstSlot + share.slot(m)];
    if (index < count) {
      args.facts.read(size_t(start + index), index % kTiles, bounds,
                      [&](int at, float value) { out[at] = half::bits(value); });
    } else {
      // 盤の和は、局面のない行も含めて 4 局面分を読む。
      *reinterpret_cast<u32x4*>(out) = u32x4{};
      *reinterpret_cast<u32x4*>(out + 8) = u32x4{};
    }
  }
}

// 3 枚以上の集合の和を、ウェーブごとの行の並びに沿って作る。lane は隣り合う 2 列を持つ。
__device__ __forceinline__ void sumRows(const BoardTables& tables, const Share& share, Channels& channels) {
  static_assert(kSumSteps == 2 * kWave, "a lane holds two steps of the list");
  const uint32_t* const own = tables.sums + share.wave * kSumSteps + 2 * share.lane;
  const uint32_t steps[2] = {own[0], own[1]};
  const auto read = [&](uint32_t row) {
    return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(channels) + row + 4 * share.lane);
  };
  uint32_t* out = reinterpret_cast<uint32_t*>(channels[tables.firstSum[share.wave]]) + share.lane;
  const int count = tables.steps[share.wave];
  float lo = 0;
  float hi = 0;
#pragma unroll 1
  for (int i = 0; i < count; ++i) {
    // i 番目の語は、lane i / 2 が持つ 2 語の i % 2 番目。
    const uint32_t step = device::laneWord(steps[0], i >> 1) * (~i & 1) + device::laneWord(steps[1], i >> 1) * (i & 1);
    const uint32_t x = read(step & 0xfff0u);
    const uint32_t y = read(step >> 16);
    lo = half::addLow(half::addLow(lo, x), y);
    hi = half::addHigh(half::addHigh(hi, x), y);
    if (step & 1) {
      *out = half::pack(lo, hi);
      out += kChannelStride / 2;
      lo = 0;
      hi = 0;
    }
  }
}

// 組 groups の積を、行のタイル [tile0, tile0 + RowTiles) の累積に足す。行が読む値は、共有メモリの Reads 行の和。
template <int Reads, int RowTiles, int Tiles>
__device__ __forceinline__ void mixTiles(const BoardArgs& args, uint32_t groups, int tile0, const Share& share,
                                         const Channels& channels, SumFragment (&acc)[Tiles][kSideColumns],
                                         Bounds& bounds) {
  static_assert(RowTiles <= Tiles && (Reads == 1 || Reads == 2), "unsupported rows of a product");
  if (groups == 0) return;
  const tile::FragmentWeights weight = tile::fragmentWeights(args.weights.mix, kTileGroups * kBoardChannels, share.row);
  int base[kSideColumns];
#pragma unroll
  for (int j = 0; j < kSideColumns; ++j) {
    base[j] = tile::fragmentBase<kTileGroups * kMixSteps>(weight, share.side * kSideColumns + j, 0, bounds);
  }
  const uint32_t* table = args.tables.reads + tile0 * kTileGroups * 16 + share.row;
  struct Places {
    uint32_t rows[RowTiles];
  };
  // 組の 1 段（混ぜる幅のうち 16 列）の積の、左と右。
  struct Operands {
    Fp16Fragment weights[kSideColumns];
    Fp16Fragment values[RowTiles][Reads];
  };
  const auto locate = [&](int group) {
    Places places;
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) places.rows[m] = table[(m * kTileGroups + group) * 16];
    return places;
  };
  const auto load = [&](int group, const Places& places, int step) {
    Operands to;
#pragma unroll
    for (int j = 0; j < kSideColumns; ++j) {
      to.weights[j] = fp16::fragmentAt(weight, base[j] + (group * kMixSteps + step) * tile::kFragmentBytes);
    }
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
      for (int r = 0; r < Reads; ++r) {
        const uint32_t row = Reads == 1 ? places.rows[m] : r == 0 ? places.rows[m] & 0xffffu : places.rows[m] >> 16;
        const auto* from = reinterpret_cast<const u32x4*>(reinterpret_cast<const char*>(channels) + row + 32 * step);
        to.values[m][r] = sharedFragment<Fp16Fragment>(from[0], from[1]);
      }
    }
    device::scheduleLoads();
    return to;
  };
  const auto multiply = [&](const Operands& from) {
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) {
      Fp16Fragment value = from.values[m][0];
      if constexpr (Reads == 2) value = value + from.values[m][1];
#pragma unroll
      for (int j = 0; j < kSideColumns; ++j) {
        acc[m][j] = mma(from.weights[j], value, acc[m][j]);
        device::computeHere(acc[m][j]);
      }
    }
    device::scheduleLoads();
  };
  int group = __ffs(groups) - 1;
  Places here = locate(group);
#pragma unroll 1
  for (int left = __popc(groups); left > 0; --left) {
    groups &= groups - 1;
    const int next = left == 1 ? group : __ffs(groups) - 1;
    const Places there = locate(next);
    Operands now = load(group, here, 0);
#pragma unroll
    for (int s = 1; s < kMixSteps; ++s) {
      const Operands following = load(group, here, s);
      multiply(now);
      now = following;
    }
    multiply(now);
    group = next;
    here = there;
  }
}

// 牌の行の累積に系列の累積を配って足し、負の値を 0 にして丸める。
__device__ __forceinline__ void storeMixed(const BoardArgs& args, const SumFragment (&acc)[kBandTiles][kSideColumns],
                                           const SumFragment (&family)[kSideColumns], const Share& share,
                                           Mixed& mixed) {
  f32x8 suits[kSideColumns];
#pragma unroll
  for (int j = 0; j < kSideColumns; ++j) suits[j] = f32x8(family[j]);
#pragma unroll
  for (int m = 0; m < kBandTiles; ++m) {
    const uint64_t from = args.tables.familyRows[share.tile0 + m];
    uint16_t* const out = &mixed[share.slot(m)][(share.side * kSideColumns) * 16 + 8 * share.half];
#pragma unroll
    for (int j = 0; j < kSideColumns; ++j) {
      const f32x8 sums(acc[m][j]);
      u32x4 values;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float low = sums[2 * w] + pickLane(suits[j][2 * w], from);
        const float high = sums[2 * w + 1] + pickLane(suits[j][2 * w + 1], from);
        values[w] = half::pack(fmaxf(0.0f, low), fmaxf(0.0f, high));
      }
      *reinterpret_cast<u32x4*>(out + 16 * j) = values;
    }
  }
}

// 混ぜた値を幅 H に広げて残差に足す。
__device__ __forceinline__ void raiseRows(const BoardArgs& args, const Rows& rows, const Share& share,
                                          const Mixed& mixed, Bounds& bounds) {
  constexpr int kColumns = kHidden / 16 / kSides;
  const tile::FragmentWeights weight = tile::fragmentWeights(args.weights.up, kBoardChannels, share.row);
  Fp16Fragment values[kBandTiles][kMixSteps];
#pragma unroll
  for (int m = 0; m < kBandTiles; ++m) {
#pragma unroll
    for (int s = 0; s < kMixSteps; ++s) values[m][s] = half::sharedFragment(&mixed[share.slot(m)][16 * s]);
  }
  const uint32_t ahead = 8 * sizeof(uint16_t) * share.half;  // 列のタイルの中の、lane の列
  struct Loaded {
    Fp16Fragment w[kMixSteps];
    u32x4 x[kBandTiles];
  };
  const auto load = [&](int at) {
    Loaded to;
    const int tile = share.side * kColumns + at;
    const int base = tile::fragmentBase<kMixSteps>(weight, tile, 0, bounds);
#pragma unroll
    for (int s = 0; s < kMixSteps; ++s) to.w[s] = fp16::fragmentAt(weight, base, s);
#pragma unroll
    for (int m = 0; m < kBandTiles; ++m) {
      to.x[m] = rows.held[m]
                    ? *reinterpret_cast<const u32x4*>(rowAt(args.residual.data, rows.place[m] + ahead, tile * 16))
                    : u32x4{};
    }
    return to;
  };
  static_assert(kColumns % 2 == 0, "column tiles are raised two at a time");
#pragma unroll 1
  for (int at = 0; at < kColumns; at += 2) {
    const Loaded pair[2] = {load(at), load(at + 1)};
    device::scheduleLoads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      SumFragment acc[kBandTiles]{};
#pragma unroll
      for (int s = 0; s < kMixSteps; ++s) {
#pragma unroll
        for (int m = 0; m < kBandTiles; ++m) acc[m] = mma(pair[j].w[s], values[m][s], acc[m]);
      }
      u32x4 sums[kBandTiles];
#pragma unroll
      for (int m = 0; m < kBandTiles; ++m) {
        const f32x8 raised(acc[m]);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          uint32_t sum = half::add(pair[j].x[m][w], raised[2 * w], raised[2 * w + 1]);
          device::computeHere(sum);
          sums[m][w] = sum;
        }
      }
      const int column = (share.side * kColumns + at + j) * 16;
#pragma unroll
      for (int m = 0; m < kBandTiles; ++m) {
        if (rows.held[m]) {
          *reinterpret_cast<u32x4*>(rowAt(args.residual.data, rows.place[m] + ahead, column)) = sums[m];
        }
      }
    }
  }
}

// ワークグループが 4 局面の盤を受け持つ。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void boardKernel(BoardArgs args) {
  static_assert(sizeof(Channels) <= device::kStaticSharedBytes, "the block exceeds the static shared memory");
  static_assert(BoardFacts::kCount >= 16 && BoardFacts::kCount <= 32, "the facts end in the second column tile");
  __shared__ __align__(16) Channels channels;
  auto& mixed = *reinterpret_cast<Mixed*>(channels);
  const int tid = threadIdx.x;
  const Share share(tid);
  const int first = int(blockIdx.x) * kBlockPositions;
  const int count = min(kBlockPositions, args.rows - first) * kTiles;
  const int start = first * kTiles;
  const bool entry = args.facts.cells.data != nullptr;
  Bounds bounds;

  const Rows rows = locateRows(args, start, count, share);
  if (tid < kBoardChannels) channels[0][tid] = 0;
  if (share.side == 0 && entry) {
    // 最初の列のタイルは、全て事実。
    if constexpr (kSideColumns > 1) projectDown<kSideColumns - 1>(args, rows, 1, share, channels, bounds);
  } else {
    projectDown<kSideColumns>(args, rows, share.side * kSideColumns, share, channels, bounds);
  }
  if (share.side == kFactSide && entry) placeFacts(args, start, count, share, channels, bounds);
  device::sharedBarrier();
  sumRows(args.tables, share, channels);
  device::sharedBarrier();
  {
    const BandGroups& groups = args.tables.bands[share.band];
    SumFragment acc[kBandTiles][kSideColumns]{};
    SumFragment family[1][kSideColumns]{};
    mixTiles<1, kBandTiles>(args, groups.all[0], share.tile0, share, channels, acc, bounds);
    mixTiles<1, kBandTiles - 1>(args, groups.lead[0], share.tile0, share, channels, acc, bounds);
    mixTiles<2, kBandTiles>(args, groups.all[1], share.tile0, share, channels, acc, bounds);
    mixTiles<2, kBandTiles - 1>(args, groups.lead[1], share.tile0, share, channels, acc, bounds);
    mixTiles<1, 1>(args, groups.shared, kBlockTiles + share.band, share, channels, family, bounds);
    device::sharedBarrier();
    storeMixed(args, acc, family[0], share, mixed);
    device::sharedBarrier();
  }
  raiseRows(args, rows, share, mixed, bounds);
  bounds.trap();
}

}  // namespace

void launchBoard(const BoardArgs& args, gpu::Stream stream) {
  boardKernel<<<dim3((args.rows + kBlockPositions - 1) / kBlockPositions), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
