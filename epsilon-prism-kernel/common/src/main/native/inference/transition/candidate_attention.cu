// 前の射影・Attention・後の FFN を、続けて起動する 3 つのカーネルに分ける。前後は値を共有メモリとレジスタに多く持ち、Attention は読み込みを待つ時間が
// 長いので、分けた方が Attention に多くのワークグループが入る。
#include "inference/transition/candidate_attention.h"

#include "inference/transition/head_attention.h"

namespace prism::PRISM_RULE::transition {
namespace {

using tile::kThreads;
using tile::kWaves;

// 前の射影と Attention のワークグループが受け持つ遷移の数。前の射影の RMSNorm で 1 行を分け持つスレッドの数、つまり二乗を足す順も決める。後の FFN は
// device::kMlpRows。
constexpr int kRows = 32;
constexpr int kRowTiles = kRows / 16;
constexpr int kColumns = kHidden / 16 / kWaves;  // ウェーブが受け持つ、残差の列のタイルの数

struct alignas(16) PrepareShared {
  fp16::MlpShared<kHidden, kRows> mlp;  // stream: y_T → 射影 → t0、inner: q
  float inverse[kRows];                 // 1/rms(t0)
  int row[kRows];
  int tile[kRows];
};
static_assert(sizeof(PrepareShared) <= device::kStaticSharedBytes, "the tile exceeds the static shared memory");

// t0 と q を作る。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void prepareKernel(CandidateArgs args) {
  __shared__ PrepareShared shared;
  auto& stream = shared.mlp.stream;
  const int tid = threadIdx.x;
  const fp16::Place at;
  const int own = at.wave * kColumns;
  const int first = blockIdx.x * kRows;
  const int rows = min(kRows, args.transitions - first);
  const TokenLayout layout = args.layout;
  Bounds bounds;

  // t_s は最後に使うが、最初に読んでおく。
  using Share = fp16::RowShare<kHidden, kRows>;
  const Share share(tid);
  u32x4 part[Share::kParts];
  share.read(part, args.statics.data, args.statics.limit, first, rows, bounds);
  if (tid < kRows) {
    shared.row[tid] = tid < rows ? args.rows.ofTransition(first + tid, layout.rows, bounds) : 0;
    shared.tile[tid] = tid < rows ? args.tiles.tile(first + tid, bounds) : 0;
  }
  tile::barrier();

  // 1. y_T[τ]。τ のない遷移と、タイルの外の行は 0。読み込みは分岐なしで一度に出し、τ がなければ y の先頭の行を読む。
  {
    constexpr int kVectors = kHidden / 8;
    constexpr int kPasses = kRows * kVectors / kThreads;
    u32x4 values[kPasses];
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
      const int i = tid + pass * kThreads;
      const int row = i / kVectors;
      const int tileId = shared.tile[row];
      const size_t token = tileId > 0 ? layout.index(shared.row[row], 0, kSeats + tileId) : 0;
      values[pass] = *reinterpret_cast<const u32x4*>(
          args.state.data + bounds.index(token * kHidden + i % kVectors * 8, 8, args.state.limit));
    }
    const u32x4 zero = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
      const int i = tid + pass * kThreads;
      const int row = i / kVectors;
      *reinterpret_cast<u32x4*>(&stream[row][i % kVectors * 8]) = shared.tile[row] > 0 ? values[pass] : zero;
    }
  }

  // 2. ⌊y_T·W_Eᵀ⌉。
  {
    const fp16::Factor<kColumns, kHidden> entry(tile::fragmentWeights(args.weights.tileEntry, kHidden, at.row), own, 0,
                                                bounds);
    tile::barrier();
    SumFragment acc[kRowTiles][kColumns]{};
    fp16::multiplyRows(acc, stream, entry, at);
    u32x4 entered[kRowTiles][kColumns];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) entered[m][j] = half::pack8(f32x8(acc[m][j]));
    }
    tile::barrier();
    fp16::writeOwn(stream, entered, at, own);
  }
  tile::barrier();

  // 3. t0 と、1/rms(t0)。
  if (share.held()) {
    u32x4 entry[Share::kParts];
    share.read(entry, stream);
#pragma unroll
    for (int c = 0; c < Share::kParts; ++c) {
#pragma unroll
      for (int w = 0; w < 4; ++w) part[c][w] = half::addPairs(part[c][w], entry[c][w]);
    }
    share.write(stream, part);
    const float inverse = fp16::inverseRms<kHidden>(part, args.epsilon);
    if (share.place == 0) shared.inverse[share.row] = inverse;
  }

  // 4. q。
  projectQuery(shared.mlp.inner, stream, shared.inverse, args.weights.query, args.weights.queryBias, args.queryScale,
               bounds);
  tile::barrier();
  tile::storeTile<kHidden>(args.transition.data, args.transition.limit, stream, first, rows, tid, bounds);
  tile::storeTile<kAttention>(args.attention.data, args.attention.limit, shared.mlp.inner, first, rows, tid, bounds);
  bounds.trap();
}

// 補正の表に行の無いキーがある遷移の attendKeys。行の無いキーの補正は、読む度に元の重みから作る。式と足す順は attendKeys と同じ。
__device__ __forceinline__ float attendUnlisted(const HeadKeys& keys, const uint16_t* rows, const u32x4 (&query)[2],
                                                const CandidateOffsets& offsets, int transition, int head,
                                                float (&sum)[2][8], Bounds& bounds) {
  const auto read = [&](int key, bool value) {
    const bool listed = rows[key] != kNoOffsetRow;
    HeadSlot slot;
    keys.issue(slot, key, listed ? rows[key] : 0, value);
    if (!listed) {
      const SegmentLayout& layout = offsets.weights.layout;
      const unsigned long long codes = offsetCodes(offsets.codes, layout, transition, key - 1 - kSeats, bounds);
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        slot.offset[part] =
            offsetWords(offsets.weights, codes, layout.count, value, kHeadWidth * head + heads::kPart * part, bounds);
      }
    }
    return slot;
  };
  float maximum = -INFINITY;
#pragma unroll 1
  for (int key = 0; key < kFixed; ++key) maximum = fmaxf(maximum, read(key, false).dot(query));
  float total = 0.0f;
#pragma unroll 1
  for (int key = 0; key < kFixed; ++key) {
    const float weight = device::exponent2(read(key, false).dot(query) - maximum);
    total += weight;
    read(key, true).accumulate(weight, sum);
  }
  return total;
}

struct alignas(16) AttentionShared {
  uint16_t inner[kRows][kAttention + tile::kPad];  // q → o
  int row[kRows];
};

// q を読み、o を同じ場所に書く。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void attentionKernel(CandidateArgs args) {
  __shared__ AttentionShared shared;
  const int tid = threadIdx.x;
  const int first = blockIdx.x * kRows;
  const int rows = min(kRows, args.transitions - first);
  Bounds bounds;
  if (tid < rows) shared.row[tid] = args.rows.ofTransition(first + tid, args.layout.rows, bounds);
  tile::stageTile<kAttention>(shared.inner, args.attention.data, args.attention.limit, first, rows, tid, bounds);
  tile::barrier();
  const CandidateOffsets& offsets = args.offsets;
  attendRows(shared.inner, shared.row, args.memory, offsets.table, rows, tid, bounds,
             [&](int i, int head, const HeadKeys& keys, const u32x4(&query)[2], float (&sum)[2][8]) {
               const uint16_t* offsetRows =
                   offsets.rows.data +
                   bounds.index(static_cast<size_t>(first + i) * kOffsetStride, kOffsetStride, offsets.rows.limit);
               KeyRows keyRows;
               uint32_t any = 0;
#pragma unroll
               for (int j = 0; j < kOffsetStride / 8; ++j) {
                 const u32x4 words = reinterpret_cast<const u32x4*>(offsetRows)[j];
                 keyRows.front[2 * j] = words[0];
                 keyRows.back[2 * j] = words[1];
                 keyRows.front[2 * j + 1] = words[2];
                 keyRows.back[2 * j + 1] = words[3];
                 any |= words[0] | words[1] | words[2] | words[3];
               }
               const bool listed = (any & (kNoOffsetRow | kNoOffsetRow << 16)) == 0;
               return listed ? attendKeys(keys, keyRows, query, sum)
                             : attendUnlisted(keys, offsetRows, query, offsets, first + i, head, sum, bounds);
             });
  tile::barrier();
  tile::storeTile<kAttention>(args.attention.data, args.attention.limit, shared.inner, first, rows, tid, bounds);
  bounds.trap();
}

// ワークグループの遷移の、河の盤の W_h·h を、mlpStage の O 射影の和に入れる。
class RiverTerm {
 public:
  __device__ __forceinline__ RiverTerm(const RiverCosts& river, int first, int transitions, Bounds& bounds)
      : river_(river), first_(first), transitions_(transitions), bounds_(bounds) {}

  template <int RowTiles, int Columns>
  __device__ __forceinline__ void operator()(SumFragment (&sum)[RowTiles][Columns]) const {
    constexpr int kSteps = kRiverWidth / kMatrixTile;
    const fp16::Place at;
    const tile::FragmentWeights output = tile::fragmentWeights(river_.output, kRiverWidth, at.row);
    Fp16Fragment costs[RowTiles][kSteps];
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) {
      const size_t row = min(first_ + m * kMatrixTile + at.row, transitions_ - 1);
      const uint16_t* from = river_.costs.data + bounds_.index(row * kRiverWidth, kRiverWidth, river_.costs.limit);
#pragma unroll
      for (int s = 0; s < kSteps; ++s) costs[m][s] = half::fragment(from + s * kMatrixTile);
    }
    Fp16Fragment weights[Columns][kSteps];
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      const int base = tile::fragmentBase<kSteps>(output, at.wave * Columns + j, 0, bounds_);
#pragma unroll
      for (int s = 0; s < kSteps; ++s) weights[j][s] = fp16::fragmentAt(output, base, s);
    }
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < RowTiles; ++m) {
#pragma unroll
      for (int j = 0; j < Columns; ++j) {
#pragma unroll
        for (int s = 0; s < kSteps; ++s) sum[m][j] = mma(weights[j][s], costs[m][s], sum[m][j]);
      }
    }
  }

 private:
  const RiverCosts& river_;
  int first_;
  int transitions_;
  Bounds& bounds_;
};

// t0 と o から z を作る。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void feedForwardKernel(CandidateArgs args) {
  constexpr int kRows = device::kMlpRows;
  __shared__ fp16::MlpShared<kHidden, kRows> shared;
  const int tid = threadIdx.x;
  const int first = blockIdx.x * kRows;
  const int rows = min(kRows, args.transitions - first);
  Bounds bounds;
  tile::stageTile<kHidden>(shared.stream, args.transition.data, args.transition.limit, first, rows, tid, bounds);
  tile::stageTile<kAttention>(shared.inner, args.attention.data, args.attention.limit, first, rows, tid, bounds);
  u32x4 next[kRows / 16][kColumns];
  fp16::mlpStage(next, shared, args.weights.mlp, args.ffn, args.epsilon, bounds,
                 RiverTerm(args.river, first, args.transitions, bounds));
  fp16::storeOwn<kHidden>(args.transition.data, args.transition.limit, next, fp16::Place(), first, rows, bounds);
  bounds.trap();
}

}  // namespace

void launchCandidate(const CandidateArgs& args, gpu::Stream stream) {
  const auto blocksOf = [&](int rows) { return dim3((args.transitions + rows - 1) / rows); };
  prepareKernel<<<blocksOf(kRows), dim3(kThreads), 0, stream>>>(args);
  attentionKernel<<<blocksOf(kRows), dim3(kThreads), 0, stream>>>(args);
  feedForwardKernel<<<blocksOf(device::kMlpRows), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
