#include "inference/transition/token_embedding.h"

#include "inference/half_precision.h"

namespace prism::PRISM_RULE::transition {
namespace {

using namespace embedding;

// lane は、残差の行も、キーとバリューの行も、続きの 8 列を持つ。
constexpr int kColumns = kHidden / kWave;
constexpr uint32_t kRowBytes = kHidden * sizeof(float);
constexpr uint32_t kDenseBytes = kHidden * sizeof(uint16_t);
static_assert(kColumns == 8 && 2 * kAttention == kHidden, "a lane holds 8 columns of both rows");

constexpr int kEventTables = 3;  // イベントが同時に読む表の数。lane ごとのレジスタを抑える
constexpr int kEvent = static_cast<int>(EmbeddingSlot::kEvent);

struct EmbedKernelArgs : EmbedArgs {
  int firstBlock[kEmbeddingSlots + 1];  // 種類ごとの最初のワークグループ
};

// 表 [first, first + Group) の行の、lane の列を読む。start は、lane t では表 t の行の始まり（バイト）。
template <int Group>
__device__ __forceinline__ void readRows(f32x8 (&rows)[Group], const WeightBytes& weights, uint32_t start, int first,
                                         int tables, uint32_t own) {
#pragma unroll
  for (int t = 0; t < Group; ++t) {
    if (first + t < tables) rows[t] = weights.line(device::laneWord(start, first + t), own);
  }
}

// 読んだ行を、表の順に足す。
template <int Group>
__device__ __forceinline__ void addRows(f32x8& sum, const f32x8 (&rows)[Group], int first, int tables) {
#pragma unroll
  for (int t = 0; t < Group; ++t) {
    if (first + t < tables) {
#pragma unroll
      for (int c = 0; c < kColumns; ++c) sum[c] = first + t == 0 ? rows[t][c] : sum[c] + rows[t][c];
    }
  }
}

// ウェーブが受け持つ、種類 slot のトークンを順に処理する。
template <bool Event>
__device__ __forceinline__ void embedTokens(const EmbedKernelArgs& args, int slot, Bounds& bounds) {
  constexpr int kGroup = Event ? kEventTables : kMaxTables;
  const int lane = threadIdx.x % kWave;
  const int wave = uniform(threadIdx.x / kWave);
  const int count = Event ? *args.missing.count : args.count[slot];
  const int firstToken = (static_cast<int>(blockIdx.x) - args.firstBlock[slot]) * kTokens + wave * kTokensPerWave;
  if (firstToken >= count) return;

  // 記述はグローバルメモリにあり、コンパイラーから見ると出力と重なりうるので、トークンのループの前に全てレジスタへ読む。
  const EmbeddingSpec& spec = args.spec[slot];
  const int tables = spec.tables;
  const int features = spec.dense;
  const uint32_t denseOffset = spec.denseOffset;
  const uint32_t foldOffset = spec.foldOffset;
  const SlotInput input(args.input, spec);
  const LaneTable table(spec, tables, lane);
  const LaneFeature feature(spec, features, lane);
  const WeightBytes weights(args.weights, bounds);
  const uint32_t own = lane * kColumns * sizeof(float);
  const uint32_t ownDense = lane * kColumns * sizeof(uint16_t);
  const f32x8 bias = weights.line(spec.biasOffset, own);

  for (int i = 0; i < kTokensPerWave; ++i) {
    const int token = firstToken + i;
    if (token >= count) break;
    int source = token;                 // 入力の中の番号
    [[maybe_unused]] int tableRow = 0;  // キーとバリューを書く表の行
    if constexpr (Event) {
      const MissingEvent missing = args.missing.events.data[bounds.index(token, 1, args.missing.events.limit)];
      source = uniform(missing.event);
      tableRow = uniform(missing.row);
    }
    // 1. lane t は表 t の行の番号を、lane k は特徴 k の値を求める。読み込みは、どの結果を使うよりも前に全て発行する。
    const InputRows rows = input.rows(source);
    const Members members(table, args.input, rows, bounds);
    const LaneFeature::Bits bits = feature.read(args.input, rows, bounds);
    const uint32_t entry = static_cast<uint32_t>(members.row(table, bounds)) * kRowBytes;
    const float value = feature.value(bits);
    const uint32_t filled = device::ballot(value != 0.0f);  // 0 でない特徴の番号の集合

    // 2. 表の行を足す。
    f32x8 x;
#pragma unroll
    for (int first = 0; first < kMaxTables; first += kGroup) {
      if (first < tables) {
        f32x8 read[kGroup];
        readRows(read, weights, table.offset + entry, first, tables, own);
        addRows(x, read, first, tables);
      }
    }
    // 折り込んだ表の最初の組は、x を書く間に届くように、ここで読み始める。
    [[maybe_unused]] f32x8 folded[kGroup];
    if constexpr (Event) readRows(folded, weights, table.foldOffset + entry, 0, tables, own);

    // 3. 0 でない特徴を番号の順に、バイアスを最後に足して、x を書く。
    for (uint32_t left = filled; left != 0; left &= left - 1) {
      const int k = __ffs(left) - 1;
      const float f = laneFloat(value, k);
      float columns[kColumns];
      unpack8(weights.words(denseOffset + k * kDenseBytes, ownDense), columns);
#pragma unroll
      for (int c = 0; c < kColumns; ++c) x[c] = fusedMultiplyAdd(columns[c], f, x[c]);
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) x[c] += bias[c];
    const Span<uint16_t> out = args.out[slot];
    const size_t at = bounds.index(static_cast<size_t>(token) * kHidden + lane * kColumns, kColumns, out.limit);
    *reinterpret_cast<u32x4*>(out.data + at) = half::pack8(x);

    // 4. イベントのキーとバリューも、同じ順に足す。
    if constexpr (Event) {
      const float r = embedding::inverseRms<kHidden>(x, args.epsilon);
      f32x8 sum;
#pragma unroll
      for (int first = 0; first < kMaxTables; first += kGroup) {
        if (first < tables) {
          if (first > 0) readRows(folded, weights, table.foldOffset + entry, first, tables, own);
          addRows(sum, folded, first, tables);
        }
      }
      for (uint32_t left = filled; left != 0; left &= left - 1) {
        const int k = __ffs(left) - 1;
        const float f = laneFloat(value, k);
        const f32x8 columns = weights.line(foldOffset + k * kRowBytes, own);
#pragma unroll
        for (int c = 0; c < kColumns; ++c) sum[c] = fusedMultiplyAdd(columns[c], f, sum[c]);
      }
      const f32x8 foldBias = weights.line(foldOffset + features * kRowBytes, own);
      const f32x8 outputBias = weights.line(foldOffset + (features + 1) * kRowBytes, own);
      float keyValues[kColumns];
#pragma unroll
      for (int c = 0; c < kColumns; ++c) keyValues[c] = scaleAdd(r, sum[c] + foldBias[c], outputBias[c]);
      const size_t to =
          bounds.index(static_cast<size_t>(tableRow) * kHidden + lane * kColumns, kColumns, args.eventKeyValues.limit);
      *reinterpret_cast<u32x4*>(args.eventKeyValues.data + to) = half::pack8(keyValues);
    }
  }
}

// ワークグループは同じ種類の 64 トークンを、ウェーブは 8 トークンを受け持つ。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 2) void embedKernel(EmbedKernelArgs args) {
  int slot = 0;
  while (slot + 1 < kEmbeddingSlots && static_cast<int>(blockIdx.x) >= args.firstBlock[slot + 1]) ++slot;
  Bounds bounds;
  if (slot == kEvent) {
    embedTokens<true>(args, slot, bounds);
  } else {
    embedTokens<false>(args, slot, bounds);
  }
  bounds.trap();
}

}  // namespace

void launchEmbedding(const EmbedArgs& args, gpu::Stream stream) {
  EmbedKernelArgs launched{args, {}};
  int blocks = 0;
  for (int slot = 0; slot < kEmbeddingSlots; ++slot) {
    launched.firstBlock[slot] = blocks;
    blocks += (args.count[slot] + kTokens - 1) / kTokens;
  }
  launched.firstBlock[kEmbeddingSlots] = blocks;
  embedKernel<<<dim3(blocks), dim3(kThreads), 0, stream>>>(launched);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
