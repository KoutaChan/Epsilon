#include "inference/composed/token_embedding.h"

namespace prism::composed {
namespace {

using namespace embedding;

constexpr int kColumns = kHidden / kWave;
constexpr uint32_t kRowBytes = kHidden * sizeof(float);
constexpr uint32_t kDenseBytes = kHidden * sizeof(uint16_t);
constexpr int kFoldWidth = 3 * kAttention;
constexpr int kGroup = 4;  // 折り込みがあるときに同時に読む表の数
constexpr int kParts = kFoldWidth / (kWave * 4);
constexpr uint32_t kFoldBytes = kFoldWidth * sizeof(float);
constexpr uint32_t kPartBytes = kWave * sizeof(f32x4);
static_assert(kColumns == 8 && kParts == 3);
using FoldRows = f32x4[kGroup][kParts];

struct EmbedKernelArgs : EmbedArgs {
  int firstBlock[kEmbeddingSlots];  // 種類ごとの最初のワークグループ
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
__device__ __forceinline__ void addRows(float (&sum)[kColumns], const f32x8 (&rows)[Group], int first, int tables) {
#pragma unroll
  for (int t = 0; t < Group; ++t) {
    if (first + t < tables) {
#pragma unroll
      for (int c = 0; c < kColumns; ++c) sum[c] += rows[t][c];
    }
  }
}

// 1 lane は折り込んだ行の 4 列を 128 列おきに 3 組持つ。
__device__ __forceinline__ void readFold(FoldRows& part, const WeightBytes& weights, uint32_t start, int first,
                                         int tables, uint32_t own) {
#pragma unroll
  for (int t = 0; t < kGroup; ++t) {
    if (first + t < tables) {
      const uint32_t row = device::laneWord(start, first + t);
#pragma unroll
      for (int j = 0; j < kParts; ++j) part[t][j] = weights.floats(row + j * kPartBytes, own);
    }
  }
}

// 折り込んだ表と特徴の和 s に、丸める前の残差から求めた r を掛ける。積と最後の和は別々に丸める。
__device__ __forceinline__ void writeFold(FoldRows& part, const WeightBytes& weights, uint32_t start, int tables,
                                          uint32_t foldOffset, int features, float value, uint32_t filled, float r,
                                          Span<uint16_t> out, int token, Bounds& bounds) {
  const int lane = threadIdx.x % kWave;
  const uint32_t own = lane * sizeof(f32x4);
  float sum[kParts][4]{};
#pragma unroll
  for (int first = 0; first < kMaxTables; first += kGroup) {
    if (first >= tables) continue;
    if (first > 0) readFold(part, weights, start, first, tables, own);
#pragma unroll
    for (int t = 0; t < kGroup; ++t) {
      if (first + t < tables) {
#pragma unroll
        for (int j = 0; j < kParts; ++j) {
#pragma unroll
          for (int v = 0; v < 4; ++v) sum[j][v] += part[t][j][v];
        }
      }
    }
  }
  for (uint32_t left = filled; left != 0; left &= left - 1) {
    const int k = __ffs(left) - 1;
    const float f = laneFloat(value, k);
#pragma unroll
    for (int j = 0; j < kParts; ++j) {
      const auto w = weights.floats(foldOffset + k * kFoldBytes + j * kPartBytes, own);
#pragma unroll
      for (int v = 0; v < 4; ++v) sum[j][v] = fusedMultiplyAdd(w[v], f, sum[j][v]);
    }
  }
  const size_t row = bounds.index(static_cast<size_t>(token) * kFoldWidth, kFoldWidth, out.limit);
#pragma unroll
  for (int j = 0; j < kParts; ++j) {
    const uint32_t at = foldOffset + features * kFoldBytes + j * kPartBytes;
    const auto bias = weights.floats(at, own);
    const auto outputBias = weights.floats(at + kFoldBytes, own);
    uint32_t words[2];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const float low = scaleAdd(r, sum[j][2 * w] + bias[2 * w], outputBias[2 * w]);
      const float high = scaleAdd(r, sum[j][2 * w + 1] + bias[2 * w + 1], outputBias[2 * w + 1]);
      words[w] = bf16Round(low) | (static_cast<uint32_t>(bf16Round(high)) << 16);
    }
    *reinterpret_cast<uint2*>(out.data + row + j * kWave * 4 + lane * 4) = make_uint2(words[0], words[1]);
  }
}

template <bool Fold>
__device__ __forceinline__ void embedTokens(const EmbedKernelArgs& args, int slot, Bounds& bounds) {
  constexpr int kTables = Fold ? kGroup : kMaxTables;
  const int lane = threadIdx.x % kWave;
  const int wave = device::firstLane(threadIdx.x / kWave);
  const int count = args.count[slot];
  const int firstToken = (static_cast<int>(blockIdx.x) - args.firstBlock[slot]) * kTokens + wave * kTokensPerWave;
  if (firstToken >= count) return;

  // 出力への書き込みで記述を読み直さずに済むよう、ループの前にレジスタに置く。
  const EmbeddingSpec& spec = args.spec[slot];
  const int tables = spec.tables;
  const int features = spec.dense;
  const uint32_t denseOffset = spec.denseOffset;
  [[maybe_unused]] const uint32_t foldOffset = spec.foldOffset;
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

    // 1. lane t は表 t の行の番号を、lane k は特徴 k の値を求める。読み込みは、どの結果を使うよりも前に全て発行する。
    const InputRows rows = input.rows(token);
    const Members members(table, args.input, rows, bounds);
    const LaneFeature::Bits bits = feature.read(args.input, rows, bounds);
    const uint32_t entry = static_cast<uint32_t>(members.row(table, bounds));
    const float value = feature.value(bits);
    const uint32_t filled = device::ballot(value != 0.0f);  // 0 でない特徴の番号の集合

    // 2. 表の行を足す。
    float x[kColumns]{};
#pragma unroll
    for (int first = 0; first < kMaxTables; first += kTables) {
      if (first < tables) {
        f32x8 read[kTables];
        readRows(read, weights, table.offset + entry * kRowBytes, first, tables, own);
        addRows(x, read, first, tables);
      }
    }

    // 残差を計算する間に、折り込んだ表の最初の組を読む。
    [[maybe_unused]] FoldRows part;
    [[maybe_unused]] const uint32_t start = table.foldOffset + entry * kFoldBytes;
    if constexpr (Fold) readFold(part, weights, start, 0, tables, lane * sizeof(f32x4));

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
    *reinterpret_cast<u32x4*>(out.data + at) = pack8(x);

    if constexpr (Fold) {
      const float r = embedding::inverseRms<kHidden>(x, args.epsilon);
      writeFold(part, weights, start, tables, foldOffset, features, value, filled, r, args.qkv[slot], token, bounds);
    }
  }
}

// ワークグループは同じ種類の 64 トークンを、ウェーブは 8 トークンを受け持つ。
__global__ __launch_bounds__(kThreads) void embedKernel(EmbedKernelArgs args) {
  int slot = 0;
  while (slot + 1 < kEmbeddingSlots && static_cast<int>(blockIdx.x) >= args.firstBlock[slot + 1]) ++slot;
  Bounds bounds;
  if (slot != static_cast<int>(EmbeddingSlot::kTransition)) {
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
  embedKernel<<<dim3(blocks), dim3(kThreads), 0, stream>>>(launched);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::composed
