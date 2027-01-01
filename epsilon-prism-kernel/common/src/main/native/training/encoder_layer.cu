#include <algorithm>
#include <stdexcept>
#include <string>

#include "training/board_sets.h"
#include "training/layer_tiles.h"
#include "training/linear_gradient.h"

namespace prism::PRISM_RULE::training {
namespace {

// 層の、Attention の前後の計算の順伝播と逆伝播。入出力は BF16、積の累積・統計・ゲイン・バイアスは FP32、⌊·⌉ は BF16 への 1 回の丸め。
//
// 前半（q は先頭のトークンだけに要る）:
//   r = rsqrt(mean(x²) + ε)、n = ⌊(x·r)·g⌉、[q k v] = ⌊n·Wᵀ + b⌉
//   dn = [dq dk dv]·W、dx = ⌊残差の側の勾配 + 正規化の逆伝播(dn)⌉
//
// 後半（o は Attention の出力）:
//   x₁ = ⌊x + ⌊o·Woᵀ + bo⌉⌉、r = rsqrt(mean(x₁²) + ε)、n = ⌊(x₁·r)·g⌉
//   u = ⌊n·W1ᵀ + b1⌉、h = ⌊silu(u)⌉、y = ⌊x₁ + ⌊h·W2ᵀ + b2⌉⌉
//
//   du = ⌊(dy·W2)·silu′(u)⌉、dn = du·W1（FP32 のまま）、x̂ = x₁·r、m = Σ_j dn·g·x̂ / H
//   dx = ⌊dy + r·(dn·g − x̂·m)⌉、do = ⌊dx·Wo⌉、dg = Σ_t dn·x̂
//
// ワークグループは kFeedForwardRows トークンの束を受け持ち、ウェーブは出力の列のタイルを分け合う。式と丸める位置は推論の mlpStage と同じ。行列の重みは、
// フラグメントの順に並べた写しから読む。逆伝播が読む写しは、転置した行列の物。
struct FeedForwardArgs {
  FeedForwardShape shape;
  Span<const uint16_t> input, attended;
  Span<const uint16_t> outWeight, upWeight, downWeight;
  Span<const float> outBias, gain, upBias, downBias;
  Span<uint16_t> output, residual, normalized, raised, activated;
  Span<float> inverseRms;
};

struct FeedForwardGradientArgs {
  FeedForwardShape shape;
  Span<const uint16_t> gradOutput, residual, raised;
  Span<const float> inverseRms, gain;
  Span<const uint16_t> outWeight, upWeight, downWeight;
  Span<uint16_t> gradInput, gradResidual, gradAttended, gradRaised;
  Span<float> gradGain;
};

struct ProjectionArgs {
  ProjectionShape shape;
  Span<const uint16_t> input, weight;
  Span<const float> gain, bias;
  Span<uint16_t> normalized, query, keyValue;
  Span<float> inverseRms;
};

struct ProjectionGradientArgs {
  ProjectionShape shape;
  Span<const uint16_t> gradQuery, gradKeyValue, input, gradResidual, gradLater;
  Span<const float> inverseRms, gain;
  Span<const uint16_t> weight;
  Span<uint16_t> gradInput;
  Span<float> gradGain;
};

template <int H>
__global__ PRISM_BLOCK_BOUNDS(tile::kThreads, 2) void feedForwardKernel(FeedForwardArgs args) {
  constexpr int A = H / 2;
  constexpr int kChunk = tile::kChunk;
  constexpr int kColumns = H / kMatrixTile / tile::kWaves;
  constexpr int kRowTiles = kFeedForwardRowTiles;
  static_assert(A <= kChunk && kColumns * kMatrixTile * tile::kWaves == H, "unsupported hidden width");
  __shared__ FeedForwardTile<H> shared;

  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = uniform(tid / kWave);
  const int column = fragmentColumnOfLane(lane);
  const int half = fragmentParityOfLane(lane);
  const int block = blockIdx.x;
  const int token0 = block * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.shape.tokens - token0);
  const int ffn = args.shape.ffn;
  Bounds bounds;
  const tile::FragmentWeights outWeight = tile::fragmentWeights(args.outWeight, A, column);
  const tile::FragmentWeights upWeight = tile::fragmentWeights(args.upWeight, H, column);
  const tile::FragmentWeights downWeight = tile::fragmentWeights(args.downWeight, ffn, column);

  stageColumns<H>(shared.stream, args.input, token0, rows, H, 0, tid, bounds);
  stageColumns<A>(shared.inner, args.attended, token0, rows, A, 0, tid, bounds);
  int output[kColumns];
  int base[kColumns];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    output[j] = (wave * kColumns + j) * kMatrixTile + column;
    base[j] = tile::fragmentBase<A / 16>(outWeight, wave * kColumns + j, 0, bounds);
  }
  tile::barrier();

  // x₁ を、共有メモリ（正規化が読む）とレジスタ（残差）とグローバルメモリ（逆伝播が読む）に置く。
  u32x4 residual[kRowTiles][kColumns];
  {
    SumFragment projected[kRowTiles][kColumns] = {};
    matrix::gemmFragments<kColumns, A>(projected, shared.inner, outWeight, base, column);
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const float bias = matrix::load(args.outBias.data, args.outBias.limit, output[j], bounds);
#pragma unroll
      for (int m = 0; m < kRowTiles; ++m) {
        float values[8];
        loadElements(shared.stream, m, half, output[j], values);
        const RoundedVector change = roundProduct(f32x8(projected[m][j]), bias);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          values[v] += change.values[v];
        }
        residual[m][j] = RoundedVector(values);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      storeElements(shared.stream, m, half, output[j], residual[m][j]);
      storeResult(args.residual, resultAt(block, H / kColumnsPerTile, wave * kColumns + j, m, lane), residual[m][j],
                  bounds);
    }
  }
  tile::barrier();
  normalizeRows<H>(shared, args, token0, rows, tid, bounds);
  tile::barrier();

  SumFragment down[kRowTiles][kColumns] = {};
  for (int first = 0; first < ffn; first += kChunk) {
    const int upTile = first / kMatrixTile + wave;
    const int upBase[1] = {tile::fragmentBase<H / 16>(upWeight, upTile, 0, bounds)};
    SumFragment up[kRowTiles][1] = {};
    matrix::gemmFragments<1, H>(up, shared.stream, upWeight, upBase, column);
    const float bias = matrix::load(args.upBias.data, args.upBias.limit, upTile * kMatrixTile + column, bounds);
    RoundedVector activated[kRowTiles];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const RoundedVector raised = roundProduct(f32x8(up[m][0]), bias);
      storeResult(args.raised, resultAt(block, ffn / kColumnsPerTile, upTile, m, lane), raised, bounds);
      float values[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        values[v] = siluFast(raised.values[v]);
      }
      activated[m] = RoundedVector(values);
    }
    int downBase[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      downBase[j] = tile::fragmentBase<kChunk / 16>(downWeight, wave * kColumns + j, first / 16, bounds);
    }
    tile::barrier();
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      storeElements(shared.inner, m, half, wave * kMatrixTile + column, activated[m]);
    }
    tile::barrier();
    storeColumns<kChunk>(args.activated, shared.inner, token0, rows, ffn, first, tid, bounds);
    matrix::gemmFragments<kColumns, kChunk>(down, shared.inner, downWeight, downBase, column);
  }

#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    const float bias = matrix::load(args.downBias.data, args.downBias.limit, output[j], bounds);
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      storeElements(shared.stream, m, half, output[j],
                    roundedSum(residual[m][j], roundProduct(f32x8(down[m][j]), bias)));
    }
  }
  tile::barrier();
  storeColumns<H>(args.output, shared.stream, token0, rows, H, 0, tid, bounds);
  bounds.trap();
}

template <int H>
__global__ PRISM_BLOCK_BOUNDS(tile::kThreads, 2) void feedForwardGradientKernel(FeedForwardGradientArgs args) {
  constexpr int A = H / 2;
  constexpr int kChunk = tile::kChunk;
  constexpr int kColumns = H / kMatrixTile / tile::kWaves;
  constexpr int kRowTiles = kFeedForwardRowTiles;
  static_assert(A == kMatrixTile * tile::kWaves, "each wave owns one column tile of the attention gradient");
  __shared__ FeedForwardGradientTile<H> shared;

  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = uniform(tid / kWave);
  const int column = fragmentColumnOfLane(lane);
  const int half = fragmentParityOfLane(lane);
  const int block = blockIdx.x;
  const int token0 = block * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.shape.tokens - token0);
  const int ffn = args.shape.ffn;
  Bounds bounds;
  const tile::FragmentWeights outWeight = tile::fragmentWeights(args.outWeight, H, column);
  const tile::FragmentWeights upWeight = tile::fragmentWeights(args.upWeight, ffn, column);
  const tile::FragmentWeights downWeight = tile::fragmentWeights(args.downWeight, H, column);

  stageColumns<H>(shared.stream, args.gradOutput, token0, rows, H, 0, tid, bounds);
  stageInverse<H>(shared, args.inverseRms, token0, rows, tid, bounds);
  tile::barrier();

  SumFragment lowered[kRowTiles][kColumns] = {};  // dn
  for (int first = 0; first < ffn; first += kChunk) {
    const int upTile = first / kMatrixTile + wave;
    const int downBase[1] = {tile::fragmentBase<H / 16>(downWeight, upTile, 0, bounds)};
    SumFragment activated[kRowTiles][1] = {};
    matrix::gemmFragments<1, H>(activated, shared.stream, downWeight, downBase, column);
    RoundedVector raised[kRowTiles];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const f32x8 gradient(activated[m][0]);
      float values[8];
      unpack8(loadResult(args.raised, resultAt(block, ffn / kColumnsPerTile, upTile, m, lane), bounds), values);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        values[v] = gradient[v] * siluSlope(values[v]);
      }
      raised[m] = RoundedVector(values);
    }
    int upBase[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      upBase[j] = tile::fragmentBase<kChunk / 16>(upWeight, wave * kColumns + j, first / 16, bounds);
    }
    tile::barrier();
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      storeElements(shared.inner, m, half, wave * kMatrixTile + column, raised[m]);
    }
    tile::barrier();
    storeColumns<kChunk>(args.gradRaised, shared.inner, token0, rows, ffn, first, tid, bounds);
    matrix::gemmFragments<kColumns, kChunk>(lowered, shared.inner, upWeight, upBase, column);
  }

  // stream には、書き換えるまで dy が残っている。
  normalizeGradient<H>(
      shared, lowered,
      [&](int m, int j, float (&values)[8]) {
        const uint32_t at = resultAt(block, H / kColumnsPerTile, wave * kColumns + j, m, lane);
        unpack8(loadResult(args.residual, at, bounds), values);
      },
      [&](int m, int j, float (&values)[8]) {
        loadElements(shared.stream, m, half, (wave * kColumns + j) * kMatrixTile + column, values);
      },
      args.gain, args.gradGain, args.gradResidual, block, tid, bounds);
  tile::barrier();
  storeColumns<H>(args.gradInput, shared.stream, token0, rows, H, 0, tid, bounds);

  const int outBase[1] = {tile::fragmentBase<H / 16>(outWeight, wave, 0, bounds)};
  SumFragment attended[kRowTiles][1] = {};
  matrix::gemmFragments<1, H>(attended, shared.stream, outWeight, outBase, column);
  tile::barrier();
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
    storeElements(shared.inner, m, half, wave * kMatrixTile + column, RoundedVector(f32x8(attended[m][0])));
  }
  tile::barrier();
  storeColumns<A>(args.gradAttended, shared.inner, token0, rows, A, 0, tid, bounds);
  bounds.trap();
}

// 前半の射影。Asks でないカーネルは q の要らないトークンの束を、Pairs でないカーネルは k と v の無い層を受け持つ。
template <int H, bool Asks, bool Pairs>
__global__ PRISM_BLOCK_BOUNDS(tile::kThreads, 2) void projectionKernel(ProjectionArgs args, int firstBlock) {
  constexpr int A = H / 2;
  constexpr int kQueries = Asks ? A / kMatrixTile / tile::kWaves : 0;  // ウェーブが受け持つ q の列のタイル
  constexpr int kPairs = Pairs ? H / kMatrixTile / tile::kWaves : 0;   // 同じく k と v
  constexpr int kColumns = kQueries + kPairs;
  constexpr int kRowTiles = kFeedForwardRowTiles;
  static_assert(A % (kMatrixTile * tile::kWaves) == 0, "unsupported hidden width");
  __shared__ FeedForwardTile<H> shared;

  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = uniform(tid / kWave);
  const int column = fragmentColumnOfLane(lane);
  const int half = fragmentParityOfLane(lane);
  const int token0 = (firstBlock + blockIdx.x) * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.shape.tokens - token0);
  Bounds bounds;
  const tile::FragmentWeights weight = tile::fragmentWeights(args.weight, H, column);
  stageColumns<H>(shared.stream, args.input, token0, rows, H, 0, tid, bounds);
  int base[kColumns];
  float bias[kColumns];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    const int output = j < kQueries ? wave * kQueries + j : A / kMatrixTile + wave * kPairs + j - kQueries;
    base[j] = tile::fragmentBase<H / 16>(weight, output, 0, bounds);
    bias[j] = matrix::load(args.bias.data, args.bias.limit, output * kMatrixTile + column, bounds);
  }
  tile::barrier();
  normalizeRows<H>(shared, args, token0, rows, tid, bounds);
  tile::barrier();
  SumFragment product[kRowTiles][kColumns] = {};
  matrix::gemmFragments<kColumns, H>(product, shared.stream, weight, base, column);
  tile::barrier();
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) {
      const RoundedVector rounded = roundProduct(f32x8(product[m][j]), bias[j]);
      if (j < kQueries) {
        storeElements(shared.inner, m, half, (wave * kQueries + j) * kMatrixTile + column, rounded);
      } else {
        storeElements(shared.stream, m, half, (wave * kPairs + j - kQueries) * kMatrixTile + column, rounded);
      }
    }
  }
  tile::barrier();
  if constexpr (Pairs) {
    storeColumns<H>(args.keyValue, shared.stream, token0, rows, H, 0, tid, bounds);
  }
  if constexpr (Asks) {
    storeColumns<A>(args.query, shared.inner, token0, args.shape.queries - token0, A, 0, tid, bounds);
  }
  bounds.trap();
}

// 前半の逆伝播。Asks でないカーネルは q と残差の側の勾配の無いトークンの束を、Pairs でないカーネルは k と v の無い層を受け持つ。
template <int H, bool Asks, bool Pairs>
__global__ PRISM_BLOCK_BOUNDS(tile::kThreads, 2) void projectionGradientKernel(ProjectionGradientArgs args,
                                                                               int firstBlock) {
  constexpr int A = H / 2;
  constexpr int kColumns = H / kMatrixTile / tile::kWaves;
  constexpr int kRowTiles = kFeedForwardRowTiles;
  __shared__ FeedForwardGradientTile<H> shared;

  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = uniform(tid / kWave);
  const int column = fragmentColumnOfLane(lane);
  const int half = fragmentParityOfLane(lane);
  const int block = firstBlock + blockIdx.x;
  const int token0 = block * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, args.shape.tokens - token0);
  Bounds bounds;
  const tile::FragmentWeights weight = tile::fragmentWeights(args.weight, Pairs ? 3 * A : A, column);
  const Span<const uint16_t>& first = Pairs ? args.gradKeyValue : args.input;
  stageColumns<H>(shared.stream, first, token0, rows, H, 0, tid, bounds);
  if constexpr (Asks) {
    stageColumns<A>(shared.inner, args.gradQuery, token0, min(kFeedForwardRows, args.shape.queries - token0), A, 0, tid,
                    bounds);
  }
  stageInverse<H>(shared, args.inverseRms, token0, rows, tid, bounds);
  int queryBase[kColumns];
  int pairBase[kColumns];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    queryBase[j] = tile::fragmentBase<A / 16>(weight, wave * kColumns + j, 0, bounds);
    pairBase[j] = Pairs ? tile::fragmentBase<H / 16>(weight, wave * kColumns + j, A / 16, bounds) : 0;
  }
  tile::barrier();
  SumFragment lowered[kRowTiles][kColumns] = {};
  if constexpr (Asks) {
    matrix::gemmFragments<kColumns, A>(lowered, shared.inner, weight, queryBase, column);
  }
  if constexpr (Pairs) {
    matrix::gemmFragments<kColumns, H>(lowered, shared.stream, weight, pairBase, column);
    tile::barrier();
    stageColumns<H>(shared.stream, args.input, token0, rows, H, 0, tid, bounds);
    tile::barrier();
  }
  normalizeGradient<H>(
      shared, lowered,
      [&](int m, int j, float (&values)[8]) {
        loadElements(shared.stream, m, half, (wave * kColumns + j) * kMatrixTile + column, values);
      },
      [&](int m, int j, float (&values)[8]) {
        if constexpr (Asks) {
          const uint32_t at = resultAt(block, H / kColumnsPerTile, wave * kColumns + j, m, lane);
          unpack8(loadResult(args.gradResidual, at, bounds), values);
        } else {
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            values[v] = 0.0f;
          }
        }
      },
      args.gain, args.gradGain, Span<uint16_t>{}, block, tid, bounds);
  tile::barrier();
  if (!Pairs || args.gradLater.data == nullptr || token0 + rows <= args.shape.queries) {
    storeColumns<H>(args.gradInput, shared.stream, token0, rows, H, 0, tid, bounds);
  } else {
    storeSums<H>(args.gradInput, shared.stream, args.gradLater, args.shape.queries, token0, rows, tid, bounds);
  }
  bounds.trap();
}

// 重みの写しを、タイルの積和の B のフラグメントの順（tile::FragmentWeights）に並べる。
constexpr int kFragmentThreads = 256;
constexpr int kFragmentWaves = kFragmentThreads / kWave;

struct FragmentMatrices {
  FragmentMatrix matrix[kMaxFragmentMatrices];
  int first[kMaxFragmentMatrices];  // 行列ごとの、最初のフラグメントの通し番号
  int count, fragments;             // 行列の数と、全ての行列のフラグメントの数
};

// ウェーブは 1 つのフラグメントを、lane は、その中の続きの 8 要素を受け持つ。
__global__ __launch_bounds__(kFragmentThreads) void fragmentMatrixKernel(FragmentMatrices args) {
  static_assert(tile::kFragmentElements == 8 * kWave, "a wave must hold one fragment");
  const int number = uniform(blockIdx.x * kFragmentWaves + threadIdx.x / kWave);
  if (number >= args.fragments) {
    return;
  }
  int index = 0;
  for (int end = args.count; end - index > 1;) {
    const int middle = (index + end) / 2;
    if (number < args.first[middle]) {
      end = middle;
    } else {
      index = middle;
    }
  }
  const FragmentMatrix m = args.matrix[index];
  const int fragment = number - args.first[index];
  const int steps = (m.groups * m.run + 15) / 16;
  const int lane = threadIdx.x % kWave;
  const int output = fragment / steps * 16 + lane % 16;
  const int column = fragment % steps * 16 + lane / 16 * 8;
  // 続きの 8 列は、同じ組の中にある。
  const int place = m.groups == 1 ? 0 : column / m.run, input = column - place * m.run;
  const int group = m.groups == kTileGroups ? groupAt(place) : place;
  const int start = m.first + output * m.output + group * m.group;
  u32x4 values{0u, 0u, 0u, 0u};
  if (output < m.outputs && place < m.groups) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (input + i < m.inputs && start + (input + i) * m.input >= 0) {
        values[i / 2] |= static_cast<uint32_t>(m.source[start + (input + i) * m.input]) << (16 * (i % 2));
      }
    }
  }
  *reinterpret_cast<u32x4*>(m.target + fragment * tile::kFragmentElements + 8 * lane) = values;
}

int feedForwardBlocks(const FeedForwardShape& s) {
  if (s.tokens <= 0 || s.hidden != kHidden || s.ffn <= 0 || s.ffn % tile::kChunk != 0 ||
      static_cast<int64_t>(s.tokens + kFeedForwardRows) * std::max(s.hidden, s.ffn) > INT32_MAX) {
    throw std::invalid_argument("invalid feed-forward shape " + std::to_string(s.tokens) + " x " +
                                std::to_string(s.hidden) + " x " + std::to_string(s.ffn));
  }
  return (s.tokens + kFeedForwardRows - 1) / kFeedForwardRows;
}

// 全てのトークンの束と、先頭の、q を使うトークンの束の数。
struct ProjectionBlocks {
  int all, asking;
};

// pairs でない（q だけの）射影では、全てのトークンの q を作る。
ProjectionBlocks projectionBlocks(const ProjectionShape& s, bool pairs) {
  if (s.tokens <= 0 || s.queries <= 0 || s.queries > s.tokens || (!pairs && s.queries != s.tokens) ||
      s.hidden != kHidden || static_cast<int64_t>(s.tokens + kFeedForwardRows) * s.hidden > INT32_MAX) {
    throw std::invalid_argument("invalid projection shape " + std::to_string(s.tokens) + " (" +
                                std::to_string(s.queries) + ") x " + std::to_string(s.hidden));
  }
  return {(s.tokens + kFeedForwardRows - 1) / kFeedForwardRows, (s.queries + kFeedForwardRows - 1) / kFeedForwardRows};
}

}  // namespace

void projection(const ProjectionShape& shape, const ProjectionArrays& arrays, gpu::Stream stream) {
  const ProjectionBlocks blocks = projectionBlocks(shape, arrays.keyValue != nullptr);
  const size_t tokens = shape.tokens, queries = shape.queries, hidden = shape.hidden, attention = hidden / 2;
  const size_t outputs = arrays.keyValue == nullptr ? attention : 3 * attention;
  ProjectionArgs args{};
  args.shape = shape;
  args.input = {arrays.input, tokens * hidden};
  args.weight = {arrays.weight, outputs * hidden};
  args.gain = {arrays.gain, hidden};
  args.bias = {arrays.bias, outputs};
  args.normalized = {arrays.normalized, tokens * hidden};
  args.query = {arrays.query, queries * attention};
  args.keyValue = {arrays.keyValue, arrays.keyValue == nullptr ? 0 : tokens * hidden};
  args.inverseRms = {arrays.inverseRms, tokens};
  if (arrays.keyValue == nullptr) {
    projectionKernel<kHidden, true, false><<<dim3(blocks.all), dim3(tile::kThreads), 0, stream>>>(args, 0);
  } else {
    projectionKernel<kHidden, true, true><<<dim3(blocks.asking), dim3(tile::kThreads), 0, stream>>>(args, 0);
    if (blocks.all > blocks.asking) {
      projectionKernel<kHidden, false, true>
          <<<dim3(blocks.all - blocks.asking), dim3(tile::kThreads), 0, stream>>>(args, blocks.asking);
    }
  }
  PRISM_GPU(gpu::lastError());
}

void projectionGradient(const ProjectionShape& shape, const ProjectionGradients& arrays, gpu::Stream stream) {
  const bool pairs = arrays.gradKeyValue != nullptr;
  const ProjectionBlocks blocks = projectionBlocks(shape, pairs);
  const size_t tokens = shape.tokens, queries = shape.queries, hidden = shape.hidden, attention = hidden / 2;
  ProjectionGradientArgs args{};
  args.shape = shape;
  args.gradQuery = {arrays.gradQuery, queries * attention};
  args.gradKeyValue = {arrays.gradKeyValue, pairs ? tokens * hidden : 0};
  args.input = {arrays.input, tokens * hidden};
  args.gradResidual = {arrays.gradResidual, static_cast<size_t>(blocks.asking) * kFeedForwardRows * hidden};
  args.inverseRms = {arrays.inverseRms, tokens};
  args.gain = {arrays.gain, hidden};
  args.weight = {arrays.weight, (pairs ? 3 : 1) * attention * hidden};
  args.gradLater = {arrays.gradLater, arrays.gradLater == nullptr ? 0 : tokens * hidden};
  args.gradInput = {arrays.gradInput, tokens * hidden};
  args.gradGain = {arrays.gradGain, hidden};
  if (pairs) {
    projectionGradientKernel<kHidden, true, true><<<dim3(blocks.asking), dim3(tile::kThreads), 0, stream>>>(args, 0);
    if (blocks.all > blocks.asking) {
      projectionGradientKernel<kHidden, false, true>
          <<<dim3(blocks.all - blocks.asking), dim3(tile::kThreads), 0, stream>>>(args, blocks.asking);
    }
  } else {
    projectionGradientKernel<kHidden, true, false><<<dim3(blocks.all), dim3(tile::kThreads), 0, stream>>>(args, 0);
  }
  PRISM_GPU(gpu::lastError());
  linearGradient(shape.queries, shape.hidden / 2, shape.hidden,
                 {arrays.gradQuery, arrays.normalized, arrays.gradWeight, arrays.gradBias, arrays.centerQuery}, stream);
  if (pairs) {
    linearGradient(shape.tokens, shape.hidden, shape.hidden,
                   {arrays.gradKeyValue, arrays.normalized, arrays.gradWeight + attention * hidden,
                    arrays.gradBias + attention, arrays.centerKeyValue, 0, 0, arrays.averaged},
                   stream);
  }
}

void feedForward(const FeedForwardShape& shape, const FeedForwardArrays& arrays, gpu::Stream stream) {
  const int blocks = feedForwardBlocks(shape);
  const size_t tokens = shape.tokens, whole = static_cast<size_t>(blocks) * kFeedForwardRows;
  const size_t hidden = shape.hidden, attention = hidden / 2, ffn = shape.ffn;
  FeedForwardArgs args{};
  args.shape = shape;
  args.input = {arrays.input, tokens * hidden};
  args.attended = {arrays.attended, tokens * attention};
  args.outWeight = {arrays.outWeight, hidden * attention};
  args.upWeight = {arrays.upWeight, ffn * hidden};
  args.downWeight = {arrays.downWeight, hidden * ffn};
  args.outBias = {arrays.outBias, hidden};
  args.gain = {arrays.gain, hidden};
  args.upBias = {arrays.upBias, ffn};
  args.downBias = {arrays.downBias, hidden};
  args.output = {arrays.output, tokens * hidden};
  args.residual = {arrays.residual, whole * hidden};
  args.normalized = {arrays.normalized, tokens * hidden};
  args.raised = {arrays.raised, whole * ffn};
  args.activated = {arrays.activated, tokens * ffn};
  args.inverseRms = {arrays.inverseRms, tokens};
  feedForwardKernel<kHidden><<<dim3(blocks), dim3(tile::kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void feedForwardGradient(const FeedForwardShape& shape, const FeedForwardGradients& arrays, gpu::Stream stream) {
  const int blocks = feedForwardBlocks(shape);
  const size_t tokens = shape.tokens, whole = static_cast<size_t>(blocks) * kFeedForwardRows;
  const size_t hidden = shape.hidden, attention = hidden / 2, ffn = shape.ffn;
  FeedForwardGradientArgs args{};
  args.shape = shape;
  args.gradOutput = {arrays.gradOutput, tokens * hidden};
  args.residual = {arrays.residual, whole * hidden};
  args.raised = {arrays.raised, whole * ffn};
  args.inverseRms = {arrays.inverseRms, tokens};
  args.gain = {arrays.gain, hidden};
  args.outWeight = {arrays.outWeight, hidden * attention};
  args.upWeight = {arrays.upWeight, ffn * hidden};
  args.downWeight = {arrays.downWeight, hidden * ffn};
  args.gradInput = {arrays.gradInput, tokens * hidden};
  args.gradResidual = {arrays.gradResidual, arrays.gradResidual == nullptr ? 0 : whole * hidden};
  args.gradAttended = {arrays.gradAttended, tokens * attention};
  args.gradRaised = {arrays.gradRaised, tokens * ffn};
  args.gradGain = {arrays.gradGain, hidden};
  feedForwardGradientKernel<kHidden><<<dim3(blocks), dim3(tile::kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
  linearGradient(shape.tokens, shape.hidden, shape.ffn,
                 {arrays.gradOutput, arrays.activated, arrays.gradDown, arrays.gradDownBias, arrays.centerDown},
                 stream);
  linearGradient(shape.tokens, shape.ffn, shape.hidden,
                 {arrays.gradRaised, arrays.normalized, arrays.gradUp, arrays.gradUpBias, arrays.centerUp}, stream);
  linearGradient(shape.tokens, shape.hidden, shape.hidden / 2,
                 {arrays.gradInput, arrays.attended, arrays.gradOut, arrays.gradOutBias, arrays.centerOut}, stream);
}

void fragmentMatrices(const FragmentMatrix* matrices, int count, gpu::Stream stream) {
  if (count <= 0 || count > kMaxFragmentMatrices) throw std::invalid_argument("invalid number of fragment matrices");
  FragmentMatrices args{};
  args.count = count;
  for (int i = 0; i < count; ++i) {
    const FragmentMatrix& m = args.matrix[i] = matrices[i];
    if (m.outputs <= 0 || m.groups <= 0 || m.inputs <= 0 || m.run < m.inputs || (m.groups > 1 && m.run % 8 != 0)) {
      throw std::invalid_argument("invalid fragment matrix");
    }
    args.first[i] = args.fragments;
    args.fragments += ((m.outputs + 15) / 16) * ((m.groups * m.run + 15) / 16);
  }
  fragmentMatrixKernel<<<dim3((args.fragments + kFragmentWaves - 1) / kFragmentWaves), dim3(kFragmentThreads), 0,
                         stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
