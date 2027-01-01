#include "inference/composed/feed_forward.h"

#include "inference/composed/bf16_tiles.h"
#include "inference/feed_forward_tiles.h"
#include "inference/width.h"

namespace prism::composed {
namespace {

using bf16::MlpShared;
using tile::kThreads;

static_assert(sizeof(MlpShared) + sizeof(float) * kRows <= device::kStaticSharedBytes);

struct Block {
  const MlpSegment& segment;
  int first;
  int rows;
};

__device__ __forceinline__ Block mlpBlock(const MlpLayer& layer, int split) {
  const int block = blockIdx.x;
  const auto& segment = layer.segment[block >= split];
  const int offset = (block >= split ? block - split : block) * kRows;
  return {segment, segment.firstToken + offset, min(kRows, segment.tokens - offset)};
}

__device__ __forceinline__ void update(MlpShared& shared, const MlpLayer& layer, const Block& block, Bounds& bounds) {
  const int tid = threadIdx.x;
  tile::stageTile<kHidden>(shared.stream, layer.x.data, layer.x.limit, block.first, block.rows, tid, bounds);
  tile::stageTile<kAttention>(shared.inner, layer.o.data, layer.o.limit, block.first, block.rows, tid, bounds);
  tile::barrier();
  bf16::mlpStage(shared, block.segment.weights, block.segment.ffn, layer.epsilon, bounds);
}

// 残差と 1/rms を 2 組の正規化で共有する。固定トークンを含むタイルもイベントの行だけを書き出す。
__device__ __forceinline__ void eventKeyValues(MlpShared& shared, const MlpArgs& args, int token0, int rows, int tid,
                                               Bounds& bounds) {
  constexpr int kVectors = kHidden / 8;
  constexpr int kPasses = kRows * kVectors / kThreads;
  __shared__ float inverse[kRows];  // 行の r
  bf16::rowInverses(shared, inverse, args.layer.epsilon, tid);
  u32x4 x[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int index = tid + pass * kThreads;
    x[pass] = *reinterpret_cast<const u32x4*>(&shared.stream[index / kVectors][index % kVectors * 8]);
  }
  const int first = max(args.fixedTokens - token0, 0);  // タイルの中で最初のイベントの行
  for (int j = 0; j < kEventKeyValues; ++j) {
    const EventKeyValue& keyValue = args.eventKeyValue[j];
    // 残差と前の組を全ウェーブが読み終えてから stream を上書きする。
    tile::barrier();
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
      const int index = tid + pass * kThreads;
      const int at = index / kVectors;
      const int col = index % kVectors * 8;
      *reinterpret_cast<u32x4*>(&shared.stream[at][col]) =
          bf16::normalize8(x[pass], keyValue.gain.data, keyValue.gain.limit, col, inverse[at], bounds);
    }
    tile::barrier();
    bf16::projectKeyValue(shared.stream, keyValue.weight, keyValue.bias, bounds);
    tile::storeTile<kHidden>(keyValue.destination.data, keyValue.destination.limit, shared.stream,
                             token0 - args.fixedTokens, rows, tid, bounds, first);
  }
}

__global__ __launch_bounds__(kThreads) void mlpKernel(MlpArgs args, int split) {
  __shared__ MlpShared shared;
  const int tid = threadIdx.x;
  const Block block = mlpBlock(args.layer, split);
  Bounds bounds;
  update(shared, args.layer, block, bounds);
  const int stored = min(block.rows, args.fixedTokens - block.first);
  if (stored > 0)
    tile::storeTile<kHidden>(args.layer.x.data, args.layer.x.limit, shared.stream, block.first, stored, tid, bounds);
  bf16::normalizeStore(shared.stream, args.nextNorm.data, args.nextNorm.limit, args.layer.epsilon, args.normalized.data,
                       args.normalized.limit, block.first, block.rows, tid, bounds);
  if (args.projectEvents && block.first + block.rows > args.fixedTokens)
    eventKeyValues(shared, args, block.first, block.rows, tid, bounds);
  bounds.trap();
}

__global__ __launch_bounds__(kThreads) void mlpKvKernel(MlpKvArgs args, int split) {
  __shared__ MlpShared shared;
  const int tid = threadIdx.x;
  const Block block = mlpBlock(args.layer, split);
  Bounds bounds;
  update(shared, args.layer, block, bounds);
  const auto norm = block.segment.finalNorm;
  bf16::normalizeTile(shared.stream, norm.data, norm.limit, args.layer.epsilon, tid, bounds);
  tile::barrier();
  tile::storeTile<kHidden>(args.state.data, args.state.limit, shared.stream, block.first, block.rows, tid, bounds);
  bf16::projectKeyValue(shared.stream, args.weight, args.bias, bounds);
  bf16::storeRowMajorFixed(args.memory, shared.stream, args.layout, block.first, block.rows, tid, bounds);
  bounds.trap();
}

// 2 段目の局・席・牌は、最後の層が正規化した状態から射影する。
__global__ __launch_bounds__(kThreads) void keyValueKernel(KeyValueArgs args) {
  __shared__ __align__(16) uint16_t shared[kRows][kHidden + tile::kPad];
  const int tid = threadIdx.x;
  const int first = blockIdx.x * kRows;
  const int rows = min(kRows, args.layout.fixed() * args.layout.rows - first);
  Bounds bounds;
  tile::stageTile<kHidden>(shared, args.state.data, args.state.limit, first, rows, tid, bounds);
  tile::barrier();
  bf16::projectKeyValue(shared, args.weight, args.bias, bounds);
  bf16::storeRowMajorFixed(args.memory, shared, args.layout, first, rows, tid, bounds);
  bounds.trap();
}

// 写しの 8 要素ずつを受け持つ。i = ((c·steps + s)·2 + upper)·16 + r。
__global__ __launch_bounds__(kThreads) void mlpFragmentKernel(MlpFragmentArgs args) {
  const int steps = args.columns / 16;
  const int vectors = args.rows * args.columns / 8;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= vectors) {
    return;
  }
  const int r = i % 16;
  const int upper = (i / 16) % 2;
  const int s = (i / 32) % steps;
  const int c = i / 32 / steps;
  Bounds bounds;
  const size_t row = 16 * c + r;
  const size_t from = bounds.index(row * args.columns + 16 * s + 8 * upper, 8, args.weight.limit);
  const size_t to = bounds.index(static_cast<size_t>(i) * 8, 8, args.fragments.limit);
  *reinterpret_cast<u32x4*>(args.fragments.data + to) = *reinterpret_cast<const u32x4*>(args.weight.data + from);
  bounds.trap();
}

int blocks(int rows) { return (rows + kRows - 1) / kRows; }

}  // namespace

void launchMlpFragments(const MlpFragmentArgs& args, gpu::Stream stream) {
  const int vectors = args.rows * args.columns / 8;
  mlpFragmentKernel<<<dim3((vectors + kThreads - 1) / kThreads), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void launchMlp(const MlpArgs& args, gpu::Stream stream) {
  const int split = blocks(args.layer.segment[0].tokens);
  mlpKernel<<<dim3(split + blocks(args.layer.segment[1].tokens)), dim3(kThreads), 0, stream>>>(args, split);
  PRISM_GPU(gpu::lastError());
}

void launchMlpKv(const MlpKvArgs& args, gpu::Stream stream) {
  const int split = blocks(args.layer.segment[0].tokens);
  mlpKvKernel<<<dim3(split + blocks(args.layer.segment[1].tokens)), dim3(kThreads), 0, stream>>>(args, split);
  PRISM_GPU(gpu::lastError());
}

void launchKeyValue(const KeyValueArgs& args, gpu::Stream stream) {
  keyValueKernel<<<dim3(blocks(args.layout.fixed() * args.layout.rows)), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::composed
