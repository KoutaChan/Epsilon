#include "inference/transition/feed_forward.h"

namespace prism::PRISM_RULE::transition {
namespace {

using tile::kThreads;
using tile::kWaves;

constexpr int kEventRows = 32;  // ワークグループが受け持つイベントの数

__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void feedForwardKernel(FeedForwardArgs args) {
  constexpr int kRows = device::kMlpRows;
  using Shared = fp16::MlpShared<kHidden, kRows, device::kMlpChunks>;
  static_assert(sizeof(Shared) <= device::kStaticSharedBytes, "the tile exceeds the static shared memory");
  __shared__ Shared shared;
  const int tid = threadIdx.x;
  const int first = blockIdx.x * kRows;
  const int rows = min(kRows, args.tokens - first);
  Bounds bounds;
  tile::stageTile<kHidden>(shared.stream, args.x.data, args.x.limit, first, rows, tid, bounds);
  tile::stageTile<kAttention>(shared.inner, args.o.data, args.o.limit, first, rows, tid, bounds);
  const fp16::Place at;
  u32x4 next[kRows / 16][kHidden / 16 / kWaves];
  fp16::mlpStage(next, shared, args.weights, args.ffn, args.epsilon, bounds);
  fp16::storeOwn<kHidden>(args.x.data, args.x.limit, next, at, first, rows, bounds);
  bounds.trap();
}

__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void eventKeyValueKernel(EventKeyValueArgs args) {
  constexpr int kRows = kEventRows;
  __shared__ __align__(16) uint16_t shared[kRows][kHidden + tile::kPad];
  __shared__ int target[kRows];  // 表の行
  constexpr int kVectors = kHidden / 8;
  const int tid = threadIdx.x;
  const int first = blockIdx.x * kRows;
  const int rows = min(kRows, *args.missing.count - first);
  if (rows <= 0) return;
  Bounds bounds;
  if (tid < rows) {
    target[tid] = args.missing.events.data[bounds.index(first + tid, 1, args.missing.events.limit)].row;
  }
  fp16::stageScaledTile<kHidden>(shared, args.x.data, args.x.limit, first, rows, args.epsilon, tid, bounds);
  fp16::projectTile<kHidden, kHidden, fp16::ColumnOrder>(shared, args.weight, args.bias, bounds);
  for (int i = tid; i < rows * kVectors; i += kThreads) {
    const int row = i / kVectors;
    const int column = i % kVectors * 8;
    const size_t to = bounds.index(static_cast<size_t>(target[row]) * kHidden + column, 8, args.keyValues.limit);
    *reinterpret_cast<u32x4*>(args.keyValues.data + to) = tile::line(shared, row, column);
  }
  bounds.trap();
}

dim3 blocksOf(int tokens, int rows) { return dim3((tokens + rows - 1) / rows); }

}  // namespace

void launchFeedForward(const FeedForwardArgs& args, gpu::Stream stream) {
  feedForwardKernel<<<blocksOf(args.tokens, device::kMlpRows), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void launchEventKeyValues(const EventKeyValueArgs& args, gpu::Stream stream) {
  if (args.events == 0) return;
  eventKeyValueKernel<<<blocksOf(args.events, kEventRows), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
