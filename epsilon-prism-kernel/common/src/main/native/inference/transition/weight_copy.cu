#include "inference/transition/weight_copy.h"

#include "inference/transition/fp16_tiles.h"

namespace prism::PRISM_RULE::transition {
namespace {

using tile::kThreads;

// スレッドは写しの 16 バイトを 1 つずつ受け持つ。その番号 i = ((c·S + s)·2 + upper)·16 + p（S = columns/16）は、W の行 16c + outputLine(p) の、要素
// 16s + 8·upper から続く 8 つ。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void weightCopyKernel(WeightCopyArgs args) {
  const int steps = args.columns / 16;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= args.rows * args.columns / 8) return;
  const int upper = i / 16 % 2;
  const int step = i / 32 % steps;
  const int row = 16 * (i / 32 / steps) + fp16::outputLine(i % 16) - args.zeros;
  const int column = 16 * step + 8 * upper;
  Bounds bounds;
  const size_t to = bounds.index(static_cast<size_t>(i) * 8, 8, args.copy.limit);
  float values[8]{};
  if (row >= 0) {
    const size_t from = bounds.index(static_cast<size_t>(row) * args.columns + column, 8, args.weight.limit);
    unpack8(*reinterpret_cast<const u32x4*>(args.weight.data + from), values);
#pragma unroll
    for (int k = 0; k < 8; ++k) values[k] *= args.scale * (args.gain != nullptr ? args.gain[column + k] : 1.0f);
  }
  *reinterpret_cast<u32x4*>(args.copy.data + to) = half::pack8(values);
  bounds.trap();
}

}  // namespace

void launchWeightCopy(const WeightCopyArgs& args, gpu::Stream stream) {
  const int vectors = args.rows * args.columns / 8;
  weightCopyKernel<<<dim3((vectors + kThreads - 1) / kThreads), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
