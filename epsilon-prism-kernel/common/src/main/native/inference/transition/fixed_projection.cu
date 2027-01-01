#include "inference/transition/fixed_projection.h"

#include "inference/transition/row_projection.h"

namespace prism::PRISM_RULE::transition {
namespace {

using tile::kThreads;

__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void projectionKernel(ProjectionArgs args) {
  constexpr int kQueryTiles = kAttention / 16;
  __shared__ projection::Tile shared;
  __shared__ float inverse[projection::kRows];  // 1/rms
  Bounds bounds;
  projection::stageRows(shared, args.x, args.layout, bounds, [&](int row, int, const auto& share, const auto& values) {
    const float own = fp16::inverseRms<kHidden>(values, args.epsilon);
    if (share.place == 0) inverse[row] = own;
  });
  const int rows = projection::remainingRows(args.layout.rows * kFixed);
  projection::projectRows<3 * kAttention>(
      shared, args.weight, args.bias, rows, bounds, [&](int row) { return inverse[row]; },
      [&](int row, int columnTile, int part, const u32x4& values) {
        const bool query = columnTile < kQueryTiles;
        const Span<uint16_t>& to = query ? args.query : args.keyValue;
        const int width = query ? kAttention : 2 * kAttention;
        const int column = 16 * (query ? columnTile : columnTile - kQueryTiles) + 8 * part;
        const size_t at = bounds.index(static_cast<size_t>(shared.target[row]) * width + column, 8, to.limit);
        *reinterpret_cast<u32x4*>(to.data + at) = values;
      });
  bounds.trap();
}

// FP16 の 8 列 [column, column + 8) の正規化 ⌊⌊x·⌊r⌉⌉·g⌉。
__device__ __forceinline__ u32x4 normalize(const u32x4& x, const Span<const float>& gain, int column, float r,
                                           Bounds& bounds) {
  const auto* gains = reinterpret_cast<const f32x4*>(gain.data + bounds.index(column, 8, gain.limit));
  const f32x4 low = gains[0];
  const f32x4 high = gains[1];
  const u32x4 scaled = half::scale8(x, r);
  u32x4 normalized;
  normalized[0] = half::multiply(scaled[0], low[0], low[1]);
  normalized[1] = half::multiply(scaled[1], low[2], low[3]);
  normalized[2] = half::multiply(scaled[2], high[0], high[1]);
  normalized[3] = half::multiply(scaled[3], high[2], high[3]);
  return normalized;
}

__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void memoryKernel(MemoryArgs args) {
  __shared__ projection::Tile shared;
  Bounds bounds;
  const int rows = projection::remainingRows(args.layout.rows * kFixed);
  projection::stageRows(shared, args.x, args.layout, bounds, [&](int row, int token, const auto& share, auto& values) {
    const float inverse = fp16::inverseRms<kHidden>(values, args.epsilon);
#pragma unroll
    for (int c = 0; c < share.kParts; ++c) {
      values[c] = normalize(values[c], args.gain, share.column(c), inverse, bounds);
    }
    if (row >= rows) return;
#pragma unroll
    for (int c = 0; c < share.kParts; ++c) {
      const size_t at = bounds.index(static_cast<size_t>(token) * kHidden + share.column(c), 8, args.state.limit);
      *reinterpret_cast<u32x4*>(args.state.data + at) = values[c];
    }
  });
  projection::projectMemory(shared, args.weight, args.bias, args.memory, args.layout.rows * kFixed, bounds);
  bounds.trap();
}

__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void rereadMemoryKernel(RereadMemoryArgs args) {
  __shared__ projection::Tile shared;
  Bounds bounds;
  projection::stageRows(shared, args.state, args.layout, bounds, [](int, int, const auto&, const auto&) {});
  projection::projectMemory(shared, args.weight, args.bias, args.memory, args.layout.rows * kFixed, bounds);
  bounds.trap();
}

}  // namespace

void launchProjection(const ProjectionArgs& args, gpu::Stream stream) {
  projectionKernel<<<projection::blocks(args.layout), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void launchMemory(const MemoryArgs& args, gpu::Stream stream) {
  memoryKernel<<<projection::blocks(args.layout), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void launchRereadMemory(const RereadMemoryArgs& args, gpu::Stream stream) {
  rereadMemoryKernel<<<projection::blocks(args.layout), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
