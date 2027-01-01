#include "training/event_groups.h"
#include "training/trunk.h"
#include "training/layer_launch.h"
#include "training/layer_tiles.h"

namespace prism::PRISM_RULE::training {
namespace {

constexpr int kAhead = 4;       // 続けて読む行の数
constexpr int kMeanSpan = 128;  // 平均に足すカーネルの、スレッドが受け持つ中身の数

struct RepeatedRowsArgs {
  const int32_t* starts;
  Span<uint16_t> rows;
  int repeated, vectors;
};

// 2 つ以上のイベントが持つ中身の、イベントごとの行の和。スレッドは、1 つの中身の 8 成分を受け持つ。
__global__ __launch_bounds__(kWave) void repeatedRowsKernel(RepeatedRowsArgs args) {
  const int item = blockIdx.x * kWave + threadIdx.x, content = item / args.vectors;
  if (content >= args.repeated) return;
  const int vector = item - content * args.vectors;
  const int end = args.starts[content + 1];
  const Span<const uint16_t> rows{args.rows.data, args.rows.limit};
  Bounds bounds;
  float sum[8] = {};
  for (int row = args.starts[content]; row < end; row += kAhead) {
    u32x4 parts[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      parts[i] = loadResult(rows, static_cast<uint32_t>(min(row + i, end - 1) * args.vectors + vector) * 8, bounds);
    }
    device::scheduleLoads();
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      if (row + i >= end) break;
      float values[8];
      unpack8(parts[i], values);
#pragma unroll
      for (int v = 0; v < 8; ++v) sum[v] += values[v];
    }
  }
  storeResult(args.rows, static_cast<uint32_t>(item) * 8, RoundedVector(sum), bounds);
  bounds.trap();
}

struct RepeatedMeanArgs {
  const int32_t* starts;
  Span<const uint16_t> rows;
  float* mean;
  int repeated, width, inputs;
  float share;
};

// 入力の平均に、2 つ以上のイベントが持つ中身の、2 つ目からのイベントの分を足す。スレッドは、入力の 8 成分の、続きの kMeanSpan 個の中身を受け持つ。
__global__ __launch_bounds__(kWave) void repeatedMeanKernel(RepeatedMeanArgs args) {
  const int first = 8 * (blockIdx.x * kWave + threadIdx.x);
  if (first >= args.inputs) return;
  const int begin = blockIdx.y * kMeanSpan, end = min(begin + kMeanSpan, args.repeated);
  Bounds bounds;
  float sum[8] = {};
  for (int content = begin; content < end; content += kAhead) {
    u32x4 rows[kAhead];
    int starts[kAhead + 1];
#pragma unroll
    for (int i = 0; i <= kAhead; ++i) starts[i] = args.starts[min(content + i, args.repeated)];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      rows[i] = loadResult(args.rows, static_cast<uint32_t>(min(content + i, end - 1) * args.width + first), bounds);
    }
    device::scheduleLoads();
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      if (content + i >= end) break;
      const float more = static_cast<float>(starts[i + 1] - starts[i] - 1);
      float values[8];
      unpack8(rows[i], values);
#pragma unroll
      for (int v = 0; v < 8; ++v) sum[v] = fusedMultiplyAdd(values[v], more, sum[v]);
    }
  }
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    if (first + v < args.inputs) addGlobal(args.mean + first + v, sum[v] * args.share);
  }
  bounds.trap();
}

}  // namespace

void addRepeatedRows(const TrunkShape& s, const EventGroups& groups, int width, uint16_t* rows, gpu::Stream stream) {
  if (s.repeated == 0) return;
  const int vectors = width / 8;
  repeatedRowsKernel<<<dim3(blocks(static_cast<int64_t>(s.repeated) * vectors, kWave)), dim3(kWave), 0, stream>>>(
      {groups.starts, {rows, static_cast<size_t>(s.events + s.repeated) * width}, s.repeated, vectors});
  PRISM_GPU(gpu::lastError());
}

void addRepeatedMean(const TrunkShape& s, const EventGroups& groups, const uint16_t* rows, int width, int inputs,
                     int averaged, float* mean, gpu::Stream stream) {
  if (s.repeated == 0 || mean == nullptr) return;
  repeatedMeanKernel<<<dim3(blocks(inputs, 8 * kWave), blocks(s.repeated, kMeanSpan)), dim3(kWave), 0, stream>>>(
      {groups.starts,
       {rows, static_cast<size_t>(s.contents) * width},
       mean,
       s.repeated,
       width,
       inputs,
       1.0f / static_cast<float>(averaged)});
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
