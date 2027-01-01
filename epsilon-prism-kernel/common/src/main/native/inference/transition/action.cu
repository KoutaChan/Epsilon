#include "inference/transition/action.h"

#include "inference/half_precision.h"
#include "inference/plan.h"
#include "inference/width.h"

namespace prism::PRISM_RULE::transition {
namespace {

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / kWave;
constexpr int kColumns = kHidden / kWave;  // 表現のうち、1 つの lane が持つ列の数

// 手 action の遷移。
struct OwnTransitions {
  int first;
  int count;

  __device__ __forceinline__ OwnTransitions(const ActionTable& table, int action, Bounds& bounds) {
    const int source = table.read(action, table.column.representative, bounds);
    first = table.read(source, table.column.firstTransition, bounds);
    count = table.read(source, table.column.transitions, bounds);
  }
};

// lane が手を 1 つずつ受け持つ。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void valueKernel(ActionArgs args, int actions, Span<float> values) {
  const int action = blockIdx.x * kThreads + threadIdx.x;
  if (action >= actions) return;
  Bounds bounds;
  const OwnTransitions own(args.actions, action, bounds);
  const auto value = [&](int i) { return args.value.data[bounds.index(own.first + i, 1, args.value.limit)]; };
  float high = -INFINITY;
  for (int i = 0; i < own.count; ++i) high = fmaxf(high, value(i));
  float total = 0.0f;
  float sum = 0.0f;
  for (int i = 0; i < own.count; ++i) {
    const float weight = expf((value(i) - high) / args.temperature);
    total += weight;
    sum = fusedMultiplyAdd(weight, value(i), sum);
  }
  values.data[bounds.index(action, 1, values.limit)] = sum / total;
  bounds.trap();
}

// 手の表現のうち、列 column から続く、lane の受け持ちの列。FP32 で、遷移の順に足す。
__device__ __forceinline__ void mixTransitions(const ActionArgs& args, int action, int column, float (&row)[kColumns],
                                               Bounds& bounds) {
  static_assert(kColumns == 8, "a lane reads one vector");
  const OwnTransitions own(args.actions, action, bounds);
  const auto logit = [&](int i) {
    return args.value.data[bounds.index(own.first + i, 1, args.value.limit)] / args.temperature;
  };
  const auto read = [&](int i, float (&values)[kColumns]) {
    const size_t at = static_cast<size_t>(own.first + i) * kHidden + column;
    half::unpack8(
        *reinterpret_cast<const u32x4*>(args.transition.data + bounds.index(at, kColumns, args.transition.limit)),
        values);
  };
  if (own.count == 1) {
    read(0, row);
  } else {
    float high = -INFINITY;
    for (int i = 0; i < own.count; ++i) high = fmaxf(high, logit(i));
    float total = 0.0f;
    for (int i = 0; i < own.count; ++i) total += expf(logit(i) - high);
#pragma unroll
    for (int c = 0; c < kColumns; ++c) row[c] = 0.0f;
    for (int i = 0; i < own.count; ++i) {
      const float weight = expf(logit(i) - high) / total;
      float values[kColumns];
      read(i, values);
#pragma unroll
      for (int c = 0; c < kColumns; ++c) row[c] = fusedMultiplyAdd(weight, values[c], row[c]);
    }
  }
#pragma unroll
  for (int c = 0; c < kColumns; ++c) row[c] *= args.scale;
}

// ウェーブが手を 1 つずつ受け持つ。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void vectorKernel(ActionArgs args, int actions, Span<float> vectors) {
  const int column = threadIdx.x % kWave * kColumns;
  const int action = uniform(blockIdx.x * kWaves + threadIdx.x / kWave);
  if (action >= actions) return;
  Bounds bounds;
  float row[kColumns];
  mixTransitions(args, action, column, row, bounds);
  float* target = vectors.data + bounds.index(static_cast<size_t>(action) * kHidden + column, kColumns, vectors.limit);
#pragma unroll
  for (int c = 0; c < kColumns; ++c) target[c] = row[c];
  bounds.trap();
}

// ウェーブの lane が持つ値を、全ての lane に配る。
__device__ __forceinline__ float sharedValue(float value, int lane) {
  return device::bits<float>(device::laneWord(device::bits<uint32_t>(value), lane));
}

// ウェーブが手を 1 つずつ受け持つ。学習側がホストで縮める時と同じ順に足すので、値もビットまで同じになる。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void projectedKernel(ActionArgs args, const float* __restrict__ projection,
                                                                int actions, Span<float> vectors) {
  const int lane = threadIdx.x % kWave;
  const int action = uniform(blockIdx.x * kWaves + threadIdx.x / kWave);
  if (action >= actions) return;
  Bounds bounds;
  float row[kColumns];
  mixTransitions(args, action, lane * kColumns, row, bounds);
  float square = 0.0f;
  for (int l = 0; l < kWave; ++l) {
    float sum = square;
#pragma unroll
    for (int c = 0; c < kColumns; ++c) sum += row[c] * row[c];
    square = sharedValue(sum, l);
  }
  const float scale = static_cast<float>(1.0 / sqrt(static_cast<double>(square / kHidden) + 1e-6));
#pragma unroll
  for (int c = 0; c < kColumns; ++c) row[c] *= scale;
  // lane は出力の列を 1 つずつ受け持ち、入力の列を 4 つずつまとめて足していく。
  const int column = lane % kProjected;
  float result = 0.0f;
  for (int l = 0; l < kWave; ++l) {
    const float* weight = projection + (l * kColumns) * kProjected + column;
#pragma unroll
    for (int c = 0; c < kColumns; c += 4) {
      float part = sharedValue(row[c], l) * weight[c * kProjected];
#pragma unroll
      for (int i = 1; i < 4; ++i) part += sharedValue(row[c + i], l) * weight[(c + i) * kProjected];
      result += part;
    }
  }
  if (lane < kProjected) {
    vectors.data[bounds.index(static_cast<size_t>(action) * kProjected + column, 1, vectors.limit)] = result;
  }
  bounds.trap();
}

}  // namespace

void launchActionValues(const ActionArgs& args, int actions, Span<float> values, gpu::Stream stream) {
  valueKernel<<<dim3((actions + kThreads - 1) / kThreads), dim3(kThreads), 0, stream>>>(args, actions, values);
  PRISM_GPU(gpu::lastError());
}

void launchActionVectors(const ActionArgs& args, int actions, const float* projection, Span<float> vectors,
                         gpu::Stream stream) {
  if (actions == 0) return;
  const dim3 blocks((actions + kWaves - 1) / kWaves);
  if (projection != nullptr) {
    projectedKernel<<<blocks, dim3(kThreads), 0, stream>>>(args, projection, actions, vectors);
  } else {
    vectorKernel<<<blocks, dim3(kThreads), 0, stream>>>(args, actions, vectors);
  }
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
