#include "training/actor_values.h"

#include "backend/training_vectors.h"
#include "inference/transition/actor_forward.h"

namespace prism::PRISM_RULE::training {
namespace {

constexpr int kThreads = device::kIndependentThreads;
constexpr int kPanel = 16;  // ウェーブが受け持つ遷移の数
constexpr int kGroup = kThreads / kWave * kPanel;

__global__ __launch_bounds__(kThreads) void actorValueKernel(Span<const uint16_t> input, int transitions,
                                                             const float* __restrict__ w, Span<float> value) {
  using namespace actor;
  const int lane = threadIdx.x % kWave;
  const int first = uniform(blockIdx.x * kGroup + threadIdx.x / kWave * kPanel);
  if (first >= transitions) return;
  Bounds bounds;
  ActorValues<kPanel> values;
  // 端数の束は最後の遷移を重ねて計算し、書き込みだけを省く。
  forward<kPanel>(
      values, w,
      [&](int r, int column) {
        const size_t at = static_cast<size_t>(min(first + r, transitions - 1)) * kInput + column;
        return bf16Float(input.data[bounds.index(at, 1, input.limit)]);
      },
      [](int, const Units<kPanel>&) {}, lane);
  float output[kUnits];
#pragma unroll
  for (int h = 0; h < kUnits; ++h) {
    output[h] = w[kReadout + lane + kWave * h];
  }
#pragma unroll
  for (int r = 0; r < kPanel; ++r) {
    float sum = values.direct[r];
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      sum = fusedMultiplyAdd(output[h], values.last[r][h], sum);
    }
    sum = laneSum(sum);
    if (lane == r && first + r < transitions) {
      value.data[bounds.index(first + r, 1, value.limit)] = sum;
    }
  }
  bounds.trap();
}

}  // namespace

void launchActorValues(Span<const uint16_t> input, int transitions, const float* weights, Span<float> value,
                       gpu::Stream stream) {
  if (transitions <= 0) return;
  actorValueKernel<<<dim3((transitions + kGroup - 1) / kGroup), dim3(kThreads), 0, stream>>>(input, transitions,
                                                                                             weights, value);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
