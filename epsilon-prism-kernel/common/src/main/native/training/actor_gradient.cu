#include <stdexcept>
#include <string>

#include "inference/transition/actor_forward.h"
#include "training/adam_step.h"
#include "training/layer_launch.h"
#include "backend/training_vectors.h"
#include "training/actor_gradient.h"

namespace prism::PRISM_RULE::training {
namespace {

// 打つ価値（Actor）の、遷移ごとの逆伝播と、係数の 1 歩。順伝播と記号は actor_forward.h。
using namespace actor;

constexpr int kThreads = device::kIndependentThreads;
constexpr int kWaves = kThreads / kWave;

// 逆伝播が、重みの勾配のために遷移ごとに残す値: y₀〜y₃ と、W・A₀〜A₃ の出力の勾配。W の分には r を掛けてあり、入力は z のまま使える。
constexpr int kStates = 2 * kLayers + 1;
constexpr int kStateWidth = kStates * kHidden;

struct ActorGradientArgs {
  int count;
  const int32_t* transitions;
  const uint16_t* input;
  const float *weights, *seeds, *shares;
  float *gradInput, *gradWeights, *centers;
  uint16_t* inputs;
  float* states;
};

// 一覧の遷移の逆伝播。z の勾配を足し、偏りと w・o の勾配も足す。行列の勾配のために、z と各段の入力・出力の勾配を残す。
__global__ __launch_bounds__(kThreads) void actorGradientKernel(ActorGradientArgs args) {
  constexpr int kPanel = 8;
  const int lane = threadIdx.x % kWave;
  const int first = uniform((blockIdx.x * kWaves + threadIdx.x / kWave) * kPanel);
  if (first >= args.count) return;
  const float* __restrict__ w = args.weights;
  int transition[kPanel];
  float seed[kPanel], share[kPanel];
#pragma unroll
  for (int r = 0; r < kPanel; ++r) {
    const int item = min(first + r, args.count - 1);
    transition[r] = args.transitions[item];
    seed[r] = args.seeds[item];
    share[r] = args.shares[item];
  }
#pragma unroll
  for (int r = 0; r < kPanel; ++r) {
    // 端数の束は最後の遷移を重ねて計算し、勾配を 0 にする。
    transition[r] = uniform(transition[r]);
    seed[r] = first + r < args.count ? seed[r] : 0.0f;
    share[r] = first + r < args.count ? share[r] : 0.0f;
  }
  const auto read = [&](int r, int column) {
    return bf16Float(args.input[static_cast<size_t>(transition[r]) * kInput + column]);
  };
  const auto keep = [&](int k, const Units<kPanel>& state) {
#pragma unroll
    for (int r = 0; r < kPanel; ++r) {
      if (first + r < args.count) {
        float* row = args.states + static_cast<size_t>(first + r) * kStateWidth + k * kHidden + lane;
        row[0] = state[r][0];
        row[kWave] = state[r][1];
      }
    }
  };
  const auto center = [&](int k, const Units<kPanel>& state) {
    if (args.centers == nullptr) return;
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      float sum = 0.0f;
#pragma unroll
      for (int r = 0; r < kPanel; ++r) {
        sum = fusedMultiplyAdd(share[r], state[r][h], sum);
      }
      addGlobal(args.centers + kInput + k * kHidden + lane + kWave * h, sum);
    }
  };
  ActorValues<kPanel> values;
  forward<kPanel>(
      values, w, read,
      [&](int k, const Units<kPanel>& state) {
        keep(k, state);
        center(k, state);
      },
      lane);

  // 偏りの勾配を、束の和にしてから足す。
  const auto addUnits = [&](const Units<kPanel>& gradient, float* target, int stride) {
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      float sum = 0.0f;
#pragma unroll
      for (int r = 0; r < kPanel; ++r) {
        sum += gradient[r][h];
      }
      addGlobal(target + (lane + kWave * h) * stride, sum);
    }
  };
  Units<kPanel> delta, raised = {};
#pragma unroll
  for (int h = 0; h < kUnits; ++h) {
    const float output = w[kReadout + lane + kWave * h];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < kPanel; ++r) {
      delta[r][h] = seed[r] * output;
      sum = fusedMultiplyAdd(seed[r], values.last[r][h], sum);
    }
    addGlobal(args.gradWeights + kReadout + lane + kWave * h, sum);
  }
#pragma unroll 1
  for (int k = kLayers - 1; k >= 0; --k) {
    Units<kPanel> inner;
    if (k % 2 == 1) {
#pragma unroll
      for (int r = 0; r < kPanel; ++r) {
#pragma unroll
        for (int h = 0; h < kUnits; ++h) {
          inner[r][h] = 0.5f * delta[r][h];
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < kPanel; ++r) {
        const float* row =
            args.states + static_cast<size_t>(min(first + r, args.count - 1)) * kStateWidth + (k + 1) * kHidden + lane;
#pragma unroll
        for (int h = 0; h < kUnits; ++h) {
          const float state = row[kWave * h];
          inner[r][h] = raised[r][h] * (1.0f - state * state);
        }
      }
    }
    keep(kLayers + 1 + k, inner);
    const float* layer = w + kBlocks + k * kLayer;
    addUnits(inner, args.gradWeights + kBlocks + k * kLayer + kHidden, kHidden + 1);
    Units<kPanel> back = {};
    multiplyUnits(back, inner, [&](int h, int j) { return layer[j * (kHidden + 1) + lane + kWave * h]; }, lane);
#pragma unroll
    for (int r = 0; r < kPanel; ++r) {
#pragma unroll
      for (int h = 0; h < kUnits; ++h) {
        if (k % 2 == 1) {
          raised[r][h] = back[r][h];
        } else {
          delta[r][h] += back[r][h];
        }
      }
    }
  }
  Units<kPanel> scaled;
  float mean[kPanel];
#pragma unroll
  for (int r = 0; r < kPanel; ++r) {
    mean[r] = seed[r] * values.direct[r];
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      delta[r][h] *= 1.0f - values.first[r][h] * values.first[r][h];
      mean[r] = fusedMultiplyAdd(delta[r][h], values.raw[r][h], mean[r]);
      scaled[r][h] = delta[r][h] * values.inverse[r];
    }
    // Σ_j (∂v/∂x_j)·x_j / H。x の成分ごとに足さず、順伝播の積から求める。
    mean[r] = laneSum(mean[r]) / kInput;
  }
  keep(kLayers, scaled);
  addUnits(delta, args.gradWeights + kProjection + kInput, kInput + 1);

#pragma unroll 1
  for (int from = 0; from < kInput; from += kHidden) {
    Units<kPanel> slope;
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      const float linear = w[from + lane + kWave * h];
#pragma unroll
      for (int r = 0; r < kPanel; ++r) {
        slope[r][h] = seed[r] * linear;
      }
    }
    multiplyUnits(
        slope, delta, [&](int h, int j) { return w[kProjection + j * (kInput + 1) + from + lane + kWave * h]; }, lane);
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      const int column = from + lane + kWave * h;
      uint16_t raw[kPanel];
#pragma unroll
      for (int r = 0; r < kPanel; ++r) {
        raw[r] = args.input[static_cast<size_t>(transition[r]) * kInput + column];
      }
      float linear = 0.0f, average = 0.0f;
#pragma unroll
      for (int r = 0; r < kPanel; ++r) {
        const float x = bf16Float(raw[r]) * values.inverse[r];
        linear = fusedMultiplyAdd(seed[r], x, linear);
        average = fusedMultiplyAdd(share[r], x, average);
        if (first + r < args.count) {
          args.inputs[static_cast<size_t>(first + r) * kInput + column] = raw[r];
          args.gradInput[static_cast<size_t>(transition[r]) * kInput + column] +=
              values.inverse[r] * fusedMultiplyAdd(-x, mean[r], slope[r][h]);
        }
      }
      addGlobal(args.gradWeights + column, linear);
      if (args.centers != nullptr) {
        addGlobal(args.centers + column, average);
      }
    }
  }
}

// sum[K] += 組の K 番目の lane が持つ δ · 入力、K = 0〜15。
template <int K = 0>
__device__ __forceinline__ void outerProducts(float (&sum)[kShare], float delta, float input) {
  if constexpr (K < kShare) {
    sum[K] = fusedMultiplyAdd(shareLane<K>(delta), input, sum[K]);
    outerProducts<K + 1>(sum, delta, input);
  }
}

struct ActorProductArgs {
  int count, span;
  const uint16_t* inputs;
  const float* states;
  float* gradWeights;
};

// 行列の勾配 Σ δ·入力 の、出力 32 個 × 入力 32 個の区画。lane が入力の 1 列を受け持ち、δ を組の lane から 1 つずつ配る。
template <bool Projection>
__device__ __forceinline__ void multiplyOuter(const ActorProductArgs& args, int begin, int end, int layer, int units,
                                              int columns, int lane) {
  constexpr int kAhead = 8;  // まとめて読む遷移の数
  float sum[2][kShare] = {};
#pragma unroll 1
  for (int from = begin; from < end; from += kAhead) {
    float input[kAhead], delta[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const int item = min(from + i, end - 1);
      const float* state = args.states + static_cast<size_t>(item) * kStateWidth;
      delta[i] = state[(kLayers + layer) * kHidden + units + lane];
      if constexpr (Projection) {
        input[i] = bf16Float(args.inputs[static_cast<size_t>(item) * kInput + columns + lane]);
      } else {
        input[i] = state[(layer - 1) * kHidden + columns + lane];
      }
    }
    scheduleBoundary();
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      const float value = from + i < end ? input[i] : 0.0f;
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        outerProducts(sum[part], selectHalf(delta[i], part, lane), value);
      }
    }
  }
  float* target = args.gradWeights + (Projection ? kProjection : kBlocks + (layer - 1) * kLayer);
  constexpr int kStride = (Projection ? kInput : kHidden) + 1;
#pragma unroll
  for (int part = 0; part < 2; ++part) {
#pragma unroll
    for (int k = 0; k < kShare; ++k) {
      addGlobal(target + (units + part * kShare + k) * kStride + columns + lane, sum[part][k]);
    }
  }
}

__global__ __launch_bounds__(kThreads) void actorProductKernel(ActorProductArgs args) {
  constexpr int kProjectionTiles = kHidden / kWave * (kInput / kWave);
  constexpr int kLayerTiles = kUnits * kUnits;
  constexpr int kTiles = kProjectionTiles + kLayers * kLayerTiles;
  const int lane = threadIdx.x % kWave;
  const int job = uniform(blockIdx.x * kWaves + threadIdx.x / kWave);
  const int tile = job % kTiles, begin = job / kTiles * args.span;
  if (begin >= args.count) return;
  const int end = min(begin + args.span, args.count);
  if (tile < kProjectionTiles) {
    constexpr int kColumnTiles = kInput / kWave;
    multiplyOuter<true>(args, begin, end, 0, tile / kColumnTiles * kWave, tile % kColumnTiles * kWave, lane);
  } else {
    const int rest = tile - kProjectionTiles, part = rest % kLayerTiles;
    multiplyOuter<false>(args, begin, end, 1 + rest / kLayerTiles, part / kUnits * kWave, part % kUnits * kWave, lane);
  }
}

// 出力 1 つの重み。at は重みの列の中の始まり、inputs は入力の数。偏りの項があれば重みに続き、center はその層の入力の平均の始まり。無ければ -1。
struct ActorRow {
  int at, inputs, center;

  __device__ __forceinline__ explicit ActorRow(int row) {
    if (row < kHidden) {
      *this = {kProjection + row * (kInput + 1), kInput, 0};
    } else if (row < (1 + kLayers) * kHidden) {
      const int rest = row - kHidden;
      *this = {kBlocks + rest * (kHidden + 1), kHidden, kInput + rest / kHidden * kHidden};
    } else if (row == (1 + kLayers) * kHidden) {
      *this = {0, kInput, -1};
    } else {
      *this = {kReadout, kHidden, -1};
    }
  }

 private:
  __device__ __forceinline__ ActorRow(int first, int count, int mean) : at(first), inputs(count), center(mean) {}
};
constexpr int kActorRows = (1 + kLayers) * kHidden + 2;

struct ActorStepArgs {
  AdamStep step;
  float rate, offset;
  ActorState state;
};

// 重み W・偏り b の行ごとに、X = 勾配 − (b の勾配)·c、D = adam(X) を求め、重みに D を、偏りの項に offset·adam(b の勾配) − D·c を足す。c は入力の平均。
__global__ __launch_bounds__(kThreads) void actorStepKernel(ActorStepArgs args) {
  const int lane = threadIdx.x % kWave;
  const int index = uniform(blockIdx.x * kWaves + threadIdx.x / kWave);
  if (index >= kActorRows) return;
  const ActorRow row(index);
  const ActorState& s = args.state;
  const auto move = [&](int at, float gradient) {
    s.gradient[at] = 0.0f;
    return adamMove(args.step, gradient, s.first[at], s.second[at], args.rate);
  };
  const int bias = row.at + row.inputs;
  const float slope = row.center < 0 ? 0.0f : readLane(s.gradient[bias], 0);
  float shift = 0.0f;
  for (int j = lane; j < row.inputs; j += kWave) {
    const float mean = row.center < 0 ? 0.0f : s.means[row.center + j];
    const float own = move(row.at + j, fusedMultiplyAdd(-slope, mean, s.gradient[row.at + j]));
    s.weights[row.at + j] += own;
    shift = fusedMultiplyAdd(own, mean, shift);
  }
  if (row.center < 0) return;
  shift = laneSum(shift);
  if (lane == 0) {
    s.weights[bias] += args.offset * move(bias, slope) - shift;
  }
}

}  // namespace

size_t actorMemory(int count) {
  Slices slices(nullptr);
  slices.take<uint16_t>(static_cast<size_t>(count) * kInput);
  slices.take<float>(static_cast<size_t>(count) * kStateWidth);
  return slices.used();
}

void actorGradient(int count, const ActorGradients& arrays, void* scratch, gpu::Stream stream) {
  constexpr int kPanels = 8 * kWaves, kTiles = 32, kSpan = 256;
  Slices slices(scratch);
  auto* inputs = slices.take<uint16_t>(static_cast<size_t>(count) * kInput);
  auto* states = slices.take<float>(static_cast<size_t>(count) * kStateWidth);
  actorGradientKernel<<<dim3(blocks(count, kPanels)), dim3(kThreads), 0, stream>>>(
      {count, arrays.transitions, arrays.input, arrays.weights, arrays.seeds, arrays.shares, arrays.gradInput,
       arrays.gradWeights, arrays.centers, inputs, states});
  actorProductKernel<<<dim3(blocks(count, kSpan) * kTiles / kWaves), dim3(kThreads), 0, stream>>>(
      {count, kSpan, inputs, states, arrays.gradWeights});
  PRISM_GPU(gpu::lastError());
}

void actorStep(const AdamStep& step, float rate, float offset, const ActorState& state, gpu::Stream stream) {
  actorStepKernel<<<dim3(blocks(kActorRows, kWaves)), dim3(kThreads), 0, stream>>>({step, rate, offset, state});
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
