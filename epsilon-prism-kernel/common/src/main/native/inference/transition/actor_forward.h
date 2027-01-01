// 打つ価値（Actor）の、遷移ごとの順伝播。z は遷移の表現（BF16）で、ほかは全て FP32。
//
//   r = rsqrt(mean(z²) + ε)、x = z·r、y₀ = tanh(x·Wᵀ + b)
//   y₁ = tanh(y₀·A₀ᵀ + b₀)、y₂ = y₀ + ½·(y₁·A₁ᵀ + b₁)、y₃ = tanh(y₂·A₂ᵀ + b₂)、y₄ = y₂ + ½·(y₃·A₃ᵀ + b₃)
//   v = x·w + y₄·o
//
// ウェーブが続きの遷移 Panel 個を受け持ち、隠れ層の 64 成分は、lane が 2 つ（lane と lane + 32）ずつ持つ。積では、16 lane の組が 1 つずつ持つ
// 入力の 16 成分を、1 つずつ組の全員に配って足し込む。遷移の間で重みを使い回し、共有メモリは使わない。
#pragma once

#include "inference/lane_sum.h"
#include "inference/transition/actor_layout.h"

namespace prism::PRISM_RULE::actor {

inline constexpr float kRmsEpsilon = 1e-6f;
inline constexpr int kShare = 16;               // 組の lane の数
inline constexpr int kUnits = kHidden / kWave;  // lane が持つ、隠れ層の成分の数

template <int Panel>
using Units = float[Panel][kUnits];

// FP32 の tanh。0 の近くの誤差は、値の大きさに依らず約 6e-8。
__device__ __forceinline__ float tanhFast(float value) {
  return 1.0f - 2.0f * fastReciprocal(1.0f + fastExp2(value * 2.8853900817779268f));
}

// sum += 組の K 番目の lane が持つ入力 · 重みの K 番目、K = 0〜15。
template <int K = 0, int Panel>
__device__ __forceinline__ void shareProducts(Units<Panel>& sum, const float (&input)[Panel],
                                              const float (&weights)[kUnits][kShare]) {
  if constexpr (K < kShare) {
#pragma unroll
    for (int r = 0; r < Panel; ++r) {
      const float value = shareLane<K>(input[r]);
#pragma unroll
      for (int h = 0; h < kUnits; ++h) {
        sum[r][h] = fusedMultiplyAdd(value, weights[h][K], sum[r][h]);
      }
    }
    // 配った値をまとめて先に作ると、レジスタがあふれる。
    scheduleBoundary();
    shareProducts<K + 1>(sum, input, weights);
  }
}

// ウェーブが 1 つずつ持つ 32 成分のうち、前の 16 成分（part = 0）か後の 16 成分（part = 1）を、組の lane の順に持たせる。
__device__ __forceinline__ float selectHalf(float own, int part, int lane) {
  const float other = swapHalves(own);
  return lane / kShare == part ? own : other;
}

// sum += 64 成分の入力との積。weight(h, k) は、入力の成分 k に掛ける、lane が持つ h 番目の出力の重み。
template <int Panel, class Weight>
__device__ __forceinline__ void multiplyUnits(Units<Panel>& sum, const Units<Panel>& input, const Weight& weight,
                                              int lane) {
#pragma unroll 1
  for (int first = 0; first < kHidden; first += kShare) {
    float weights[kUnits][kShare], shared[Panel];
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
#pragma unroll
      for (int k = 0; k < kShare; ++k) {
        weights[h][k] = weight(h, first + k);
      }
    }
#pragma unroll
    for (int r = 0; r < Panel; ++r) {
      shared[r] = selectHalf(first < kWave ? input[r][0] : input[r][1], first / kShare % 2, lane);
    }
    scheduleBoundary();
    shareProducts(sum, shared, weights);
  }
}

// 順伝播の終わりの値。raw は偏りを足す前の x·Wᵀ、direct は x·w の、lane の受け持ちの分。
template <int Panel>
struct ActorValues {
  Units<Panel> raw, first, last;
  float inverse[Panel], direct[Panel];
};

// 順伝播。read(r, column) は遷移 r の成分を読み、keep(k, y) は y₀〜y₃ を順に受け取る。
template <int Panel, class Read, class Keep>
__device__ __forceinline__ void forward(ActorValues<Panel>& values, const float* __restrict__ w, const Read& read,
                                        const Keep& keep, int lane) {
  Units<Panel> sum = {};
  float square[Panel] = {}, linear[Panel] = {};
#pragma unroll 1
  for (int first = 0; first < kInput; first += kWave) {
    const float slope = w[first + lane];
    float input[Panel];
#pragma unroll
    for (int r = 0; r < Panel; ++r) {
      input[r] = read(r, first + lane);
    }
#pragma unroll
    for (int r = 0; r < Panel; ++r) {
      square[r] = fusedMultiplyAdd(input[r], input[r], square[r]);
      linear[r] = fusedMultiplyAdd(input[r], slope, linear[r]);
    }
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
      float weights[kUnits][kShare], shared[Panel];
#pragma unroll
      for (int h = 0; h < kUnits; ++h) {
        const float* row = w + kProjection + (lane + kWave * h) * (kInput + 1) + first + part * kShare;
#pragma unroll
        for (int k = 0; k < kShare; ++k) {
          weights[h][k] = row[k];
        }
      }
#pragma unroll
      for (int r = 0; r < Panel; ++r) {
        shared[r] = selectHalf(input[r], part, lane);
      }
      scheduleBoundary();
      shareProducts(sum, shared, weights);
    }
  }
  float bias[kUnits];
#pragma unroll
  for (int h = 0; h < kUnits; ++h) {
    bias[h] = w[kProjection + (lane + kWave * h) * (kInput + 1) + kInput];
  }
  Units<Panel> skip, state;
#pragma unroll
  for (int r = 0; r < Panel; ++r) {
    values.inverse[r] = inverseSqrt(fusedMultiplyAdd(laneSum(square[r]), 1.0f / kInput, kRmsEpsilon));
    values.direct[r] = linear[r] * values.inverse[r];
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      values.raw[r][h] = sum[r][h] * values.inverse[r];
      values.first[r][h] = state[r][h] = skip[r][h] = tanhFast(values.raw[r][h] + bias[h]);
    }
  }
#pragma unroll 1
  for (int k = 0; k < kLayers; ++k) {
    keep(k, state);
    const float* layer = w + kBlocks + k * kLayer;
    Units<Panel> next;
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      const float offset = layer[(lane + kWave * h) * (kHidden + 1) + kHidden];
#pragma unroll
      for (int r = 0; r < Panel; ++r) {
        next[r][h] = offset;
      }
    }
    multiplyUnits(next, state, [&](int h, int j) { return layer[(lane + kWave * h) * (kHidden + 1) + j]; }, lane);
#pragma unroll
    for (int r = 0; r < Panel; ++r) {
#pragma unroll
      for (int h = 0; h < kUnits; ++h) {
        // 偶数の段は次の段の入力を作り、奇数の段は 2 段前の値に足す。
        if (k % 2 == 0) {
          skip[r][h] = state[r][h];
          state[r][h] = tanhFast(next[r][h]);
        } else {
          state[r][h] = fusedMultiplyAdd(0.5f, next[r][h], skip[r][h]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Panel; ++r) {
#pragma unroll
    for (int h = 0; h < kUnits; ++h) {
      values.last[r][h] = state[r][h];
    }
  }
}

}  // namespace prism::PRISM_RULE::actor
