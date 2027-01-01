// B = Σ_g silu(⌊⌊N_B(z)⌉·W_Bᵀ + c_B⌉)·wB_g + Σ_k x^B_k·uBx_k。
#pragma once

#include "inference/composed/bf16_tiles.h"
#include "inference/composed/limits.h"
#include "inference/width.h"

namespace prism::composed {

struct DiscardValueWeights {
  Span<const float> norm;        // [H]
  Span<const uint16_t> hidden;   // W_B [G, H]
  Span<const float> hiddenBias;  // c_B [G]
  Span<const float> output;      // wB [G]
  Span<const float> exact;       // uBx [x^B の特徴]
};

struct DiscardArgs {
  DiscardValueWeights weights;
  Span<const float> exact;  // x^B [遷移, 幅]
  Span<float> value;        // B [遷移]
  int width;
  int gate;
};

// z を正規化して上書きする。列、16 lane の木、ウェーブの順に和を取り、最後に特徴の積和を足す。
__device__ __forceinline__ void discardValue(uint16_t (&stream)[kRows][kHidden + tile::kPad],
                                             float (&partial)[tile::kWaves][kRows], const DiscardArgs& args,
                                             float epsilon, int t0, int rows, Bounds& bounds) {
  const auto& weights = args.weights;
  const auto& exact = args.exact;
  const auto& out = args.value;
  const int exactWidth = args.width;
  constexpr int kBlocks = kRows / 16;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int half = lane >> 4;
  const int column = lane & 15;

  bf16::normalizeTile(stream, weights.norm.data, weights.norm.limit, epsilon, tid, bounds);
  tile::barrier();
  float rowSum[kBlocks][8]{};
  for (int n = wave; n < args.gate / 16; n += tile::kWaves) {
    f32x8 u[kBlocks][1]{};
    const int units[1] = {n * 16 + column};
    bf16::gemmTile<1, kHidden>(u, stream, weights.hidden, 0, units, bounds);
    const float bias = bf16::load(weights.hiddenBias.data, weights.hiddenBias.limit, units[0], bounds);
    const float weight = bf16::load(weights.output.data, weights.output.limit, units[0], bounds);
#pragma unroll
    for (int m = 0; m < kBlocks; ++m) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        rowSum[m][v] =
            fusedMultiplyAdd(weight, siluFast(bf16Float(bf16RoundActivation(u[m][0][v] + bias))), rowSum[m][v]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kBlocks; ++m) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const float sum = halfSum(rowSum[m][v]);
      if (column == 0) {
        partial[wave][m * 16 + 2 * v + half] = sum;
      }
    }
  }
  tile::barrier();
  if (tid < rows) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < tile::kWaves; ++w) {
      total += partial[w][tid];
    }
    // 直接足す特徴を先読みし、番号の順に積和を取る。幅の外は列 0 を読み、足さない。
    const size_t exactAt = static_cast<size_t>(t0 + tid) * exactWidth;
    float features[kMaxDiscardFeatures];
    float coefficients[kMaxDiscardFeatures];
#pragma unroll
    for (int k = 0; k < kMaxDiscardFeatures; ++k) {
      const int at = k < exactWidth ? k : 0;
      features[k] = exact.data[bounds.index(exactAt + at, 1, exact.limit)];
      coefficients[k] = bf16::load(weights.exact.data, weights.exact.limit, at, bounds);
    }
    float direct = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxDiscardFeatures; ++k) {
      if (k < exactWidth) {
        direct = fusedMultiplyAdd(features[k], coefficients[k], direct);
      }
    }
    out.data[bounds.index(t0 + tid, 1, out.limit)] = total + direct;
  }
}

}  // namespace prism::composed
