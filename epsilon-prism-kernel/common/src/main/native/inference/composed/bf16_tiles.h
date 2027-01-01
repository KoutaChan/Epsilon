// BF16 の射影と MLP。各行の積和は K の昇順、丸めは活性化の前後と残差を足す前後で行う。
#pragma once

#include "backend/packed_mlp_product.h"
#include "backend/row_major_product.h"
#include "inference/composed/feed_forward.h"
#include "inference/composed/limits.h"
#include "inference/feed_forward_tiles.h"
#include "inference/width.h"

namespace prism::composed::bf16 {

namespace product = packed_mlp_product;
using product::FfnAccumulator;
using tile::barrier;
using tile::fragmentBase;
using tile::FragmentWeights;
using tile::fragmentWeights;
using tile::kChunk;
using tile::kPad;
using tile::kThreads;
using tile::kWaves;

inline constexpr int kColumns = kHidden / 16 / kWaves;
inline constexpr int kBlocks = kRows / 16;
static_assert(kAttention == kChunk && kHidden == 2 * kAttention);

// stream は残差と正規化の結果、inner は Attention の出力と FFN の中間値で使い回す。
struct alignas(16) MlpShared {
  uint16_t stream[kRows][kHidden + kPad];
  uint16_t inner[kRows][kChunk + kPad];
};

__device__ __forceinline__ float load(const float* values, size_t limit, int index, Bounds& bounds) {
  return values[bounds.index(index, 1, limit)];
}

// 局・席・牌の型別の軸を [行, 位置, 2A] に並べ替える。ウェーブで 1 トークンを受け持つ。
__device__ __forceinline__ void storeRowMajorFixed(Span<uint16_t> memory,
                                                   const uint16_t (&stream)[kRows][kHidden + kPad],
                                                   const TokenLayout& layout, int token0, int rows, int tid,
                                                   Bounds& bounds) {
  constexpr int kVectors = kHidden / 8;
#pragma unroll
  for (int pass = 0; pass < kRows * kVectors / kThreads; ++pass) {
    const int row = tile::tileRow<kHidden, kRows>(pass, tid);
    if (row < rows) {
      const int col = (tid % kVectors) * 8;
      const size_t at =
          bounds.index(static_cast<size_t>(layout.rowMajor(token0 + row)) * kHidden + col, 8, memory.limit);
      *reinterpret_cast<u32x4*>(memory.data + at) = tile::line(stream, row, col);
    }
  }
}

template <int Columns, int K, int Stride>
__device__ __forceinline__ void gemmTile(f32x8 (&acc)[kBlocks][Columns], const uint16_t (&a)[kRows][Stride],
                                         Span<const uint16_t> weight, int first, const int (&output)[Columns],
                                         Bounds& bounds) {
  row_major_product::multiply<Columns, K>(acc, a, weight.data, weight.limit, kHidden, first, output, bounds);
}

// 行の 1/rms。4 スレッドが各 64 列を (c, w, lo, hi) 順に積和で足し、XOR 1、2 の順に合わせる。
// 和を −0 から始め、最初の二乗をそのまま丸める。
__device__ __forceinline__ float inverseRms(const u32x4 (&part)[kHidden / 32], float epsilon) {
  float sum = -0.0f;
#pragma unroll
  for (int c = 0; c < kHidden / 32; ++c) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lo = bf16Float(static_cast<uint16_t>(part[c][w] & 0xffffu));
      const float hi = bf16Float(static_cast<uint16_t>(part[c][w] >> 16));
      sum = fusedMultiplyAdd(lo, lo, sum);
      sum = fusedMultiplyAdd(hi, hi, sum);
    }
  }
  sum += device::shuffleXor(sum, 1);
  sum += device::shuffleXor(sum, 2);
  return rsqrtf(tile::meanPlusEpsilon<kHidden>(sum, epsilon));
}

// RMSNorm の 8 列 [col, col + 8): ⌊(x·r)·g⌉（ゲインは FP32）。
__device__ __forceinline__ u32x4 normalize8(u32x4 packed, const float* __restrict__ gain, size_t gainLimit, int col,
                                            float r, Bounds& bounds) {
  const size_t at = bounds.index(col, 8, gainLimit);
  const f32x4 g0 = *reinterpret_cast<const f32x4*>(gain + at);
  const f32x4 g1 = *reinterpret_cast<const f32x4*>(gain + at + 4);
  u32x4 normalized;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float gLo = w < 2 ? g0[2 * w] : g1[2 * w - 4];
    const float gHi = w < 2 ? g0[2 * w + 1] : g1[2 * w - 3];
    const float lo = (bf16Float(static_cast<uint16_t>(packed[w] & 0xffffu)) * r) * gLo;
    const float hi = (bf16Float(static_cast<uint16_t>(packed[w] >> 16)) * r) * gHi;
    normalized[w] = bf16RoundActivationPair(lo, hi);
  }
  return normalized;
}

__device__ __forceinline__ void readPart(const uint16_t (&stream)[kRows][kHidden + kPad], u32x4 (&part)[kHidden / 32],
                                         int row, int col0) {
#pragma unroll
  for (int c = 0; c < kHidden / 32; ++c) part[c] = tile::line(stream, row, col0 + 8 * c);
}

// ゲインごとに正規化する前に、行ごとに 1 つの倍率を用意する。
__device__ __forceinline__ void rowInverses(const MlpShared& shared, float (&inverse)[kRows], float epsilon, int tid) {
  const int row = tid / 4;
  if (row >= kRows) return;
  u32x4 part[kHidden / 32];
  readPart(shared.stream, part, row, tid % 4 * (kHidden / 4));
  const float r = inverseRms(part, epsilon);
  if (tid % 4 == 0) inverse[row] = r;
}

// 4 スレッドで 1 行を正規化し、タイルを上書きする。
__device__ __forceinline__ void normalizeTile(uint16_t (&stream)[kRows][kHidden + kPad], const float* __restrict__ gain,
                                              size_t gainLimit, float epsilon, int tid, Bounds& bounds) {
  const int row = tid >> 2;
  if (row >= kRows) {
    return;
  }
  const int col0 = (tid & 3) * (kHidden / 4);
  u32x4 part[kHidden / 32];
  readPart(stream, part, row, col0);
  const float r = inverseRms(part, epsilon);
#pragma unroll
  for (int c = 0; c < kHidden / 32; ++c) {
    *reinterpret_cast<u32x4*>(&stream[row][col0 + 8 * c]) =
        normalize8(part[c], gain, gainLimit, col0 + 8 * c, r, bounds);
  }
}

// 正規化した有効行だけを直接書く。stream は読み取り専用。
__device__ __forceinline__ void normalizeStore(const uint16_t (&stream)[kRows][kHidden + kPad],
                                               const float* __restrict__ gain, size_t gainLimit, float epsilon,
                                               uint16_t* __restrict__ out, size_t outLimit, int token0, int rows,
                                               int tid, Bounds& bounds) {
  const int row = tid >> 2;
  if (row >= kRows) {
    return;
  }
  const int col0 = (tid & 3) * (kHidden / 4);
  u32x4 part[kHidden / 32];
  readPart(stream, part, row, col0);
  const float r = inverseRms(part, epsilon);
  if (row >= rows) {
    return;
  }
#pragma unroll
  for (int c = 0; c < kHidden / 32; ++c) {
    const size_t at = bounds.index(static_cast<size_t>(token0 + row) * kHidden + col0 + 8 * c, 8, outLimit);
    *reinterpret_cast<u32x4*>(out + at) = normalize8(part[c], gain, gainLimit, col0 + 8 * c, r, bounds);
  }
}

// 候補と 2 段目のクエリ。残差を残し、正規化した 128 列ずつを inner に置いて射影する。
__device__ __forceinline__ void projectQuery(MlpShared& shared, const float (&inverse)[kRows], Span<const float> gain,
                                             Span<const uint16_t> weight, Span<const float> bias, Bounds& bounds) {
  const int tid = threadIdx.x;
  const int unit = (tid / kWave) * 16 + tid % 16;
  const int output[1] = {unit};
  f32x8 q[kBlocks][1]{};
  for (int k0 = 0; k0 < kHidden; k0 += kChunk) {
    constexpr int kVectors = kChunk / 8;
#pragma unroll
    for (int pass = 0; pass < kRows * kVectors / kThreads; ++pass) {
      const int row = (pass * kThreads + tid) / kVectors;
      const int col = (tid % kVectors) * 8;
      tile::line(shared.inner, row, col) =
          normalize8(tile::line(shared.stream, row, k0 + col), gain.data, gain.limit, k0 + col, inverse[row], bounds);
    }
    barrier();
    gemmTile<1, kChunk>(q, shared.inner, weight, k0, output, bounds);
    barrier();
  }
  const float b = load(bias.data, bias.limit, unit, bounds);
#pragma unroll
  for (int m = 0; m < kBlocks; ++m) {
#pragma unroll
    for (int v = 0; v < 8; ++v)
      shared.inner[m * 16 + 2 * v + (tid % kWave) / 16][unit] = bf16RoundActivation(q[m][0][v] + b);
  }
  barrier();
}

// [K V] = ⌊t·W_kvᵀ + b_kv⌉ で stream の t を置き換える。
__device__ __forceinline__ void projectKeyValue(uint16_t (&stream)[kRows][kHidden + kPad],
                                                const Span<const uint16_t>& weight, const Span<const float>& bias,
                                                Bounds& bounds) {
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = device::firstLane(tid / kWave);
  const int half = lane >> 4;
  const int column = lane & 15;
  f32x8 acc[kBlocks][kColumns]{};
  const FragmentWeights keyValue = fragmentWeights(weight, kHidden, column);
  int output[kColumns];
  int base[kColumns];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    output[j] = (wave * kColumns + j) * 16 + column;
    base[j] = fragmentBase<kHidden / 16>(keyValue, wave * kColumns + j, 0, bounds);
  }
  product::project<kHidden>(acc, stream, keyValue.resource, base);
  barrier();
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    const int col = output[j];
    const float b = load(bias.data, bias.limit, col, bounds);
#pragma unroll
    for (int m = 0; m < kBlocks; ++m) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        stream[m * 16 + 2 * v + half][col] = bf16RoundActivation(acc[m][j][v] + b);
      }
    }
  }
  barrier();
}

struct FfnActivate {
  __device__ __forceinline__ uint16_t operator()(float sum, float bias) const {
    return bf16RoundActivation(siluFast(bf16Float(bf16RoundActivation(sum + bias))));
  }
};

// x1 = ⌊x + ⌊o·W_oᵀ + b_o⌉⌉。FFN の最後に足す残差は 2 要素ずつレジスタにも残す。
using Residual = uint32_t[kBlocks][kColumns][4];

__device__ __forceinline__ void addOutput(MlpShared& shared, Span<const uint16_t> weight, Span<const float> bias,
                                          Residual& keep, Bounds& bounds) {
  const int tid = threadIdx.x;
  const int wave = device::firstLane(tid / kWave);
  const int column = tid % 16;
  const int half = tid % kWave / 16;
  const FragmentWeights outWeight = fragmentWeights(weight, kAttention, column);
  f32x8 acc[kBlocks][kColumns]{};
  int output[kColumns];
  float outBias[kColumns];
  int outBase[kColumns];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    output[j] = (wave * kColumns + j) * 16 + column;
    outBias[j] = load(bias.data, bias.limit, output[j], bounds);
    outBase[j] = fragmentBase<kAttention / 16>(outWeight, wave * kColumns + j, 0, bounds);
  }
  product::multiply<kAttention>(acc, shared.inner, outWeight.resource, outBase,
                                product::prefetch(outWeight.resource, outBase));

#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    const int col = output[j];
#pragma unroll
    for (int m = 0; m < kBlocks; ++m) {
#pragma unroll
      for (int v = 0; v < 8; v += 2) {
        uint32_t pair = 0;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int row = m * 16 + 2 * (v + e) + half;
          const float y = bf16Float(bf16RoundActivation(acc[m][j][v + e] + outBias[j]));
          const uint16_t x1 = bf16RoundActivation(bf16Float(shared.stream[row][col]) + y);
          shared.stream[row][col] = x1;
          pair |= static_cast<uint32_t>(x1) << (16 * e);
        }
        keep[m][j][v / 2] = pair;
      }
    }
  }
  barrier();
}

__device__ __forceinline__ void mlpStage(MlpShared& shared, const MlpWeights& w, int ffn, float epsilon,
                                         Bounds& bounds) {
  const int tid = threadIdx.x;
  const int wave = device::firstLane(tid / kWave);
  const int column = tid % 16;
  const int half = tid % kWave / 16;
  const auto upWeight = fragmentWeights(w.upWeight, kHidden, column);
  const auto downWeight = fragmentWeights(w.downWeight, ffn, column);
  Residual keep;
  addOutput(shared, w.outWeight, w.outBias, keep, bounds);
  normalizeTile(shared.stream, w.normGain.data, w.normGain.limit, epsilon, tid, bounds);
  barrier();

  FfnAccumulator down[kBlocks][kColumns]{};
  float downBias[kColumns];
  int output[kColumns];
  float upBiasNext = load(w.upBias.data, w.upBias.limit, wave * 16 + column, bounds);
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    output[j] = (wave * kColumns + j) * 16 + column;
    downBias[j] = load(w.downBias.data, w.downBias.limit, output[j], bounds);
  }
  int upBase[1] = {fragmentBase<kHidden / 16>(upWeight, wave, 0, bounds)};
  auto upFirst = product::prefetch(upWeight.resource, upBase);
  for (int f0 = 0; f0 < ffn; f0 += kChunk) {
    const float upBias = upBiasNext;
    FfnAccumulator up[kBlocks][1]{};
    product::multiplyFfn<kHidden>(up, shared.stream, upWeight.resource, upBase, upFirst);
    upBiasNext = load(w.upBias.data, w.upBias.limit, min(f0 + kChunk + wave * 16 + column, ffn - 1), bounds);
    int downBase[kColumns];
#pragma unroll
    for (int j = 0; j < kColumns; ++j)
      downBase[j] = fragmentBase<kChunk / 16>(downWeight, wave * kColumns + j, f0 / 16, bounds);

    // 下げ射影を先読みし、前の段が inner を読み終えるのを待ってから中間値を渡す。
    const auto downFirst = product::prefetch(downWeight.resource, downBase);
    const auto h = product::activateFfn(up, upBias, FfnActivate{});
    barrier();
    h.store(shared.inner, wave);
    barrier();
    // 次の上げ射影の先頭を読んでから下げ射影を積む。最後の段では同じ重みを読む。
    upBase[0] = fragmentBase<kHidden / 16>(upWeight, min(f0 + kChunk, ffn - kChunk) / 16 + wave, 0, bounds);
    upFirst = product::prefetch(upWeight.resource, upBase);
    product::multiplyFfn<kChunk>(down, shared.inner, downWeight.resource, downBase, downFirst);
  }
  // x = ⌊x1 + ⌊acc + b2⌉⌉ を共有メモリに置く。
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    const int col = output[j];
    const float bias = downBias[j];
#pragma unroll
    for (int m = 0; m < kBlocks; ++m) {
      const f32x8 result = product::finishFfn(down[m][j]);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint16_t x1 = static_cast<uint16_t>(keep[m][j][v / 2] >> (16 * (v % 2)));
        const float y = bf16Float(bf16RoundActivation(result[v] + bias));
        shared.stream[m * 16 + 2 * v + half][col] = bf16RoundActivation(bf16Float(x1) + y);
      }
    }
  }
  barrier();
}

}  // namespace prism::composed::bf16
