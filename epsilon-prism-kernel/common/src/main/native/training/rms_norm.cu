#include <stdexcept>
#include <string>

#include "backend/device.h"
#include "inference/tokens.h"
#include "inference/width.h"
#include "training/rms_norm.h"

namespace prism::PRISM_RULE::training {
namespace {

// 幹の RMSNorm。入出力は BF16、統計・ゲイン・勾配は FP32。H は行の幅、⌊·⌉ は BF16 への最近接偶数の丸め。
//   r_i = rsqrt(Σ_j x_ij² / H + ε)、y_ij = ⌊(x_ij·r_i)·g_j⌉
//   x̂_ij = x_ij·r_i、m_i = Σ_j (dy_ij·g_j)·x̂_ij / H、dx_ij = ⌊r_i·(dy_ij·g_j − x̂_ij·m_i)⌉、dg_j = Σ_i dy_ij·x̂_ij
//
// ウェーブが 1 行を受け持ち、lane は続きの 8 列を 16 バイトで読み書きする。行の和（Σx² と m）は、lane の中で列の順に足してから、ウェーブの xor の木
// （waveSum）で足す。逆伝播のワークグループは kNormGainRows 行のブロックを受け持ち、ウェーブ w がブロックの行 w, w + 8, … を順に回して、dg の lane ごとの
// 部分和を持つ。部分和は共有メモリでウェーブの順に足し、ブロックごとに gradGain へ書く。
constexpr int kThreads = 256;
constexpr int kWaves = kThreads / kWave;
constexpr int kColumns = 8;  // lane が受け持つ列の数（BF16 の 16 バイト）
static_assert(kHidden == kThreads && kHidden == kWave * kColumns);
static_assert(kNormGainRows % kWaves == 0, "every wave walks the same number of rows of a full gain block");

// 検査つきのビルドで使う、上限つきの配列（NormForward・NormBackward と同じ並び）。
struct ForwardArgs {
  NormShape shape;
  Span<const uint16_t> input;
  Span<const float> gain;
  Span<uint16_t> out;
  Span<float> inverseRms;
};

struct BackwardArgs {
  NormShape shape;
  Span<const uint16_t> input;
  Span<const float> gain;
  Span<const float> inverseRms;
  Span<const uint16_t> gradOut;
  Span<uint16_t> gradInput;
  Span<float> gradGain;
};

// lane が受け持つ列の、行の並びの中の始まり。
__device__ __forceinline__ size_t place(int row, int lane) {
  return static_cast<size_t>(row) * kHidden + kColumns * lane;
}

// 8 列の BF16（16 バイト）を float にする。
__device__ __forceinline__ void load8(Span<const uint16_t> span, size_t at, float (&values)[kColumns], Bounds& bounds) {
  unpack8(*reinterpret_cast<const u32x4*>(span.data + bounds.index(at, kColumns, span.limit)), values);
}

// 8 つの float を BF16 に丸めて書く。
__device__ __forceinline__ void store8(Span<uint16_t> span, size_t at, const float (&values)[kColumns],
                                       Bounds& bounds) {
  *reinterpret_cast<u32x4*>(span.data + bounds.index(at, kColumns, span.limit)) = pack8(values);
}

// lane が受け持つ列のゲインを読む。
__device__ __forceinline__ void loadGain(Span<const float> gain, int lane, float (&values)[kColumns], Bounds& bounds) {
  const size_t at = bounds.index(kColumns * lane, kColumns, gain.limit);
  const f32x4 lo = *reinterpret_cast<const f32x4*>(gain.data + at);
  const f32x4 hi = *reinterpret_cast<const f32x4*>(gain.data + at + 4);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    values[e] = lo[e];
    values[e + 4] = hi[e];
  }
}

// 順伝播（ワークグループは 8 行、ウェーブは 1 行を受け持つ）。
__global__ __launch_bounds__(kThreads) void normForwardKernel(ForwardArgs args) {
  Bounds bounds;
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int row = static_cast<int>(blockIdx.x) * kWaves + static_cast<int>(threadIdx.x) / kWave;
  if (row < args.shape.rows) {
    float x[kColumns], g[kColumns], y[kColumns];
    load8(args.input, place(row, lane), x, bounds);
    loadGain(args.gain, lane, g, bounds);
    // 二乗の和は、2 列目の二乗を丸めた値に 1 列目の二乗を積和で足し、3 列目からは列の順に積和で足す。
    float sum = fusedMultiplyAdd(x[0], x[0], roundedMultiply(x[1], x[1]));
#pragma unroll
    for (int e = 2; e < kColumns; ++e) {
      sum = fusedMultiplyAdd(x[e], x[e], sum);
    }
    const float r = inverseSqrt(waveSum(sum) / kHidden + args.shape.epsilon);
#pragma unroll
    for (int e = 0; e < kColumns; ++e) {
      y[e] = (x[e] * r) * g[e];
    }
    store8(args.out, place(row, lane), y, bounds);
    if (lane == 0) {
      args.inverseRms.data[bounds.index(row, 1, args.inverseRms.limit)] = r;
    }
  }
  bounds.trap();
}

// 逆伝播（ワークグループは kNormGainRows 行のブロックを受け持ち、ウェーブはブロックの行を 8 行おきに回す）。
// m の和では dy·g を先に FP32 に丸め、dx では積と減算を融合する。
__global__ __launch_bounds__(kThreads) void normBackwardKernel(BackwardArgs args) {
  __shared__ float partial[kWaves][kHidden];
  Bounds bounds;
  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread % kWave, wave = thread / kWave;
  const int begin = static_cast<int>(blockIdx.x) * kNormGainRows;
  const int end = min(begin + kNormGainRows, args.shape.rows);
  float g[kColumns], sums[kColumns] = {};
  loadGain(args.gain, lane, g, bounds);
  for (int row = begin + wave; row < end; row += kWaves) {
    const float r = args.inverseRms.data[bounds.index(row, 1, args.inverseRms.limit)];
    float x[kColumns], dy[kColumns], dx[kColumns];
    load8(args.input, place(row, lane), x, bounds);
    load8(args.gradOut, place(row, lane), dy, bounds);
    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < kColumns; ++e) {
      x[e] *= r;
      dot = fusedMultiplyAdd(dy[e] * g[e], x[e], dot);
    }
    const float m = waveSum(dot) / kHidden;
#pragma unroll
    for (int e = 0; e < kColumns; ++e) {
      dx[e] = r * fusedMultiplyAdd(dy[e], g[e], -(x[e] * m));
      sums[e] = fusedMultiplyAdd(dy[e], x[e], sums[e]);
    }
    store8(args.gradInput, place(row, lane), dx, bounds);
  }
#pragma unroll
  for (int e = 0; e < kColumns; ++e) {
    partial[wave][kColumns * lane + e] = sums[e];
  }
  shareGroupWrites();
  float total = partial[0][thread];
#pragma unroll
  for (int w = 1; w < kWaves; ++w) {
    total += partial[w][thread];
  }
  args.gradGain.data[bounds.index(static_cast<size_t>(blockIdx.x) * kHidden + thread, 1, args.gradGain.limit)] = total;
  bounds.trap();
}

template <class T>
void requireAligned(const T* data, const char* name) {
  if (reinterpret_cast<uintptr_t>(data) % 16 != 0) {
    throw std::invalid_argument(std::string("RMSNorm ") + name + " must be aligned to 16 bytes");
  }
}

void checkNormShape(const NormShape& shape) {
  if (shape.rows <= 0 || !(shape.epsilon > 0.0f)) {
    throw std::invalid_argument("invalid RMSNorm rows or epsilon");
  }
}

}  // namespace

void normForward(const NormShape& shape, const NormForward& arrays, gpu::Stream stream) {
  checkNormShape(shape);
  requireAligned(arrays.input, "input");
  requireAligned(arrays.gain, "gain");
  requireAligned(arrays.out, "output");
  const size_t elements = static_cast<size_t>(shape.rows) * kHidden;
  ForwardArgs args{};
  args.shape = shape;
  args.input = {arrays.input, elements};
  args.gain = {arrays.gain, kHidden};
  args.out = {arrays.out, elements};
  args.inverseRms = {arrays.inverseRms, static_cast<size_t>(shape.rows)};
  const dim3 grid((shape.rows + kWaves - 1) / kWaves);
  normForwardKernel<<<grid, dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void normBackward(const NormShape& shape, const NormBackward& arrays, gpu::Stream stream) {
  checkNormShape(shape);
  requireAligned(arrays.input, "input");
  requireAligned(arrays.gain, "gain");
  requireAligned(arrays.gradOut, "output gradient");
  requireAligned(arrays.gradInput, "input gradient");
  const size_t elements = static_cast<size_t>(shape.rows) * kHidden;
  const int blocks = (shape.rows + kNormGainRows - 1) / kNormGainRows;
  BackwardArgs args{};
  args.shape = shape;
  args.input = {arrays.input, elements};
  args.gain = {arrays.gain, kHidden};
  args.inverseRms = {arrays.inverseRms, static_cast<size_t>(shape.rows)};
  args.gradOut = {arrays.gradOut, elements};
  args.gradInput = {arrays.gradInput, elements};
  args.gradGain = {arrays.gradGain, static_cast<size_t>(blocks) * kHidden};
  normBackwardKernel<<<dim3(blocks), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
