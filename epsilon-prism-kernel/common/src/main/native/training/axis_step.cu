#include <stdexcept>
#include <string>

#include "training/adam_step.h"
#include "training/device_lines.h"
#include "training/device_sum.h"
#include "backend/axis_product.h"
#include "training/axis_step.h"
#include "backend/device.h"

namespace prism::PRISM_RULE::training {
namespace {

// 行列の重みを、勾配の二乗平均の主軸の座標で進める 1 歩。
//
// 行列は一辺が 256 以下の区画 [rows, columns] に分けてある。出力の側の主軸 L [rows, rows] と、入力の側の主軸 R [columns, columns] は、列が
// 1 つの軸。G は勾配、b は偏りの項の勾配、c は入力の平均、s は列の倍率:
//   X = (G − b·cᵀ)·diag(s)
//   T = Lᵀ·X
//   S = adam(T·R)
//   Z = S·Rᵀ
//   D = L·Z·diag(s)、重み += D、偏りの項 −= D·c
// X を並べて書くのは、二乗平均を取る歩だけ。
//
// 積は FP32 で累積する。ウェーブは出力の kAxisRows 行 × kAxisColumns 列を受け持ち、lane 1 つが隣り合う 2 列を持つ（積を足す間の分け方は
// axis_product.h）。右の行列は、行の中の隣り合う列を lane の順に読む。S は転置して書き、Z の積では右の行列にする。転置して書く時は、lane の間で値を
// 入れ替えて、続きの番地に書く。
//
// 区画の外の行と列は、読むが書かない。途中の値と主軸の列は、その分だけ後ろに余りを持つ。重み・勾配・モーメントで読むのは、区画の最後の列の次の 1 列まで。
// K の範囲の外は、右の行列を 0 にする。書き換える値は、続けて読む行を全て読んでから書く（書くたびに次の行の読み込みを待たない）。
constexpr int kAxisThreads = device::kIndependentThreads;
constexpr int kAxisWaves = kAxisThreads / kWave;
constexpr int kAxisColumns = 2 * kWave;  // ウェーブ 1 つが受け持つ、出力の列の数

// 右の行列の、lines の続きの行の column 列目からの 2 列。rows 行目からは、0 の並ぶ zeros を読む。lines は、読んだ行の次まで進める。
__device__ __forceinline__ void loadRight(Lines<const float>& lines, int column, int rows, const float* zeros,
                                          f32x2 (&value)[kAxisDepth]) {
  // 番地のうち lane ごとに違う部分を、ループの中で作り、読み込みの命令に埋め込ませる。
  opaque(column);
#pragma unroll
  for (int i = 0; i < kAxisDepth; ++i) {
    value[i] = *(Global<const f32x2u>*)lines.at(column);
    lines.line = i + 1 < rows ? lines.line + lines.stride : (Global<const float>*)zeros;
    keepUniform(lines.line);
  }
}

// ウェーブで一様な番地から並ぶ count 個（kAxisDepth 個より少ない）。残りは 0。
__device__ __forceinline__ f32x16 loadPart(const float* first, int count) {
  f32x16 value;
#pragma unroll
  for (int i = 0; i < kAxisDepth; ++i) {
    const float one = loadScalar(first + min(i, count - 1));
    value[i] = i < count ? one : 0.0f;
  }
  return value;
}

// column 番目からの 2 つの値。count 番目からは 0。
__device__ __forceinline__ f32x2 loadPair(const float* first, int column, int count) {
  return {column < count ? first[column] : 0.0f, column + 1 < count ? first[column + 1] : 0.0f};
}

// 偏りの項のない区画には、入力の平均の置き場がない。
__device__ __forceinline__ f32x2 loadCenter(const AxisArrays& a, const AxisBlock& b, int column) {
  return b.offset < 0 ? f32x2{} : loadPair(a.centers + b.center, column, b.columns);
}

// 1 つの値か、隣り合う 2 つの値を読み書きする。
__device__ __forceinline__ void loadValue(Global<const float>* at, float& value) { value = *at; }
__device__ __forceinline__ void loadValue(Global<const float>* at, f32x2& value) { value = *(Global<const f32x2u>*)at; }
__device__ __forceinline__ void storeValue(Global<float>* at, f32x2 value) { *(Global<f32x2u>*)at = value; }
__device__ __forceinline__ void storeValue(Global<uint16_t>* at, u16x2 value) { *(Global<u16x2u>*)at = value; }

// first から並ぶ rows 行の column 列目からの値。残りには最後の行を読む。
template <int Rows, class Value>
__device__ __forceinline__ void loadRows(const float* first, int stride, int column, int rows, Value (&value)[Rows]) {
  separateRows(rows, stride);
  Lines<const float> lines(first, stride);
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    opaque(column);
    loadValue(lines.at(column), value[i]);
    lines.advance(i + 1 < rows);
  }
}

// column 列目からの 2 列のうち区画の columns 列に入る物を、first から並ぶ rows 行に書く。
template <int Rows, class T, class Pair>
__device__ __forceinline__ void storeRows(T* first, int stride, int column, int columns, int rows,
                                          const Pair (&value)[Rows]) {
  separateRows(rows, stride);
  Lines<T> lines(first, stride);
  if (column + 1 < columns) {
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      if (i < rows) {
        opaque(column);
        storeValue(lines.at(column), value[i]);
      }
      lines.advance();
    }
  } else if (column < columns) {
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      if (i < rows) *lines.at(column) = value[i].x;
      lines.advance();
    }
  }
}

// 添字の Distance の位と、lane の Distance の位を入れ替える。upper は、その位が 1 の lane。
template <int Distance>
__device__ __forceinline__ void turnLanes(uint32_t (&values)[8], uint32_t upper) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if ((i & Distance) != 0) continue;
    const uint32_t low = values[i], high = values[i + Distance];
    values[i] = choosePartner<Distance>(high, low, ~upper);
    values[i + Distance] = choosePartner<Distance>(low, high, upper);
  }
}

// ウェーブで一様な区画の値。
__device__ __forceinline__ AxisBlock uniformBlock(const AxisBlock& b) {
  return {uniform(b.weight), uniform(b.stride), uniform(b.rows),   uniform(b.columns), uniform(b.moment),
          uniform(b.left),   uniform(b.right),  uniform(b.offset), uniform(b.center),  uniform(b.scale)};
}

// ウェーブが受け持つ、区画の行 row〜 と列 column〜 の範囲と、lane が受け持つ 2 列の始まり own。
struct AxisRange {
  int block, row, column, side, own;

  __device__ __forceinline__ explicit AxisRange(const AxisTile& t)
      : block(uniform(t.block)),
        row(uniform(t.row)),
        column(uniform(t.column)),
        side(uniform(t.side)),
        own(column + 2 * (threadIdx.x % kWave)) {}
};

// 範囲の値 value [行, lane の 2 列] を転置して書く。first からは、区画の 1 列が stride おきに並ぶ。書くのは、区画の columns 列と rows 行に入る物だけ。
//
// 続きの 8 lane が、16 列の 32 行を 4 行ずつ持つように値を入れ替えるので、8 lane の書く 32 行は続きの番地になる。
__device__ __forceinline__ void storeTurned(float* first, int stride, const AxisRange& t, int columns, int rows,
                                            const f32x2 (&value)[kAxisRows]) {
  const int lane = threadIdx.x % kWave, row = t.row + lane % 8 * 4, group = lane / 8 * 16;
  f32x4 part[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      uint32_t words[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float one = value[4 * j + i][c];
        words[j] = device::bits<uint32_t>(one);
      }
      turnLanes<4>(words, 0xf0f0f0f0u);
      turnLanes<2>(words, 0xccccccccu);
      turnLanes<1>(words, 0xaaaaaaaau);
#pragma unroll
      for (int j = 0; j < 8; ++j) part[2 * j + c][i] = device::bits<float>(words[j]);
      scheduleBoundary();
    }
  }
  const int own = group * stride + row;
  separateRows(rows, stride);
  Lines<float> lines(first + t.column * stride, stride);
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    if (t.column + group + c < columns) {
      if (row + 4 <= rows) {
        storeFour(lines.at(own), part[c]);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (row + i < rows) *lines.at(own, i) = part[c][i];
        }
      }
    }
    lines.advance();
  }
}

__device__ __forceinline__ int waveIndex() { return blockIdx.x * kAxisWaves + uniform(threadIdx.x / kWave); }

// 二乗平均のために、X を詰めて書く。
__global__ __launch_bounds__(kAxisThreads) void axisCenterKernel(AxisArrays a, int count) {
  const int at = waveIndex();
  if (at >= count) return;
  const AxisRange t(a.tiles[at]);
  const AxisBlock b = uniformBlock(a.blocks[t.block]);
  if (t.own >= b.columns) return;
  const int rows = b.rows - t.row;
  const f32x2 scale = loadPair(a.scales + b.scale, t.own, b.columns);
  const f32x2 center = loadCenter(a, b, t.own);
  int same = 0;
  opaque(same);
  float bias[kAxisRows];
  loadRows(a.gradient + max(b.offset, 0) + t.row, 1, same, rows, bias);
  f32x2 slope[kAxisRows];
  loadRows(a.gradient + b.weight + t.row * b.stride, b.stride, t.own, rows, slope);
#pragma unroll
  for (int i = 0; i < kAxisRows; ++i) {
    slope[i].x = fusedMultiplyAdd(-bias[i], center.x, slope[i].x) * scale.x;
    slope[i].y = fusedMultiplyAdd(-bias[i], center.y, slope[i].y) * scale.y;
  }
  storeRows(a.work + b.moment + t.row * b.columns, b.columns, t.own, b.columns, rows, slope);
}

// 主軸を求めるための二乗平均 X·Xᵀ（出力の側）か Xᵀ·X（入力の側）を、keep の割合で残した昔の値に足す。二乗平均は対称なので、対角より下の範囲を
// 受け持つウェーブが、向かい側にも同じ値を書く。
template <bool Output>
__device__ __forceinline__ void accumulateSquares(const AxisArrays& a, const AxisRange& t, const AxisBlock& b,
                                                  float keep, const float* zeros) {
  const int size = Output ? b.rows : b.columns, depth = Output ? b.columns : b.rows, rows = size - t.row;
  const float* x = a.work + b.moment;
  f32x2 sum[kAxisRows] = {};
  Lines<const float> lines(x, b.columns);
  LeftRows left(x + t.row, b.columns);
  for (int k = 0; k < depth; k += kAxisDepth) {
    f32x2 right[kAxisDepth];
    if constexpr (Output) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const float* line = x + (t.own + c) * b.columns + k;
#pragma unroll
        for (int i = 0; i < kAxisDepth; i += 4) {
          const f32x4u part = *reinterpret_cast<const f32x4u*>(line + i);
#pragma unroll
          for (int j = 0; j < 4; ++j) right[i + j][c] = k + i + j < depth ? part[j] : 0.0f;
        }
      }
      pairRegisters(right);
      accumulateRows(x + t.row * b.columns + k, b.columns, right, sum);
    } else {
      loadRight(lines, t.own, depth - k, zeros, right);
      accumulateColumns(left, right, sum);
    }
  }
  finishSums(sum);
  float* means = a.means + (Output ? b.left : b.right);
  constexpr int kPart = kAxisRows / 2;  // 昔の値を 1 度に読む行の数
#pragma unroll
  for (int from = 0; from < kAxisRows; from += kPart) {
    f32x2 mean[kPart];
    const int first = min(from, rows - 1);
    loadRows(means + (t.row + first) * size, size, min(t.own, size - 1), rows - first, mean);
#pragma unroll
    for (int i = 0; i < kPart; ++i) {
      f32x2& value = sum[from + i];
      value.x = fusedMultiplyAdd(mean[i].x, keep, value.x * (1.0f - keep));
      value.y = fusedMultiplyAdd(mean[i].y, keep, value.y * (1.0f - keep));
      opaque(value);
    }
  }
  storeRows(means + t.row * size, size, t.own, size, rows, sum);
  if (t.column + kAxisColumns <= t.row) storeTurned(means, size, t, size, size, sum);
}

__global__ __launch_bounds__(kAxisThreads) void axisSquaresKernel(AxisArrays a, int count, float keep,
                                                                  const float* zeros) {
  const int at = waveIndex();
  if (at >= count) return;
  const AxisRange t(a.squares[at]);
  const AxisBlock b = uniformBlock(a.blocks[t.block]);
  if (t.side == 0) {
    accumulateSquares<true>(a, t, b, keep, zeros);
  } else {
    accumulateSquares<false>(a, t, b, keep, zeros);
  }
}

// T = Lᵀ·X。X は、読んだ勾配から作る。
__global__ PRISM_BLOCK_BOUNDS(kAxisThreads, 6) void axisEnterKernel(AxisArrays a, int count, const float* zeros) {
  const int at = waveIndex();
  if (at >= count) return;
  const AxisRange t(a.tiles[at]);
  const AxisBlock b = uniformBlock(a.blocks[t.block]);
  const int own = min(t.own, b.columns - 1);
  const f32x2 scale = loadPair(a.scales + b.scale, t.own, b.columns);
  const f32x2 center = -loadCenter(a, b, t.own);
  const float* bias = b.offset < 0 ? zeros : a.gradient + b.offset;
  Lines<const float> lines(a.gradient + b.weight, b.stride);
  LeftRows left(a.bases + b.left + t.row, b.rows);
  f32x2 sum[kAxisRows] = {};
  const auto advance = [&](int rows, const f32x16& bias) {
    f32x2 right[kAxisDepth];
    loadRight(lines, own, rows, zeros, right);
    device::scheduleLoads();
    pairRegisters(right);
#pragma unroll
    for (int i = 0; i < kAxisDepth; ++i) accumulate(bias[i], center, right[i]);
    pairRegisters(right);
#pragma unroll
    for (int i = 0; i < kAxisDepth; ++i) right[i] *= scale;
    pairRegisters(right);
    accumulateColumns(left, right, sum);
  };
  int rows = b.rows;
  for (; rows >= kAxisDepth; rows -= kAxisDepth) {
    advance(rows, loadUniform(bias));
    bias += kAxisDepth;
    keepUniform(bias);
  }
  if (rows > 0) advance(rows, loadPart(bias, rows));
  finishSums(sum);
  storeRows(a.turned + b.moment + t.row * b.columns, b.columns, t.own, b.columns, b.rows - t.row, sum);
}

// S = adam(T·R)。S は [列, 行] に転置して書く。
__global__ __launch_bounds__(kAxisThreads) void axisStepKernel(AxisArrays a, AdamStep s, int count,
                                                               const float* zeros) {
  const int at = waveIndex();
  if (at >= count) return;
  const AxisRange t(a.tiles[at]);
  const AxisBlock b = uniformBlock(a.blocks[t.block]);
  const int first = b.moment + t.row * b.columns, rows = b.rows - t.row;
  Lines<const float> lines(a.bases + b.right, b.columns);
  f32x2 sum[kAxisRows] = {};
  for (int k = 0; k < b.columns; k += kAxisDepth) {
    f32x2 right[kAxisDepth];
    loadRight(lines, t.own, b.columns - k, zeros, right);
    accumulateRows(a.turned + first + k, b.columns, right, sum);
  }
  finishSums(sum);
  constexpr int kPart = kAxisRows / 4;  // モーメントを 1 度に読み書きする行の数
  const int own = min(t.own, b.columns - 1);
  const float rate = a.rates[b.moment];
#pragma unroll
  for (int from = 0; from < kAxisRows; from += kPart) {
    if (from >= rows) break;
    float *means = a.first + first + from * b.columns, *squares = a.second + first + from * b.columns;
    f32x2 mean[kPart], square[kPart];
    loadRows(means, b.columns, own, rows - from, mean);
    loadRows(squares, b.columns, own, rows - from, square);
#pragma unroll
    for (int i = 0; i < kPart; ++i) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float one = mean[i][c], two = square[i][c];
        sum[from + i][c] = adamMove(s, sum[from + i][c], one, two, rate);
        mean[i][c] = one;
        square[i][c] = two;
      }
      opaque(sum[from + i]);
      scheduleBoundary();
    }
    storeRows(means, b.columns, t.own, b.columns, rows - from, mean);
    storeRows(squares, b.columns, t.own, b.columns, rows - from, square);
  }
  storeTurned(a.work + b.moment, b.rows, t, b.columns, b.rows, sum);
}

// Z = S·Rᵀ。転置した範囲 [列, 行] を受け持ち、lane は Z の 2 行を持つ。
__global__ __launch_bounds__(kAxisThreads) void axisReturnKernel(AxisArrays a, int count, const float* zeros) {
  const int at = waveIndex();
  if (at >= count) return;
  const AxisRange t(a.flips[at]);
  const AxisBlock b = uniformBlock(a.blocks[t.block]);
  Lines<const float> lines(a.work + b.moment, b.rows);
  f32x2 sum[kAxisRows] = {};
  for (int k = 0; k < b.columns; k += kAxisDepth) {
    f32x2 right[kAxisDepth];
    loadRight(lines, t.own, b.columns - k, zeros, right);
    accumulateRows(a.bases + b.right + t.row * b.columns + k, b.columns, right, sum);
  }
  finishSums(sum);
  storeTurned(a.turned + b.moment, b.columns, t, b.rows, b.columns, sum);
}

// D = L·Z·diag(s) を重みに足し、偏りの項から引く D·c を shifts に足す。丸めた値も書き直し、勾配は 0 に戻す。
__global__ __launch_bounds__(kAxisThreads) void axisLeaveKernel(AxisArrays a, int count, const float* zeros) {
  const int at = waveIndex(), lane = threadIdx.x % kWave;
  if (at >= count) return;
  const AxisRange t(a.tiles[at]);
  const AxisBlock b = uniformBlock(a.blocks[t.block]);
  Lines<const float> lines(a.turned + b.moment, b.columns);
  f32x2 sum[kAxisRows] = {};
  for (int k = 0; k < b.rows; k += kAxisDepth) {
    f32x2 right[kAxisDepth];
    loadRight(lines, t.own, b.rows - k, zeros, right);
    accumulateRows(a.bases + b.left + t.row * b.rows + k, b.rows, right, sum);
  }
  finishSums(sum);

  constexpr int kPart = kAxisRows / 2;  // 重みを 1 度に読み書きする行の数
  const int rows = b.rows - t.row;
  const f32x2 scale = loadPair(a.scales + b.scale, t.own, b.columns);
  const f32x2 center = scale * loadCenter(a, b, t.own);
#pragma unroll
  for (int from = 0; from < kAxisRows; from += kPart) {
    if (from >= rows) break;
    if (b.offset >= 0) {
      float part[kPart];
#pragma unroll
      for (int i = 0; i < kPart; ++i) part[i] = sum[from + i].x * center.x + sum[from + i].y * center.y;
      const float shift = sumColumns(part, lane);
      const int row = t.row + from + lane;
      if (lane < kPart && row < b.rows) addGlobal(&a.shifts[b.offset + row], shift);
    }
    if (t.own < b.columns) {
      const int first = b.weight + (t.row + from) * b.stride;
      f32x2 value[kPart];
      loadRows(a.weights + first, b.stride, t.own, rows - from, value);
#pragma unroll
      for (int i = 0; i < kPart; ++i) value[i] += sum[from + i] * scale;
      storeRows(a.weights + first, b.stride, t.own, b.columns, rows - from, value);
      u16x2 rounded[kPart];
#pragma unroll
      for (int i = 0; i < kPart; ++i) rounded[i] = {bf16Round(value[i].x), bf16Round(value[i].y)};
      storeRows(a.rounded + first, b.stride, t.own, b.columns, rows - from, rounded);
      const f32x2 none[kPart] = {};
      storeRows(a.gradient + first, b.stride, t.own, b.columns, rows - from, none);
    }
  }
}

// 回さない重みの Adam。偏りの項では、行列の歩で動いた出力の平均の分を引く。order は、並べ替えた列の要素の、重みの列の中の場所。
__global__ __launch_bounds__(kAxisThreads) void axisPlainKernel(AxisArrays a, AdamStep s, int from, int to) {
  const int at = from + static_cast<int>(blockIdx.x) * kAxisThreads + threadIdx.x;
  if (at >= to) return;
  const int own = a.order[at];
  const float move = adamMove(s, a.gradient[own], a.first[at], a.second[at], a.rates[at]) - a.shifts[own];
  const float value = a.weights[own] + move;
  a.weights[own] = value;
  a.shifts[own] = 0.0f;
  a.rounded[own] = bf16Round(value);
  a.gradient[own] = 0.0f;
}

dim3 groups(int count, int size) { return dim3(static_cast<unsigned>((count + size - 1) / size)); }

}  // namespace

void axisStep(const AxisCounts& n, const AdamStep& step, float keep, const AxisArrays& arrays, gpu::Stream stream) {
  if (n.tiles <= 0 || n.flips <= 0 || n.squares <= 0 || n.turned <= 0 || n.total < n.turned) {
    throw std::invalid_argument("invalid axis counts " + std::to_string(n.tiles) + ", " + std::to_string(n.flips) +
                                ", " + std::to_string(n.squares) + ", " + std::to_string(n.turned) + ", " +
                                std::to_string(n.total));
  }
  const dim3 threads(kAxisThreads);
  const float* zeros = arrays.work + n.turned;  // 途中の値の余りは、いつも 0
  if (keep >= 0) {
    axisCenterKernel<<<groups(n.tiles, kAxisWaves), threads, 0, stream>>>(arrays, n.tiles);
    PRISM_GPU(gpu::lastError());
    axisSquaresKernel<<<groups(n.squares, kAxisWaves), threads, 0, stream>>>(arrays, n.squares, keep, zeros);
    PRISM_GPU(gpu::lastError());
  }
  axisEnterKernel<<<groups(n.tiles, kAxisWaves), threads, 0, stream>>>(arrays, n.tiles, zeros);
  PRISM_GPU(gpu::lastError());
  axisStepKernel<<<groups(n.tiles, kAxisWaves), threads, 0, stream>>>(arrays, step, n.tiles, zeros);
  PRISM_GPU(gpu::lastError());
  axisReturnKernel<<<groups(n.flips, kAxisWaves), threads, 0, stream>>>(arrays, n.flips, zeros);
  PRISM_GPU(gpu::lastError());
  axisLeaveKernel<<<groups(n.tiles, kAxisWaves), threads, 0, stream>>>(arrays, n.tiles, zeros);
  PRISM_GPU(gpu::lastError());
  if (n.total > n.turned) {
    axisPlainKernel<<<groups(n.total - n.turned, kAxisThreads), threads, 0, stream>>>(arrays, step, n.turned, n.total);
    PRISM_GPU(gpu::lastError());
  }
}

}  // namespace prism::PRISM_RULE::training
