#include "inference/transition/actor_head.h"

#include "inference/half_precision.h"
#include "inference/transition/actor_forward.h"

namespace prism::PRISM_RULE::actor {
namespace {

constexpr int kTableThreads = 256;

__device__ __forceinline__ float& unitOf(UnitTable& table, int unit) {
  return table[unit / kMatrixTile][unit % 2][unit % kMatrixTile / 2];
}

__global__ PRISM_BLOCK_BOUNDS(kTableThreads, 1) void tableKernel(const float* __restrict__ w, ActorTables* tables) {
  const int tid = threadIdx.x;
  const float* output = w + kReadout;
  for (int i = tid; i < kHidden * kInput; i += kTableThreads) {
    const int unit = i / kInput, k = i % kInput;
    tables->projection[k / kMatrixTile][unit / kMatrixTile][unit % kMatrixTile][k % kMatrixTile] =
        half::bits(w[kProjection + unit * (kInput + 1) + k]);
  }
  for (int k = tid; k < kInput; k += kTableThreads) {
    auto& tile = tables->direct[k / kMatrixTile];
    const uint16_t rounded = half::bits(w[k]);
    tile[0][k % kMatrixTile] = rounded;
    tile[1][k % kMatrixTile] = half::bits(w[k] - half::wide(rounded));
  }
  for (int i = tid; i < kProducts * kHidden * kHidden; i += kTableThreads) {
    const int layer = i / (kHidden * kHidden), unit = i / kHidden % kHidden, k = i % kHidden;
    const float value = w[kBlocks + layer * kLayer + unit * (kHidden + 1) + k];
    const int place = k % kMatrixTile / 2 + kMatrixTile / 2 * (k % 2);
    tables->blocks[layer][unit / kMatrixTile][k / kMatrixTile][unit % kMatrixTile][place] = half::bits(value);
  }
  const auto last = [&](int unit, int k) { return w[kBlocks + kProducts * kLayer + unit * (kHidden + 1) + k]; };
  for (int unit = tid; unit < kHidden; unit += kTableThreads) {
    unitOf(tables->bias[0], unit) = w[kProjection + unit * (kInput + 1) + kInput];
    for (int layer = 0; layer < kProducts; ++layer) {
      unitOf(tables->bias[1 + layer], unit) = w[kBlocks + layer * kLayer + unit * (kHidden + 1) + kHidden];
    }
    float sum = 0.0f;
    for (int h = 0; h < kHidden; ++h) sum = fusedMultiplyAdd(last(h, unit), 0.5f * output[h], sum);
    unitOf(tables->readout[0], unit) = output[unit];
    unitOf(tables->readout[1], unit) = sum;
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (int h = 0; h < kHidden; ++h) sum = fusedMultiplyAdd(last(h, kHidden), 0.5f * output[h], sum);
    tables->offset = sum;
  }
}

constexpr int kThreads = 128;
constexpr int kPanels = 2;  // ウェーブが受け持つ、遷移のタイルの数

// 写しの読み込み。番地を、ウェーブで一様な部分の位置と、lane ごとの行の位置に分けて、VGPR の足し算を作らない。
class Reader {
 public:
  __device__ __forceinline__ Reader(const ActorTables* tables, int lane)
      : base_(reinterpret_cast<const char*>(tables)),
        resource_(device::boundedBuffer(tables, 1)),
        column_(fragmentPlace(fragmentColumnOfLane(lane) * kMatrixTile * sizeof(uint16_t))),
        half_(fragmentParityOfLane(lane) * kMatrixTile) {}

  // 重みのタイルのうち、lane の行の 16 個。
  __device__ __forceinline__ Fp16Fragment weights(const uint16_t (&tile)[kMatrixTile][kMatrixTile]) const {
    return loadFragment<Fp16Fragment>(resource_, column_, at(tile), column_, at(tile) + 16);
  }
  // 16 個のうち、lane の半分の 8 個。
  __device__ __forceinline__ u32x4 half(const uint16_t (&row)[kMatrixTile]) const {
    return device::loadWords(resource_, half_, at(row));
  }
  // タイルの成分のうち、lane が持つ 8 つの値。
  __device__ __forceinline__ f32x8 units(const float (&tile)[2][kMatrixTile / 2]) const {
    return device::bits<f32x8>(device::joinWords(device::loadWords(resource_, 2 * half_, at(tile)),
                                                 device::loadWords(resource_, 2 * half_, at(tile) + 16)));
  }

 private:
  template <class T>
  __device__ __forceinline__ int at(const T& part) const {
    return static_cast<int>(reinterpret_cast<const char*>(&part) - base_);
  }

  const char* base_;
  device::Buffer resource_;
  FragmentPlace column_;
  uint32_t half_;
};

// 遷移のタイルごとの、隠れ層の値を FP16 に丸めた物。lane は、遷移 lane & 15 の、タイルの偶数番目か奇数番目の 8 つを持つ。
using Units = u32x4[kPanels][kTiles];

// 隠れ層の値 value(v) の 8 つを、FP16 に丸めて詰める。
template <class Value>
__device__ __forceinline__ u32x4 pack8Halves(const Value& value) {
  u32x4 words;
#pragma unroll
  for (int w = 0; w < 4; ++w) words[w] = half::pack(value(2 * w), value(2 * w + 1));
  return words;
}

// 残差ブロックの層 1 つ。遷移のタイル p と出力のタイル t ごとに、積と偏りの和を take(p, t, 和) に渡す。
template <class Take>
__device__ __forceinline__ void multiply(const Units& units, const uint16_t (&weights)[kTiles][kTiles][16][16],
                                         const UnitTable& bias, const Reader& reader, const Take& take) {
  Fp16Fragment input[kPanels][kTiles];
#pragma unroll
  for (int p = 0; p < kPanels; ++p) {
#pragma unroll
    for (int k = 0; k < kTiles; ++k) input[p][k] = half::joinHalves(units[p][k]);
  }
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    Fp16Fragment parts[kTiles];
#pragma unroll
    for (int k = 0; k < kTiles; ++k) parts[k] = reader.weights(weights[t][k]);
    const SumFragment offset(reader.units(bias[t]));
    device::scheduleLoads();
#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
      SumFragment sum = offset;
#pragma unroll
      for (int k = 0; k < kTiles; ++k) {
        sum = mma(parts[k], input[p][k], sum);
      }
      take(p, t, f32x8(sum));
    }
    device::scheduleLoads();
  }
}

// ウェーブが続きの遷移のタイル kPanels 個を受け持つ。端数の束は最後の遷移を重ねて計算し、書き込みだけを省く。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void actorKernel(ActorArgs args) {
  const int lane = threadIdx.x % kWave;
  const int column = fragmentColumnOfLane(lane);
  const int half = fragmentParityOfLane(lane);
  const int start = device::firstLane((blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave) * kPanels * kMatrixTile);
  if (start >= args.transitions) return;
  const ActorTables& tables = *args.tables;
  const Reader reader(args.tables, lane);
  Bounds bounds;

  const uint16_t* rows[kPanels];
  SumFragment raw[kPanels][kTiles];
  float square[kPanels], value[kPanels];
#pragma unroll
  for (int p = 0; p < kPanels; ++p) {
    const size_t row = min(start + p * kMatrixTile + column, args.transitions - 1);
    rows[p] = args.input.data + bounds.index(row * kInput, kInput, args.input.limit) + half * kMatrixTile / 2;
    square[p] = value[p] = 0.0f;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) raw[p][t] = SumFragment{};
  }
#pragma unroll 1
  for (int k = 0; k < kInputTiles; ++k) {
    // lane は入力の 8 成分ずつを読み、二乗の和と直結の項に足して、オペランドは相方と合わせて作る。
    Fp16Fragment input[kPanels];
    const u32x4 high = reader.half(tables.direct[k][0]), low = reader.half(tables.direct[k][1]);
#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
      const u32x4 own = *reinterpret_cast<const u32x4*>(rows[p] + k * kMatrixTile);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t pair = own[w], upper = high[w], lower = low[w];
        square[p] = half::dot(pair, pair, square[p]);
        value[p] = half::dot(pair, upper, value[p]);
        value[p] = half::dot(pair, lower, value[p]);
      }
      input[p] = half::joinHalves(own);
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      const Fp16Fragment part = reader.weights(tables.projection[k][t]);
#pragma unroll
      for (int p = 0; p < kPanels; ++p) raw[p][t] = mma(part, input[p], raw[p][t]);
    }
  }

  Units first, second, third;
#pragma unroll
  for (int p = 0; p < kPanels; ++p) {
    const float inverse = inverseSqrt(fusedMultiplyAdd(square[p] + swapHalves(square[p]), 1.0f / kInput, kRmsEpsilon));
    value[p] *= inverse;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      const f32x8 sum(raw[p][t]), offset = reader.units(tables.bias[0][t]);
      first[p][t] = pack8Halves([&](int v) {
        const float product = sum[v], own = offset[v];
        return tanhFast(fusedMultiplyAdd(product, inverse, own));
      });
      device::scheduleLoads();
    }
  }
  multiply(first, tables.blocks[0], tables.bias[1], reader, [&](int p, int t, const f32x8& sum) {
    second[p][t] = pack8Halves([&](int v) {
      const float product = sum[v];
      return tanhFast(product);
    });
  });
  multiply(second, tables.blocks[1], tables.bias[2], reader, [&](int p, int t, const f32x8& sum) {
    float skip[kMatrixTile / 2];
    half::unpack8(first[p][t], skip);
    const f32x8 output = reader.units(tables.readout[0][t]);
    third[p][t] = pack8Halves([&](int v) {
      const float product = sum[v], base = skip[v], weight = output[v];
      const float unit = fusedMultiplyAdd(product, 0.5f, base);
      value[p] = fusedMultiplyAdd(unit, weight, value[p]);
      return unit;
    });
  });
  multiply(third, tables.blocks[2], tables.bias[3], reader, [&](int p, int t, const f32x8& sum) {
    const f32x8 output = reader.units(tables.readout[1][t]);
#pragma unroll
    for (int v = 0; v < kMatrixTile / 2; ++v) {
      const float product = sum[v], weight = output[v];
      value[p] = fusedMultiplyAdd(tanhFast(product), weight, value[p]);
    }
  });
#pragma unroll
  for (int p = 0; p < kPanels; ++p) value[p] += swapHalves(value[p]);
#pragma unroll
  for (int p = 0; p < kPanels; ++p) {
    const int transition = start + p * kMatrixTile + column;
    if (half == 0 && transition < args.transitions) {
      args.value.data[bounds.index(transition, 1, args.value.limit)] = value[p] + tables.offset;
    }
  }
  bounds.trap();
}

}  // namespace

void launchActorTables(const float* weights, ActorTables* tables, gpu::Stream stream) {
  tableKernel<<<dim3(1), dim3(kTableThreads), 0, stream>>>(weights, tables);
  PRISM_GPU(gpu::lastError());
}

void launchActor(const ActorArgs& args, gpu::Stream stream) {
  constexpr int kGroup = kThreads / kWave * kPanels * kMatrixTile;
  actorKernel<<<dim3((args.transitions + kGroup - 1) / kGroup), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::actor
