#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "inference/width.h"
#include "training/actor_gradient.h"
#include "training/actor_values.h"
#include "training/device_sum.h"
#include "training/layer_launch.h"
#include "training/layer_tiles.h"
#include "training/value_heads.h"
#include "backend/training_shared.h"

namespace prism::PRISM_RULE::training {
namespace {

// 学習の頭。遷移の表現 z と、固定のトークンの状態 y から、価値・順位・局の終わり方の目的関数と、その勾配を求める。N は RMSNorm、⌊·⌉ は BF16 への
// 1 回の丸めで、z・y のほかは FP32。
//
//   手の表現:  p = softmax(v/τ)、V = Σ p·v、e = Σ p·z（和は手の遷移について取り、p には勾配を流さない。v は打つ価値）
//   打牌:      u = ⌊N(e)·Wᵀ + b⌉、s = silu(u)·O + 数値·E
//   ゲート:    u = ⌊[N(e) N(ē) y₀]·Wᵀ + b⌉ + β_k + 数値·U_k、s = silu(u)·O_k + b_k + 数値·E_k（ē は基準の手の表現、k は種類）
//   順位:      u = ⌊[局の状態、席の状態]·Wᵀ + b⌉、P = silu(u)·Qᵀ + c、ロジット = P₀ + (中心化した手の座標)·P₁₋₃
//   終わり方:  ロジット = ⌊[N(e) y₀]·Wᵀ + b⌉
//
// 手の座標は、打牌なら s、立直はダマの座標 + s、応答は s、手番はその局面の最善の打牌か立直の座標 + s、ほかは 0。線形層の入力は、幅 kHidden の
// 区画に分けて 1 つの配列に並べ、出力も 1 つの配列に並べる。どちらも、打牌・ゲート・順位・終わり方の順。
constexpr int kColumns = kHidden / kMatrixTile / tile::kWaves;  // ウェーブが受け持つ列のタイル
constexpr int kRowTiles = kFeedForwardRowTiles;
constexpr int kThreads = tile::kThreads;
constexpr int kWaves = tile::kWaves;
constexpr int kVectors = kHidden / kWave;  // 幅 kHidden の行のうち、lane が持つ成分の数。i 番目は lane + 32·i
// 終わり方は自分の和了 14、相手ごとに放銃 5・ツモ 4・他家間のロン 3、流局は聴牌の有無と人数、途中流局 1。
// 聴牌までの巡数 9 と局末までの巡数 8 を加え、タイルへ切り上げる。
constexpr int kClasses = 14 + (5 + 4 + 3) * kOpponents + 2 * kSeats + 1 + 9 + 8;
constexpr int kFinishWidth = (kClasses + kMatrixTile - 1) / kMatrixTile * kMatrixTile;
static_assert(kFinishWidth == (kSeats == 4 ? 80 : 64));
constexpr int kNorms = kStateCopy;
constexpr int kHeadLayers = 4;
constexpr int kFinishParts = 2;
constexpr int kParts[kHeadLayers] = {1, 3, kLeadingTokens, kFinishParts};  // 線形層の入力の区画の数

using Slice = float[kVectors];

__device__ __forceinline__ int readIndex(int value, int lane) {
  return static_cast<int>(readLane(static_cast<uint32_t>(value), lane));
}

__device__ __forceinline__ void loadSlice(Slice& values, const uint16_t* row, int lane) {
  uint16_t raw[kVectors];
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    raw[i] = row[lane + kWave * i];
  }
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    values[i] = bf16Float(raw[i]);
  }
}

__device__ __forceinline__ void loadSlice(Slice& values, const float* row, int lane) {
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    values[i] = row[lane + kWave * i];
  }
}

__device__ __forceinline__ void storeSlice(uint16_t* row, const Slice& values, int lane) {
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    row[lane + kWave * i] = roundedBf16(values[i]);
  }
}

__device__ __forceinline__ void addSlice(float* row, const Slice& values, int lane) {
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    addGlobal(row + lane + kWave * i, values[i]);
  }
}

// 1 つの手の遷移の混ぜ方。lane が遷移を 1 つずつ持ち、区画の外の lane の share は 0。value は混ぜた価値。
struct Mixture {
  float share, value;

  __device__ __forceinline__ Mixture(const float* values, const HeadSection& section, float sharpness, int lane) {
    const bool held = lane < section.count;
    const float own = held ? values[section.first + lane] : -INFINITY;
    const float raw = fastExp2((own - waveMaximum(own)) * sharpness);
    share = raw / laneSum(raw);
    value = laneSum(held ? share * own : 0.0f);
  }
};

// 混ぜた手の表現 e の、lane が持つ成分。
__device__ __forceinline__ void mixRow(Slice& row, const uint16_t* transitions, const HeadSection& section, float share,
                                       int lane) {
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    row[i] = 0.0f;
  }
#pragma unroll 1
  for (int t = 0; t < section.count; ++t) {
    const float scale = readLane(share, t);
    Slice values;
    loadSlice(values, transitions + static_cast<size_t>(section.first + t) * kHidden, lane);
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      row[i] = fusedMultiplyAdd(scale, values[i], row[i]);
    }
  }
}

__device__ __forceinline__ float inverseRoot(const Slice& row, float epsilon) {
  float square = 0.0f;
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    square = fusedMultiplyAdd(row[i], row[i], square);
  }
  return inverseSqrt(fusedMultiplyAdd(laneSum(square), 1.0f / kHidden, epsilon));
}

__device__ __forceinline__ HeadSection sectionAt(const HeadSection* sections, int item) {
  const HeadSection section = sections[item];
  return {uniform(section.kind), uniform(section.first), uniform(section.count), uniform(section.member)};
}

struct MixArgs {
  int sections, finish;
  float sharpness, epsilon;
  const HeadSection* table;
  const uint16_t *states, *transitions;
  const float* values;
  const float* gains[kNorms];
  uint16_t* inputs;
  float* chosen;
};

// 線形層の入力。区画ごとに、混ぜて正規化した手の表現か、トークンの状態を置く。比べた手の価値も書く。
__global__ __launch_bounds__(kThreads) void mixKernel(MixArgs args) {
  const int lane = threadIdx.x % kWave;
  const int item = uniform(blockIdx.x * kWaves + threadIdx.x / kWave);
  if (item >= args.sections) return;
  const HeadSection section = sectionAt(args.table, item);
  uint16_t* target = args.inputs + static_cast<size_t>(item) * kHidden;
  if (section.kind == kStateCopy) {
    const uint16_t* source = args.states + static_cast<size_t>(section.first) * kHidden;
    *reinterpret_cast<u32x4*>(target + 8 * lane) = *reinterpret_cast<const u32x4*>(source + 8 * lane);
    return;
  }
  const Mixture mixture(args.values, section, args.sharpness, lane);
  if (section.kind == kFinishSection && lane == 0) {
    args.chosen[(item - args.finish) / kFinishParts] = mixture.value;
  }
  const float* gains = args.gains[section.kind];
  if (gains == nullptr) return;
  Slice row, gain;
  mixRow(row, args.transitions, section, mixture.share, lane);
  loadSlice(gain, gains, lane);
  const float inverse = inverseRoot(row, args.epsilon);
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    row[i] = row[i] * inverse * gain[i];
  }
  storeSlice(target, row, lane);
}

// 線形層 1 つの、受け持つワークグループ block からの続きと、入力の区画・出力の行の始まり。weight は、逆伝播では転置した行列の写し。
struct HeadLayer {
  int block, rows, parts, outputs, input, output;
  Span<const uint16_t> weight;
  Span<const float> bias;
};

__device__ __forceinline__ HeadLayer layerOf(const HeadLayer (&layers)[kHeadLayers], int block) {
  HeadLayer layer = layers[0];
#pragma unroll
  for (int i = 1; i < kHeadLayers; ++i) {
    if (layers[i].rows > 0 && block >= layers[i].block) {
      layer = layers[i];
    }
  }
  return layer;
}

template <class T>
__device__ __forceinline__ Span<T> from(const Span<T>& span, int rows) {
  const size_t first = static_cast<size_t>(rows) * kHidden;
  return {span.data + first, span.limit - first};
}

struct HiddenArgs {
  HeadLayer layers[kHeadLayers];
  Span<const uint16_t> inputs;
  Span<uint16_t> units;
};

// 4 つの線形層。ワークグループは 1 つの層の続きの行を受け持つ。出力の数が kHidden より少ない層では、残りの列を 0 にする。
__global__ __launch_bounds__(kThreads) void hiddenKernel(HiddenArgs args) {
  __shared__ StreamTile<kHidden> shared;
  const TileThread at(threadIdx.x);
  const HeadLayer layer = layerOf(args.layers, blockIdx.x);
  const int row0 = (blockIdx.x - layer.block) * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, layer.rows - row0);
  const int width = layer.parts * kHidden, first = at.wave * kColumns;
  const int last = (layer.outputs - 1) / kMatrixTile;
  const Span<const uint16_t> inputs = from(args.inputs, layer.input);
  Bounds bounds;
  const tile::FragmentWeights fragments = tile::fragmentWeights(layer.weight, width, at.column);
  SumFragment sum[kRowTiles][kColumns] = {};
#pragma unroll 1
  for (int part = 0; part < layer.parts; ++part) {
    stageColumns<kHidden>(shared.stream, inputs, row0, rows, width, part * kHidden, at.tid, bounds);
    tile::barrier();
    if (first <= last) {
      int base[kColumns];
#pragma unroll
      for (int j = 0; j < kColumns; ++j) {
        base[j] = tile::fragmentBase<kHidden / kMatrixTile>(fragments, min(first + j, last),
                                                            part * (kHidden / kMatrixTile), bounds);
      }
      matrix::gemmFragments<kColumns, kHidden>(sum, shared.stream, fragments, base, at.column);
    }
    tile::barrier();
  }
  RoundedVector result[kRowTiles][kColumns];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    const int column = (first + j) * kMatrixTile + at.column;
    const bool held = column < layer.outputs;
    const float bias = held ? matrix::load(layer.bias.data, layer.bias.limit, column, bounds) : 0.0f;
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const f32x8 product(sum[m][j]);
      float values[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) values[v] = held ? product[v] + bias : 0.0f;
      result[m][j] = RoundedVector(values);
    }
  }
  storeTiles(shared.stream, result, first, at);
  tile::barrier();
  const Span<uint16_t> units = from(args.units, layer.output);
  storeColumns<kHidden>(units, shared.stream, row0, rows, kHidden, 0, at.tid, bounds);
  bounds.trap();
}

struct HiddenGradientArgs {
  HeadLayer layers[kHeadLayers];
  Span<const uint16_t> gradUnits;
  Span<uint16_t> gradInputs;
};

struct alignas(16) HiddenGradientShared : StreamTile<kHidden> {
  uint16_t gradient[kFeedForwardRows][kHidden + tile::kPad];
};

// 4 つの線形層の入力の勾配。
__global__ __launch_bounds__(kThreads) void hiddenGradientKernel(HiddenGradientArgs args) {
  PRISM_TRAINING_SHARED(HiddenGradientShared, shared);
  const TileThread at(threadIdx.x);
  const HeadLayer layer = layerOf(args.layers, blockIdx.x);
  const int row0 = (blockIdx.x - layer.block) * kFeedForwardRows;
  const int rows = min(kFeedForwardRows, layer.rows - row0);
  const int first = at.wave * kColumns;
  const Span<const uint16_t> gradient = from(args.gradUnits, layer.output);
  const Span<uint16_t> inputs = from(args.gradInputs, layer.input);
  Bounds bounds;
  stageColumns<kHidden>(shared.gradient, gradient, row0, rows, kHidden, 0, at.tid, bounds);
#pragma unroll 1
  for (int part = 0; part < layer.parts; ++part) {
    tile::barrier();
    const int column = part * (kHidden / kMatrixTile) + first;
    RoundedVector lowered[kRowTiles][kColumns];
    if (layer.outputs == kHidden) {
      project<kColumns, kHidden>(lowered, shared.gradient, layer.weight, {}, column, at, bounds);
    } else {
      project<kColumns, kFinishWidth>(lowered, shared.gradient, layer.weight, {}, column, at, bounds);
    }
    storeTiles(shared.stream, lowered, first, at);
    tile::barrier();
    storeColumns<kHidden>(inputs, shared.stream, row0, rows, layer.parts * kHidden, part * kHidden, at.tid, bounds);
  }
  bounds.trap();
}

// 隠れ層の活性と数値の列を 3 つの座標に写す重みか、その勾配。exact は lane の番号の列の物で、列の外の lane は 0。
struct AxisWeights {
  Slice units[kAxes];
  float exact[kAxes];
};

// 重みの配列の中の位置。座標ごとに、lane が持つ成分 column の重みと、数値の列 fact の重みを指す。
struct DiscardPlaces {
  int axis;

  __device__ __forceinline__ const ParameterArray& units(const HeadParameters& p) const {
    return axis == 0 ? p.discardOutput : p.discardResidual;
  }
  __device__ __forceinline__ const ParameterArray& exact(const HeadParameters& p) const {
    return axis == 0 ? p.discardExact : p.discardResidualExact;
  }
  __device__ __forceinline__ int at(int column) const { return axis == 0 ? column : column * kResiduals + axis - 1; }
  __device__ __forceinline__ int fact(int column, int) const { return at(column); }
};

struct GatePlaces {
  int axis, kind;

  __device__ __forceinline__ const ParameterArray& units(const HeadParameters& p) const {
    return axis == 0 ? p.gateOutput : p.gateResidual;
  }
  __device__ __forceinline__ const ParameterArray& exact(const HeadParameters& p) const {
    return axis == 0 ? p.gateExact : p.gateResidualExact;
  }
  __device__ __forceinline__ int at(int column) const { return row() * kHidden + column; }
  __device__ __forceinline__ int fact(int column, int facts) const { return row() * facts + column; }

 private:
  __device__ __forceinline__ int row() const { return axis == 0 ? kind : kind * kResiduals + axis - 1; }
};

// places(axis) の重みを読む。
template <class Places>
__device__ __forceinline__ void loadWeights(AxisWeights& weights, const HeadParameters& p, const Places& places,
                                            int facts, int lane) {
#pragma unroll
  for (int axis = 0; axis < kAxes; ++axis) {
    const auto place = places(axis);
    const float* units = place.units(p).value;
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      weights.units[axis][i] = units[place.at(lane + kWave * i)];
    }
    weights.exact[axis] = lane < facts ? place.exact(p).value[place.fact(lane, facts)] : 0.0f;
  }
}

// places(axis) の重みの勾配に足す。
template <class Places>
__device__ __forceinline__ void addWeights(const AxisWeights& gradient, const HeadParameters& p, const Places& places,
                                           int facts, int lane) {
#pragma unroll
  for (int axis = 0; axis < kAxes; ++axis) {
    const auto place = places(axis);
    float* units = place.units(p).gradient;
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      addGlobal(units + place.at(lane + kWave * i), gradient.units[axis][i]);
    }
    if (lane < facts) {
      addGlobal(place.exact(p).gradient + place.fact(lane, facts), gradient.exact[axis]);
    }
  }
}

// 座標 s = silu(u)·O + 数値·E。
__device__ __forceinline__ void readAxes(float (&axes)[kAxes], const Slice& units, float exact,
                                         const AxisWeights& weights) {
  Slice active;
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    active[i] = siluFast(units[i]);
  }
#pragma unroll
  for (int axis = 0; axis < kAxes; ++axis) {
    float sum = exact * weights.exact[axis];
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      sum = fusedMultiplyAdd(active[i], weights.units[axis][i], sum);
    }
    axes[axis] = laneSum(sum);
  }
}

// 座標の勾配 slope から、隠れ層の出力の勾配 lowered を求め、重みの勾配を gradient に足す。
__device__ __forceinline__ void lowerAxes(Slice& lowered, AxisWeights& gradient, const Slice& units, float exact,
                                          const AxisWeights& weights, const float (&slope)[kAxes]) {
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    const float active = siluFast(units[i]);
    float sum = 0.0f;
#pragma unroll
    for (int axis = 0; axis < kAxes; ++axis) {
      sum = fusedMultiplyAdd(slope[axis], weights.units[axis][i], sum);
      gradient.units[axis][i] = fusedMultiplyAdd(slope[axis], active, gradient.units[axis][i]);
    }
    lowered[i] = siluSlope(units[i]) * sum;
  }
#pragma unroll
  for (int axis = 0; axis < kAxes; ++axis) {
    gradient.exact[axis] = fusedMultiplyAdd(slope[axis], exact, gradient.exact[axis]);
  }
}

// ゲートの隠れ層の出力。線形層の出力に、種類ごとの項を足す。
__device__ __forceinline__ void loadGate(Slice& units, const uint16_t* row, const HeadParameters& p, int kind,
                                         const float* facts, int width, int lane) {
  loadSlice(units, row, lane);
  Slice offset;
  loadSlice(offset, p.gateOffset.value + kind * kHidden, lane);
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    units[i] += offset[i];
  }
#pragma unroll 1
  for (int x = 0; x < width; ++x) {
    const float fact = readLane(facts[x], 0);
    if (fact == 0.0f) continue;
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      units[i] =
          fusedMultiplyAdd(fact, p.gateProjection.value[(kind * kHidden + lane + kWave * i) * width + x], units[i]);
    }
  }
}

struct RowArgs {
  HeadShape shape;
  HeadObjective objective;
  HeadParameters parameters;
  HeadInputs inputs;
  const uint16_t* units;
  uint16_t* gradUnits;
  float *chosen, *sum, *leading, *stats;
};

// 局面 1 つの、比べた手の終わり方の対数尤度 told を足し、ロジットの勾配を書く。scale は対数尤度に掛ける重みで、勾配にはさらに係数を掛ける。
__device__ __forceinline__ void finishObjective(float (&told)[kFinishQuestions], const RowArgs& args, int compared,
                                                float scale, int lane) {
  constexpr int kPieces = (kFinishWidth + kWave - 1) / kWave;
  const HeadShape& s = args.shape;
  const size_t row = static_cast<size_t>(s.discards + s.gates + s.rows + compared) * kHidden;
  float logit[kPieces];
  Slice slope = {};
#pragma unroll
  for (int i = 0; i < kPieces; ++i) {
    logit[i] = bf16Float(args.units[row + lane + kWave * i]);
  }
  int first = 0;
#pragma unroll
  for (int q = 0; q < kFinishQuestions; ++q) {
    const int end = first + s.classes[q];
    const int answer = first + args.inputs.finishes[compared * kFinishQuestions + q];
    const auto asked = [&](int i) { return lane + kWave * i >= first && lane + kWave * i < end; };
    float high = -INFINITY, sum = 0.0f, picked = 0.0f;
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      high = fmaxf(high, asked(i) ? logit[i] : -INFINITY);
    }
    high = waveMaximum(high);
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      sum += asked(i) ? expf(logit[i] - high) : 0.0f;
      picked += lane + kWave * i == answer ? logit[i] : 0.0f;
    }
    sum = laneSum(sum);
    told[q] = fusedMultiplyAdd(scale, laneSum(picked) - high - logf(sum), told[q]);
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      if (asked(i)) {
        const float target = lane + kWave * i == answer ? 1.0f : 0.0f;
        slope[i] = args.objective.finish * scale * (target - expf(logit[i] - high) / sum);
      }
    }
    first = end;
  }
  storeSlice(args.gradUnits + row, slope, lane);
}

// 局面の目的関数と、頭の線形層の出力の勾配。ウェーブが 1 つの局面を受け持ち、lane が合法手を 1 つずつ持つ。
__global__ __launch_bounds__(kThreads) void rowKernel(RowArgs args) {
  const int lane = threadIdx.x % kWave;
  const int index = uniform(blockIdx.x * kWaves + threadIdx.x / kWave);
  const HeadShape& s = args.shape;
  const HeadObjective& o = args.objective;
  const HeadParameters& p = args.parameters;
  if (index >= s.rows) return;
  const HeadRow row = args.inputs.rows[index];
  const int actions = uniform(row.actions), firstAction = uniform(row.action);
  HeadAction own{static_cast<int32_t>(Composition::kZero), 0, 0, 0, -1, 0};
  if (lane < actions) {
    own = args.inputs.actions[firstAction + lane];
  }
  const auto composed = [&](Composition composition) { return own.composition == static_cast<int32_t>(composition); };
  const bool riichi = composed(Composition::kRiichiGate), turn = composed(Composition::kTurnGate);
  const uint32_t discards = vote(composed(Composition::kDiscardValue));
  const uint32_t gates = vote(riichi || turn || composed(Composition::kResponseGate));
  const auto discardPlaces = [](int axis) { return DiscardPlaces{axis}; };
  const auto unitsOf = [&](int unit) { return static_cast<size_t>(unit) * kHidden; };

  // 手ごとの座標。
  float axes[kAxes] = {};
  const auto keep = [&](const float (&values)[kAxes], int owner) {
#pragma unroll
    for (int axis = 0; axis < kAxes; ++axis) {
      axes[axis] = lane == owner ? values[axis] : axes[axis];
    }
  };
  const auto discardFact = [&](int owner) {
    const int transition = readIndex(own.transition, owner);
    return lane < s.transitionFacts
               ? args.inputs.transitionFacts[static_cast<size_t>(transition) * s.transitionFacts + lane]
               : 0.0f;
  };
  AxisWeights discardWeights;
  loadWeights(discardWeights, p, discardPlaces, s.transitionFacts, lane);
  for (uint32_t rest = discards; rest != 0; rest &= rest - 1) {
    const int owner = firstSet(rest);
    Slice units;
    float values[kAxes];
    loadSlice(units, args.units + unitsOf(readIndex(own.unit, owner)), lane);
    readAxes(values, units, discardFact(owner), discardWeights);
    keep(values, owner);
  }
  for (uint32_t rest = gates; rest != 0; rest &= rest - 1) {
    const int owner = firstSet(rest), kind = readIndex(own.kind, owner);
    const float* facts = args.inputs.actionFacts + static_cast<size_t>(firstAction + owner) * s.actionFacts;
    AxisWeights weights;
    loadWeights(weights, p, [&](int axis) { return GatePlaces{axis, kind}; }, s.actionFacts, lane);
    Slice units;
    float values[kAxes];
    loadGate(units, args.units + unitsOf(s.discards + readIndex(own.unit, owner)), p, kind, facts, s.actionFacts, lane);
    readAxes(values, units, lane < s.actionFacts ? facts[lane] : 0.0f, weights);
    values[0] += p.gateBias.value[kind];
#pragma unroll
    for (int axis = 1; axis < kAxes; ++axis) {
      values[axis] += p.gateResidualBias.value[kind * kResiduals + axis - 1];
    }
    keep(values, owner);
  }

  // 立直はダマの座標に、手番のほかの手は最善の打牌か立直の座標に足し、手の平均を引く。
#pragma unroll
  for (int axis = 0; axis < kAxes; ++axis) {
    const float dama = device::shuffle(axes[axis], own.base);
    axes[axis] += riichi ? dama : 0.0f;
  }
  const bool leads = riichi || composed(Composition::kDiscardValue);
  const float high = waveMaximum(leads ? axes[0] : -INFINITY);
  const uint32_t tied = vote(leads && axes[0] == high);
  const int pivot = tied == 0 ? 0 : firstSet(tied);
#pragma unroll
  for (int axis = 0; axis < kAxes; ++axis) {
    const float best = readLane(axes[axis], pivot);
    axes[axis] += turn ? best : 0.0f;
    axes[axis] -= laneSum(axes[axis]) / actions;
  }

  // 順位の係数。
  Slice rankUnits;
  loadSlice(rankUnits, args.units + unitsOf(s.discards + s.gates + index), lane);
  float coefficients[kRankCoefficients];
#pragma unroll
  for (int j = 0; j < kRankCoefficients; ++j) {
    Slice weights;
    loadSlice(weights, p.placementProjection.value + j * kHidden, lane);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      sum = fusedMultiplyAdd(siluFast(rankUnits[i]), weights[i], sum);
    }
    coefficients[j] = laneSum(sum) + p.placementOffset.value[j] + o.start[j];
  }

  // 順位の交差エントロピーと、ロジットの勾配。
  const bool told = own.compared >= 0;
  const float inverse = 1.0f / uniform(row.comparisons);
  const float multiplier = args.inputs.weights[2 * index + 1];
  float logits[kSeats], slopes[kSeats], entropy = 0.0f;
  {
    float top = -INFINITY, sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kSeats; ++j) {
      logits[j] = coefficients[j];
#pragma unroll
      for (int axis = 0; axis < kAxes; ++axis) {
        logits[j] = fusedMultiplyAdd(axes[axis], coefficients[kSeats * (1 + axis) + j], logits[j]);
      }
      top = fmaxf(top, logits[j]);
    }
#pragma unroll
    for (int j = 0; j < kSeats; ++j) {
      slopes[j] = expf(logits[j] - top);
      sum += slopes[j];
    }
    const float norm = top + logf(sum), scale = o.rank * multiplier * inverse;
#pragma unroll
    for (int j = 0; j < kSeats; ++j) {
      const float target = told ? args.inputs.outcomes[own.compared * kSeats + j] : 0.0f;
      entropy = fusedMultiplyAdd(target * inverse, norm - logits[j], entropy);
      slopes[j] = told ? scale * (target - slopes[j] / sum) : 0.0f;
    }
    entropy = laneSum(entropy);
  }

  // 価値の目的関数と、その勾配。
  float objective, gain;
  {
    const float value = told ? args.chosen[own.compared] : -INFINITY;
    const float utility = told ? args.inputs.utilities[own.compared] : 0.0f;
    const float top = waveMaximum(value);
    const float share = told ? expf((value - top) / o.lambda) : 0.0f;
    const float residual = told ? utility - value : 0.0f;
    const float sum = laneSum(share), mean = laneSum(residual) * inverse;
    const float expected = laneSum(share * residual) / sum;
    const float off = told ? residual - mean : 0.0f;
    objective = expected + top + o.lambda * logf(sum * inverse) - 0.5f * o.center * inverse * laneSum(off * off);
    if (told) {
      args.chosen[own.compared] =
          args.inputs.weights[2 * index] * (share / sum * (residual - expected) / o.lambda + o.center * inverse * off);
    }
    // 同じ価値の手が並べば、先に比べた手を選ぶ。
    const float order = told && value == top ? -static_cast<float>(own.compared) : -INFINITY;
    const float foremost = waveMaximum(order);
    const float chosen = told && order == foremost ? utility : 0.0f;
    gain = laneSum(chosen - (own.compared == row.compared ? utility : 0.0f));
  }

  // 順位の係数の側の逆伝播。
  {
    Slice partial = {};
#pragma unroll
    for (int j = 0; j < kRankCoefficients; ++j) {
      const int axis = j / kSeats - 1;
      const float slope = laneSum(axis < 0 ? slopes[j % kSeats] : axes[axis < 0 ? 0 : axis] * slopes[j % kSeats]);
      Slice weights;
      loadSlice(weights, p.placementProjection.value + j * kHidden, lane);
#pragma unroll
      for (int i = 0; i < kVectors; ++i) {
        partial[i] = fusedMultiplyAdd(slope, weights[i], partial[i]);
        addGlobal(p.placementProjection.gradient + j * kHidden + lane + kWave * i, slope * siluFast(rankUnits[i]));
      }
      if (lane == j) {
        addGlobal(p.placementOffset.gradient + j, slope);
      }
    }
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      partial[i] *= siluSlope(rankUnits[i]);
    }
    storeSlice(args.gradUnits + unitsOf(s.discards + s.gates + index), partial, lane);
  }

  // 手の座標の勾配を、座標を作った手へ戻す。
  float slope[kAxes];
#pragma unroll
  for (int axis = 0; axis < kAxes; ++axis) {
    slope[axis] = 0.0f;
#pragma unroll
    for (int j = 0; j < kSeats; ++j) {
      slope[axis] = fusedMultiplyAdd(slopes[j], coefficients[kSeats * (1 + axis) + j], slope[axis]);
    }
    const float mean = laneSum(slope[axis]) / actions;
    slope[axis] = lane < actions ? slope[axis] - mean : 0.0f;
    const float turned = laneSum(turn ? slope[axis] : 0.0f);
    slope[axis] += lane == pivot ? turned : 0.0f;
  }
  for (uint32_t rest = vote(riichi); rest != 0; rest &= rest - 1) {
    const int owner = firstSet(rest), base = readIndex(own.base, owner);
#pragma unroll
    for (int axis = 0; axis < kAxes; ++axis) {
      const float shared = readLane(slope[axis], owner);
      slope[axis] += lane == base ? shared : 0.0f;
    }
  }

  // 打牌とゲートの逆伝播。
  AxisWeights total = {};
  for (uint32_t rest = discards; rest != 0; rest &= rest - 1) {
    const int owner = firstSet(rest);
    const size_t unit = unitsOf(readIndex(own.unit, owner));
    float shared[kAxes];
#pragma unroll
    for (int axis = 0; axis < kAxes; ++axis) {
      shared[axis] = readLane(slope[axis], owner);
    }
    Slice units, lowered;
    loadSlice(units, args.units + unit, lane);
    lowerAxes(lowered, total, units, discardFact(owner), discardWeights, shared);
    storeSlice(args.gradUnits + unit, lowered, lane);
  }
  if (discards != 0) {
    addWeights(total, p, discardPlaces, s.transitionFacts, lane);
  }
  for (uint32_t rest = gates; rest != 0; rest &= rest - 1) {
    const int owner = firstSet(rest), kind = readIndex(own.kind, owner);
    const float* facts = args.inputs.actionFacts + static_cast<size_t>(firstAction + owner) * s.actionFacts;
    const auto places = [&](int axis) { return GatePlaces{axis, kind}; };
    const size_t unit = unitsOf(s.discards + readIndex(own.unit, owner));
    float shared[kAxes];
#pragma unroll
    for (int axis = 0; axis < kAxes; ++axis) {
      shared[axis] = readLane(slope[axis], owner);
    }
    AxisWeights weights, gradient = {};
    loadWeights(weights, p, places, s.actionFacts, lane);
    Slice units, lowered;
    loadGate(units, args.units + unit, p, kind, facts, s.actionFacts, lane);
    lowerAxes(lowered, gradient, units, lane < s.actionFacts ? facts[lane] : 0.0f, weights, shared);
    storeSlice(args.gradUnits + unit, lowered, lane);
    addWeights(gradient, p, places, s.actionFacts, lane);
    addSlice(p.gateOffset.gradient + kind * kHidden, lowered, lane);
#pragma unroll 1
    for (int x = 0; x < s.actionFacts; ++x) {
      const float fact = readLane(facts[x], 0);
      if (fact == 0.0f) continue;
#pragma unroll
      for (int i = 0; i < kVectors; ++i) {
        addGlobal(p.gateProjection.gradient + (kind * kHidden + lane + kWave * i) * s.actionFacts + x,
                  fact * lowered[i]);
      }
    }
    if (lane == 0) {
      addGlobal(p.gateBias.gradient + kind, shared[0]);
#pragma unroll
      for (int axis = 1; axis < kAxes; ++axis) {
        addGlobal(p.gateResidualBias.gradient + kind * kResiduals + axis - 1, shared[axis]);
      }
    }
  }

  // 局の終わり方。
  float likelihood[kFinishQuestions] = {};
  if (s.classes[0] > 0) {
    for (uint32_t rest = vote(told); rest != 0; rest &= rest - 1) {
      finishObjective(likelihood, args, readIndex(own.compared, firstSet(rest)), multiplier * inverse, lane);
    }
  }
  if (lane == 0) {
    float* stats = args.stats + row.tally * kHeadStats;
    addGlobal(stats, objective);
    addGlobal(stats + 1, entropy);
    addGlobal(stats + 2, gain);
#pragma unroll
    for (int q = 0; q < kFinishQuestions; ++q) {
      addGlobal(stats + 3 + q, likelihood[q]);
    }
  }

  // 後の段が足し込む、この局面の勾配を 0 にする。
  const f32x4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
  const auto clear = [&](float* rows, int count) {
    auto* target = reinterpret_cast<f32x4*>(rows) + lane;
#pragma unroll 1
    for (int i = 0; i < count * (kHidden / (4 * kWave)); ++i) {
      target[i * kWave] = zero;
    }
  };
  clear(args.sum + static_cast<size_t>(row.transition) * kHidden, uniform(row.transitions));
  clear(args.leading + static_cast<size_t>(index) * kLeadingTokens * kHidden, kLeadingTokens);
}

struct SpreadArgs {
  int sections, finish;
  float sharpness, epsilon, share;
  const HeadSection* table;
  const uint16_t *transitions, *gradInputs;
  const float *values, *slopes;
  ParameterArray gains[kNorms];
  float *sum, *leading, *seeds, *shares;
};

// 線形層の入力の勾配を、遷移とトークンへ戻す。比べた手の遷移には、価値の勾配 seeds と混ぜる割合 shares も書く。終わり方の区画から先へは、勾配を
// share 倍にして流す。ウェーブは続きの区画 kBundle 個を受け持つ。
__global__ __launch_bounds__(kThreads) void spreadKernel(SpreadArgs args) {
  constexpr int kBundle = 4;
  const int lane = threadIdx.x % kWave;
  const int begin = uniform((blockIdx.x * kWaves + threadIdx.x / kWave) * kBundle);
  const int end = min(begin + kBundle, args.sections);
  Slice gradGains[kNorms] = {};
  uint32_t used = 0;
#pragma unroll 1
  for (int item = begin; item < end; ++item) {
    const HeadSection section = sectionAt(args.table, item);
    const bool finish = item >= args.finish;
    const float share = finish ? args.share : 1.0f;
    const bool present = !finish || args.gains[kFinishSection].value != nullptr;
    const uint16_t* source = args.gradInputs + static_cast<size_t>(item) * kHidden;
    if (section.kind == kStateCopy) {
      if (present && share != 0.0f) {
        Slice gradient;
        loadSlice(gradient, source, lane);
#pragma unroll
        for (int i = 0; i < kVectors; ++i) {
          gradient[i] *= share;
        }
        addSlice(args.leading + static_cast<size_t>(section.count) * kHidden, gradient, lane);
      }
      continue;
    }
    const Mixture mixture(args.values, section, args.sharpness, lane);
    if (finish && lane < section.count) {
      args.seeds[section.member + lane] = mixture.share * args.slopes[(item - args.finish) / kFinishParts];
      args.shares[section.member + lane] = mixture.share;
    }
    if (!present) continue;
    Slice row, gradient, gain;
    mixRow(row, args.transitions, section, mixture.share, lane);
    loadSlice(gradient, source, lane);
    loadSlice(gain, args.gains[section.kind].value, lane);
    const float inverse = inverseRoot(row, args.epsilon);
    float mean = 0.0f;
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      row[i] *= inverse;
#pragma unroll
      for (int k = 0; k < kNorms; ++k) {
        gradGains[k][i] = fusedMultiplyAdd(k == section.kind ? gradient[i] : 0.0f, row[i], gradGains[k][i]);
      }
      gradient[i] *= gain[i];
      mean = fusedMultiplyAdd(gradient[i], row[i], mean);
    }
    used |= 1u << section.kind;
    if (share == 0.0f) continue;
    mean = laneSum(mean) / kHidden;
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      gradient[i] = share * inverse * fusedMultiplyAdd(-mean, row[i], gradient[i]);
    }
#pragma unroll 1
    for (int t = 0; t < section.count; ++t) {
      const float part = readLane(mixture.share, t);
      if (part == 0.0f) continue;
      float* target = args.sum + static_cast<size_t>(section.first + t) * kHidden + lane;
#pragma unroll
      for (int i = 0; i < kVectors; ++i) {
        addGlobal(target + kWave * i, part * gradient[i]);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < kNorms; ++k) {
    if ((used >> k & 1) != 0) {
      addSlice(args.gains[k].gradient, gradGains[k], lane);
    }
  }
}

struct RoundArgs {
  size_t vectors;
  const float* source;
  uint16_t* target;
};

// FP32 の列を BF16 に丸める。スレッドは 8 成分を受け持つ。
__global__ __launch_bounds__(kThreads) void roundKernel(RoundArgs args) {
  const size_t at = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (at >= args.vectors) return;
  float values[8];
  loadRows(args.source + 8 * at, values);
  *reinterpret_cast<u32x4*>(args.target + 8 * at) = RoundedVector(values);
}

// 頭の形から決まる数。区画と線形層の出力の行の並びは、どちらも打牌・ゲート・順位・終わり方の順。
struct HeadCounts {
  int classes = 0;
  int rows[kHeadLayers], inputs[kHeadLayers], outputs[kHeadLayers];
  int sections = 0, units = 0;

  explicit HeadCounts(const HeadShape& s) : rows{s.discards, s.gates, s.rows, s.compared} {
    for (int count : s.classes) classes += count;
    for (int i = 0; i < kHeadLayers; ++i) {
      inputs[i] = sections;
      outputs[i] = units;
      sections += kParts[i] * rows[i];
      units += rows[i];
    }
  }
};

// 頭の途中の値。values は遷移ごとの価値、chosen は比べた手の価値とその勾配、sum は遷移の表現の勾配。
struct HeadValues {
  float *values, *chosen, *sum, *seeds, *shares;
  uint16_t *inputs, *units, *gradUnits, *gradInputs;
  char* actor;

  HeadValues(const HeadShape& s, Slices& slices) {
    const HeadCounts n(s);
    values = slices.take<float>(s.transitions);
    chosen = slices.take<float>(s.compared);
    sum = slices.take<float>(static_cast<size_t>(s.transitions) * kHidden);
    seeds = slices.take<float>(s.moved);
    shares = slices.take<float>(s.moved);
    inputs = slices.take<uint16_t>(static_cast<size_t>(n.sections) * kHidden);
    units = slices.take<uint16_t>(static_cast<size_t>(n.units) * kHidden);
    gradUnits = slices.take<uint16_t>(static_cast<size_t>(n.units) * kHidden);
    gradInputs = slices.take<uint16_t>(static_cast<size_t>(n.sections) * kHidden);
    actor = slices.take<char>(actorMemory(s.moved));
  }
};

void check(const HeadShape& s) {
  // 個数を int に収める前に、線形層の入力の最後の位置まで確かめる。
  const int64_t sections = static_cast<int64_t>(s.discards) + static_cast<int64_t>(kParts[1]) * s.gates +
                           static_cast<int64_t>(kLeadingTokens) * s.rows +
                           static_cast<int64_t>(kFinishParts) * s.compared;
  const bool counts = s.rows > 0 && s.transitions > 0 && s.actions >= s.compared && s.compared >= s.rows &&
                      s.moved >= s.compared && s.discards >= 0 && s.gates >= 0 && s.fixed == kFixed &&
                      sections <= INT32_MAX / kHidden;
  const bool widths =
      s.kinds > 0 && s.transitionFacts > 0 && s.transitionFacts <= kWave && s.actionFacts > 0 && s.actionFacts <= kWave;
  int64_t classes = 0;
  bool finish = true;
  for (int count : s.classes) {
    finish &= s.classes[0] == 0 ? count == 0 : count > 0;
    classes += count;
  }
  finish &= classes == 0 || (classes <= kFinishWidth && classes > kFinishWidth - kMatrixTile);
  if (!counts || !widths || !finish) {
    throw std::invalid_argument("invalid head shape " + std::to_string(s.rows) + " rows, " +
                                std::to_string(s.transitions) + " transitions, " + std::to_string(s.compared) +
                                " compared, " + std::to_string(classes) + " finishes");
  }
}

}  // namespace

size_t valueHeadsMemory(const HeadShape& shape) {
  check(shape);
  Slices slices(nullptr);
  HeadValues(shape, slices);
  return slices.used();
}

void valueHeads(const HeadShape& s, float epsilon, const HeadObjective& objective, const HeadParameters& p,
                const HeadInputs& x, void* scratch, const HeadOutputs& y, gpu::Stream stream) {
  check(s);
  Slices slices(scratch);
  const HeadValues v(s, slices);
  const HeadCounts n(s);
  const LinearLayer* const layers[kHeadLayers] = {&p.discard, &p.gates, &p.placement, &p.finish};
  const int outputs[kHeadLayers] = {kHidden, kHidden, kHidden, n.classes};
  const float sharpness = 1.4426950408889634f / objective.temperature;
  const size_t inputs = static_cast<size_t>(n.sections) * kHidden, units = static_cast<size_t>(n.units) * kHidden;

  HiddenArgs forward{};
  HiddenGradientArgs backward{};
  int groups = 0;
  for (int i = 0; i < kHeadLayers; ++i) {
    if (outputs[i] == 0) continue;
    const size_t weights =
        static_cast<size_t>(kParts[i] * kHidden) * ((outputs[i] + kMatrixTile - 1) / kMatrixTile) * kMatrixTile;
    forward.layers[i] = {groups,
                         n.rows[i],
                         kParts[i],
                         outputs[i],
                         n.inputs[i],
                         n.outputs[i],
                         {layers[i]->weight, weights},
                         {layers[i]->bias, static_cast<size_t>(outputs[i])}};
    backward.layers[i] = forward.layers[i];
    backward.layers[i].weight = {layers[i]->turned, weights};
    groups += blocks(n.rows[i], kFeedForwardRows);
  }
  forward.inputs = {v.inputs, inputs};
  forward.units = {v.units, units};
  backward.gradUnits = {v.gradUnits, units};
  backward.gradInputs = {v.gradInputs, inputs};

  const size_t transitions = s.transitions;
  launchActorValues({x.transitions, transitions * kHidden}, s.transitions, x.actor, {v.values, transitions}, stream);
  mixKernel<<<dim3(blocks(n.sections, kWaves)), dim3(kThreads), 0, stream>>>(
      {n.sections,
       n.inputs[3],
       sharpness,
       epsilon,
       x.sections,
       x.states,
       x.transitions,
       v.values,
       {p.discardNorm.value, p.gateNorm.value, p.finishNorm.value},
       v.inputs,
       v.chosen});
  hiddenKernel<<<dim3(groups), dim3(kThreads), 0, stream>>>(forward);
  rowKernel<<<dim3(blocks(s.rows, kWaves)), dim3(kThreads), 0, stream>>>(
      {s, objective, p, x, v.units, v.gradUnits, v.chosen, v.sum, y.leading, y.stats});
  const size_t sharedBytes = trainingSharedBytes<HiddenGradientShared>(hiddenGradientKernel);
  hiddenGradientKernel<<<dim3(groups), dim3(kThreads), sharedBytes, stream>>>(backward);
  PRISM_GPU(gpu::lastError());
  for (int i = 0; i < kHeadLayers; ++i) {
    if (outputs[i] == 0 || n.rows[i] == 0) continue;
    linearGradient(n.rows[i], outputs[i], kParts[i] * kHidden,
                   {v.gradUnits + static_cast<size_t>(n.outputs[i]) * kHidden,
                    v.inputs + static_cast<size_t>(n.inputs[i]) * kHidden, layers[i]->gradWeight, layers[i]->gradBias,
                    layers[i]->center, 0, kHidden},
                   stream);
  }
  spreadKernel<<<dim3(blocks(n.sections, 4 * kWaves)), dim3(kThreads), 0, stream>>>(
      {n.sections,
       n.inputs[3],
       sharpness,
       epsilon,
       objective.share,
       x.sections,
       x.transitions,
       v.gradInputs,
       v.values,
       v.chosen,
       {p.discardNorm, p.gateNorm, p.finishNorm},
       v.sum,
       y.leading,
       v.seeds,
       v.shares});
  PRISM_GPU(gpu::lastError());
  actorGradient(s.moved, {x.moved, x.transitions, x.actor, v.seeds, v.shares, v.sum, y.actor, y.centers}, v.actor,
                stream);
  const size_t vectors = static_cast<size_t>(s.transitions) * (kHidden / 8);
  roundKernel<<<dim3(blocks(vectors, kThreads)), dim3(kThreads), 0, stream>>>({vectors, v.sum, y.transitions});
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
