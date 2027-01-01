// 16 行ずつ、ゲートのある手を順に詰めて Δ を計算し、各手の価値を合成する。
#include "inference/composed/action_value.h"

#include "backend/row_major_product.h"
#include "inference/composed/bf16_tiles.h"
#include "inference/feed_forward_tiles.h"
#include "inference/width.h"

namespace prism::composed {
namespace {

using tile::kThreads;
using tile::kWaves;
constexpr int kRowsPerGroup = 16;
constexpr int kGroupActions = kRowsPerGroup * kMaxActions;
constexpr int kGateTile = 16;
static_assert(kGateTile == 2 * kWaves);

struct alignas(16) ValueShared {
  uint16_t input[kGateTile][3 * kHidden + 8];
  float delta[kGroupActions];
  float score[kGroupActions];  // 合成した s（手番のゲートの M を求めるのに使う）
  float exact[kGateTile][kMaxGateFeatures];
  float partial[kWaves][kGateTile];
  int kind[kGateTile];
  short gateAction[kGroupActions];
  Composition composition[kGroupActions];  // 手の値の作り方（Composition）
  int gateCount;
};

static_assert(sizeof(ValueShared) <= device::kStaticSharedBytes);

__device__ __forceinline__ int roleOf(const ActionValueArgs& args, int action, Bounds& bounds) {
  const int role = args.actions.read(action, args.actions.column.role, bounds);
  (void)bounds.index(static_cast<size_t>(role), 1, args.roles.count);
  return min(max(role, 0), kMaxRoles - 1);
}

__device__ __forceinline__ int firstTransition(const ActionTable& actions, int action, Bounds& bounds) {
  const int representative = actions.read(action, actions.column.representative, bounds);
  return actions.read(representative, actions.column.firstTransition, bounds);
}

__device__ __forceinline__ float discard(const ActionValueArgs& args, int transition, Bounds& bounds) {
  return args.value.data[bounds.index(transition, 1, args.value.limit)];
}

__device__ __forceinline__ void readTransition(const ActionValueArgs& args, int transition, int col, float (&values)[8],
                                               Bounds& bounds) {
  const size_t at = bounds.index(static_cast<size_t>(transition) * kHidden + col, 8, args.transition.limit);
  unpack8(*reinterpret_cast<const u32x4*>(args.transition.data + at), values);
}

// Σ softmax(B/τ)·z を遷移の順に積和で足す。対象外の手は transition(i) が −1 を返す。
template <class Transition>
__device__ __forceinline__ void aggregate(const ActionValueArgs& args, int count, Transition transition, int col,
                                          float (&e)[8], Bounds& bounds) {
  float maximum = -INFINITY;
  for (int i = 0; i < count; ++i) {
    const int t = transition(i);
    if (t >= 0) maximum = fmaxf(maximum, discard(args, t, bounds) / args.tau);
  }
  float total = 0.0f;
  for (int i = 0; i < count; ++i) {
    const int t = transition(i);
    if (t >= 0) total += expf(discard(args, t, bounds) / args.tau - maximum);
  }
#pragma unroll
  for (int c = 0; c < 8; ++c) e[c] = 0.0f;
  for (int i = 0; i < count; ++i) {
    const int t = transition(i);
    if (t < 0) continue;
    const float weight = expf(discard(args, t, bounds) / args.tau - maximum) / total;
    float values[8];
    readTransition(args, t, col, values, bounds);
#pragma unroll
    for (int c = 0; c < 8; ++c) e[c] = fusedMultiplyAdd(weight, values[c], e[c]);
  }
}

// 手番のゲートの基準は、行の代表の打牌だけを混ぜた表現。
__device__ __forceinline__ void turnBase(const ActionValueArgs& args, int row, int col, float (&e)[8], Bounds& bounds) {
  const auto& rows = args.rows;
  const auto& actions = args.actions;
  const int first = rows.read(row, rows.column.firstAction, bounds);
  const int count = rows.read(row, rows.column.actions, bounds);
  aggregate(
      args, count,
      [&](int i) {
        const int a = first + i;
        if (args.roles.composition[roleOf(args, a, bounds)] != Composition::DISCARD_VALUE ||
            actions.read(a, actions.column.representative, bounds) != a)
          return -1;
        return actions.read(a, actions.column.firstTransition, bounds);
      },
      col, e, bounds);
}

// lane ごとに 8 列。二乗和は第 2 列の二乗を丸めてから第 1 列を積和で足す。
__device__ __forceinline__ void normalizeInto(uint16_t* dst, const float (&e)[8], int col0, const ActionValueArgs& args,
                                              Bounds& bounds) {
  float sum = fusedMultiplyAdd(e[0], e[0], roundedMultiply(e[1], e[1]));
#pragma unroll
  for (int c = 2; c < 8; ++c) {
    sum = fusedMultiplyAdd(e[c], e[c], sum);
  }
  sum = waveSum(sum);
  const float r = rsqrtf(tile::meanPlusEpsilon<kHidden>(sum, args.epsilon));
  const size_t g = bounds.index(col0, 8, args.weights.gateNorm.limit);
  float values[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    values[c] = (e[c] * r) * args.weights.gateNorm.data[g + c];
  }
  *reinterpret_cast<u32x4*>(dst + col0) = pack8(values);
}

// 最初のウェーブが、ゲートのある手の位置を元の順に詰める。
__device__ __forceinline__ void collectGates(ValueShared& shared, const ActionValueArgs& args, int firstAction,
                                             int actionCount, Bounds& bounds) {
  const int lane = threadIdx.x % kWave;
  int running = 0;
  for (int base = 0; base < actionCount; base += kWave) {
    const int local = base + lane;
    bool isGate = false;
    if (local < actionCount) {
      const int role = args.actions.read(firstAction + local, args.actions.column.role, bounds);
      isGate = role >= 0 && role < args.roles.count && args.roles.gateKind[role] >= 0;
    }
    const unsigned long long mask = device::ballot(isGate);
    const int position = running + __popcll(mask & ((1ull << lane) - 1ull));
    if (isGate) {
      shared.gateAction[position] = static_cast<short>(local);
    }
    running += __popcll(mask);
  }
  if (lane == 0) {
    shared.gateCount = running;
  }
}

// 入力は [正規化した手の表現, 正規化した基準, 局の状態]。立直の基準はダマ、応答の基準は PASS。
__device__ __forceinline__ void gateInputs(ValueShared& shared, const ActionValueArgs& args, int firstAction, int tile0,
                                           int gateCount, Bounds& bounds) {
  const auto& actions = args.actions;
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int col0 = lane * 8;
  for (int gr = 2 * wave; gr < 2 * wave + 2; ++gr) {
    uint16_t* dst = shared.input[gr];
    const int gi = tile0 + gr;
    if (gi >= gateCount) {
      const u32x4 zero = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int part = 0; part < 3; ++part) {
        *reinterpret_cast<u32x4*>(dst + part * kHidden + col0) = zero;
      }
      if (lane < kMaxGateFeatures) {
        shared.exact[gr][lane] = 0.0f;
      }
      if (lane == 0) {
        shared.kind[gr] = 0;
      }
      continue;
    }
    const int action = firstAction + shared.gateAction[gi];
    const int role = roleOf(args, action, bounds);

    const int representative = actions.read(action, actions.column.representative, bounds);
    const int first = actions.read(representative, actions.column.firstTransition, bounds);
    const int count = actions.read(representative, actions.column.transitions, bounds);
    float e[8];
    if (count == 1)
      readTransition(args, first, col0, e, bounds);
    else
      aggregate(args, count, [&](int i) { return first + i; }, col0, e, bounds);
    normalizeInto(dst, e, col0, args, bounds);

    const int row = actions.read(action, actions.column.row, bounds);
    if (args.roles.composition[role] == Composition::TURN_GATE) {
      turnBase(args, row, col0, e, bounds);
    } else {
      const int base = actions.read(action, actions.column.base, bounds);
      readTransition(args, firstTransition(actions, max(base, 0), bounds), col0, e, bounds);
    }
    normalizeInto(dst + kHidden, e, col0, args, bounds);
    *reinterpret_cast<u32x4*>(dst + 2 * kHidden + col0) = *reinterpret_cast<const u32x4*>(
        args.state.data + bounds.index(static_cast<size_t>(row) * kHidden + col0, 8, args.state.limit));
    if (lane < kMaxGateFeatures) {
      shared.exact[gr][lane] =
          lane < args.actionExactWidth
              ? args.actionExact.data[bounds.index(static_cast<size_t>(action) * args.actionExactWidth + lane, 1,
                                                   args.actionExact.limit)]
              : 0.0f;
    }
    if (lane == 0) {
      shared.kind[gr] = args.roles.gateKind[role];
    }
  }
}

// ゲートの列をウェーブに配る。W_g の積より先に種類ごとの係数とバイアスを読む。
__device__ __forceinline__ void gateProduct(ValueShared& shared, const ActionValueArgs& args, Bounds& bounds) {
  const int wave = threadIdx.x / kWave;
  const int half = (threadIdx.x % kWave) / 16;
  const int lanes = threadIdx.x % 16;
  float rowSum[8]{};
  for (int n = wave; n < args.gate / 16; n += kWaves) {
    const int unit = n * 16 + lanes;
    // 行列積に依らない c・β_k・w_k,g の読み込みは先に発行する（積を計算する間に届く）。
    int kinds[8];
    float offsets[8];
    float outputs[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      kinds[v] = shared.kind[2 * v + half];
      offsets[v] =
          bf16::load(args.weights.kindOffset.data, args.weights.kindOffset.limit, kinds[v] * args.gate + unit, bounds);
      outputs[v] =
          bf16::load(args.weights.gateOutput.data, args.weights.gateOutput.limit, kinds[v] * args.gate + unit, bounds);
    }
    const float bias = bf16::load(args.weights.gateHiddenBias.data, args.weights.gateHiddenBias.limit, unit, bounds);
    const f32x8 acc = row_major_product::gate<3 * kHidden>(shared.input, args.weights.gateHidden.data,
                                                           args.weights.gateHidden.limit, unit, bounds);
    // U_k·x^G: x を外側のループにして、8 行分の読み込みを一度に発行する（行ごとの和は x の順のまま）。
    float projected[8]{};
    for (int x = 0; x < args.actionExactWidth; ++x) {
      float weights[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        weights[v] = bf16::load(args.weights.exactProjection.data, args.weights.exactProjection.limit,
                                (kinds[v] * args.gate + unit) * args.actionExactWidth + x, bounds);
      }
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        projected[v] = fusedMultiplyAdd(weights[v], shared.exact[2 * v + half][x], projected[v]);
      }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const float u = (bf16Float(bf16Round(acc[v] + bias)) + offsets[v]) + projected[v];
      rowSum[v] = fusedMultiplyAdd(outputs[v], silu(u), rowSum[v]);
    }
  }
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const float sum = halfSum(rowSum[v]);
    if (lanes == 0) {
      shared.partial[wave][2 * v + half] = sum;
    }
  }
}

__device__ __forceinline__ void gateDelta(ValueShared& shared, const ActionValueArgs& args, int tile0, int gateCount,
                                          Bounds& bounds) {
  const int tid = threadIdx.x;
  if (tid < kGateTile && tile0 + tid < gateCount) {
    const int kind = shared.kind[tid];
    float delta = 0.0f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      delta += shared.partial[w][tid];
    }
    float direct = 0.0f;
    for (int x = 0; x < args.actionExactWidth; ++x) {
      direct = fusedMultiplyAdd(shared.exact[tid][x],
                                bf16::load(args.weights.exactOutput.data, args.weights.exactOutput.limit,
                                           kind * args.actionExactWidth + x, bounds),
                                direct);
    }
    delta = (delta + bf16::load(args.weights.gateOutputBias.data, args.weights.gateOutputBias.limit, kind, bounds)) +
            direct;
    shared.delta[shared.gateAction[tile0 + tid]] = delta;
  }
}

// NaN のビットをそろえる。
__device__ __forceinline__ float canonicalScore(float score) {
  return isnan(score) ? device::bits<float>(0x7fc00000u) : score;
}

// 打牌・立直・応答・PASS の値を書き、手番のゲートの基準 M に使う値を共有メモリに残す。
__device__ __forceinline__ void compose(ValueShared& shared, const ActionValueArgs& args, int firstAction,
                                        int actionCount, Bounds& bounds) {
  const auto& actions = args.actions;
  for (int local = threadIdx.x; local < actionCount; local += kThreads) {
    const int a = firstAction + local;
    const auto composition = args.roles.composition[roleOf(args, a, bounds)];
    float score = 0.0f;
    if (composition == Composition::DISCARD_VALUE) {
      score = discard(args, firstTransition(actions, a, bounds), bounds);
    } else if (composition == Composition::RIICHI_GATE) {
      const int base = actions.read(a, actions.column.base, bounds);
      score = discard(args, firstTransition(actions, max(base, 0), bounds), bounds) + shared.delta[local];
    } else if (composition == Composition::RESPONSE_GATE) {
      score = shared.delta[local];
    }
    score = 0.0f + score;
    shared.score[local] = score;
    shared.composition[local] = composition;
    if (composition != Composition::TURN_GATE)
      args.scores.data[bounds.index(a, 1, args.scores.limit)] = canonicalScore(score);
  }
}

// M は同じ行の打牌と立直の最大値。どちらもない行では 0。
__device__ __forceinline__ void composeTurn(const ValueShared& shared, const ActionValueArgs& args, int firstAction,
                                            int actionCount, Bounds& bounds) {
  const auto& rows = args.rows;
  for (int local = threadIdx.x; local < actionCount; local += kThreads) {
    if (shared.composition[local] != Composition::TURN_GATE) continue;
    const int a = firstAction + local;
    const int row = args.actions.read(a, args.actions.column.row, bounds);
    const int rowFirst = rows.read(row, rows.column.firstAction, bounds) - firstAction;
    const int rowEnd = min(rowFirst + rows.read(row, rows.column.actions, bounds), actionCount);
    float pivot = 0.0f;
    bool havePivot = false;
    for (int b = max(rowFirst, 0); b < rowEnd; ++b) {
      if (shared.composition[b] == Composition::DISCARD_VALUE || shared.composition[b] == Composition::RIICHI_GATE) {
        pivot = havePivot ? fmaxf(pivot, shared.score[b]) : shared.score[b];
        havePivot = true;
      }
    }
    args.scores.data[bounds.index(a, 1, args.scores.limit)] =
        canonicalScore(0.0f + ((havePivot ? pivot : 0.0f) + shared.delta[local]));
  }
}

__global__ __launch_bounds__(kThreads) void actionValueKernel(ActionValueArgs args) {
  __shared__ ValueShared shared;
  Bounds bounds;
  const int row0 = blockIdx.x * kRowsPerGroup;
  const int last = min(row0 + kRowsPerGroup, args.rowCount) - 1;
  const auto& rows = args.rows;
  const int first = rows.read(row0, rows.column.firstAction, bounds);
  const int end = rows.read(last, rows.column.firstAction, bounds) + rows.read(last, rows.column.actions, bounds);
  const int count = end - first;
  (void)bounds.index(count, 0, kGroupActions);
  if (threadIdx.x < kWave) collectGates(shared, args, first, count, bounds);
  tile::barrier();
  const int gates = shared.gateCount;
  for (int tile0 = 0; tile0 < gates; tile0 += kGateTile) {
    gateInputs(shared, args, first, tile0, gates, bounds);
    tile::barrier();
    gateProduct(shared, args, bounds);
    tile::barrier();
    gateDelta(shared, args, tile0, gates, bounds);
    tile::barrier();
  }
  compose(shared, args, first, count, bounds);
  tile::barrier();
  composeTurn(shared, args, first, count, bounds);
  bounds.trap();
}

}  // namespace

void launchActionValue(const ActionValueArgs& args, gpu::Stream stream) {
  const dim3 grid((args.rowCount + kRowsPerGroup - 1) / kRowsPerGroup);
  actionValueKernel<<<grid, dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::composed
