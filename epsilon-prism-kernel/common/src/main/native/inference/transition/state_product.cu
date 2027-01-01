#include "inference/transition/state_product.h"

#include "inference/transition/fp16_tiles.h"

namespace prism::PRISM_RULE::transition {
namespace {

using tile::kChunk;
using tile::kThreads;
using tile::kWaves;

constexpr int kOwn = kOwnTokens * kHidden;         // 局と自分の席の状態を並べた幅
constexpr int kGateRows = 16;                      // 表のワークグループが受け持つ行の数
constexpr int kSeatRows = kOpponents * kGateRows;  // その相手の席の数
constexpr int kRows = 48;                          // 積のワークグループが受け持つ遷移の数
constexpr int kRowTiles = kRows / 16;
constexpr int kColumns = kHidden / 16 / kWaves;            // 積のウェーブが受け持つ、z の列のタイルの数
constexpr int kGateBytes = kGateSlots * sizeof(uint16_t);  // 表の 1 列

struct alignas(16) GateShared {
  uint16_t own[kGateRows][kOwn + tile::kPad];       // 局と自分の席の状態
  uint16_t seats[kSeatRows][kHidden + tile::kPad];  // 相手の席の状態。相手ごとに kGateRows 行
};

struct alignas(16) ProductShared {
  fp16::MlpShared<kHidden, kRows> mlp;  // stream: ⌊z/rms(z)⌉、inner: h の kChunk 列
  uint32_t gates[kRows];                // 遷移の行の、表の始まり（バイト）
};
static_assert(sizeof(GateShared) <= device::kStaticSharedBytes && sizeof(ProductShared) <= device::kStaticSharedBytes,
              "the block exceeds the static shared memory of the device");

// 行ごとの表。ワークグループは、kGateRows 行の kChunk 列を受け持つ。
__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void gateKernel(ProductArgs args) {
  __shared__ GateShared shared;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const fp16::Place at;
  const int wave = at.wave;
  const int block = blockIdx.x;
  const int chunks = args.width / kChunk;
  const int row0 = block / chunks * kGateRows;
  const int rows = min(kGateRows, args.layout.rows - row0);
  const int unitTile = block % chunks * kWaves + wave;  // ウェーブが受け持つ、幅の中の列のタイル
  Bounds bounds;

  // 1. 状態を共有メモリに置く。1 回に、ウェーブは 1 つのトークンを写す。
  constexpr int kOwnPasses = kGateRows * kOwnTokens / kWaves;
  constexpr int kSeatPasses = kSeatRows / kWaves;
  u32x4 values[kOwnPasses + kSeatPasses];
  const auto load = [&](int row, int position) {
    const size_t token = args.layout.index(row0 + min(row, rows - 1), 0, position);
    return *reinterpret_cast<const u32x4*>(args.state.data +
                                           bounds.index(token * kHidden + lane * 8, 8, args.state.limit));
  };
#pragma unroll
  for (int pass = 0; pass < kOwnPasses; ++pass) {
    const int token = pass * kWaves + wave;
    values[pass] = load(token / kOwnTokens, token % kOwnTokens);
  }
#pragma unroll
  for (int pass = 0; pass < kSeatPasses; ++pass) {
    const int seat = pass * kWaves + wave;
    values[kOwnPasses + pass] = load(seat % kGateRows, kOwnTokens + seat / kGateRows);
  }
#pragma unroll
  for (int pass = 0; pass < kOwnPasses; ++pass) {
    const int token = pass * kWaves + wave;
    *reinterpret_cast<u32x4*>(&shared.own[token / kOwnTokens][token % kOwnTokens * kHidden + lane * 8]) = values[pass];
  }
#pragma unroll
  for (int pass = 0; pass < kSeatPasses; ++pass) {
    *reinterpret_cast<u32x4*>(&shared.seats[pass * kWaves + wave][lane * 8]) = values[kOwnPasses + pass];
  }

  // 2. 相手の q は、行の g から足し始める（同じ lane が、g と q の同じ行と列を持つ）。
  const fp16::Factor<1, kOwn> state(tile::fragmentWeights(args.weights.state, kOwn, at.row), unitTile, 0, bounds);
  const fp16::Factor<2, kHidden> seat(tile::fragmentWeights(args.weights.seat, kHidden, at.row), unitTile, 0, bounds,
                                      args.width / 16);
  tile::barrier();
  SumFragment own[1][1]{};
  fp16::multiplyRows(own, shared.own, state, at);
  SumFragment sums[kOpponents][2];
#pragma unroll
  for (int s = 0; s < kOpponents; ++s) {
    sums[s][0] = SumFragment{};
    sums[s][1] = own[0][0];
  }
  fp16::multiplyRows(sums, shared.seats, seat, at);
  f32x8 seats[kOpponents][2];
#pragma unroll
  for (int s = 0; s < kOpponents; ++s) {
#pragma unroll
    for (int k = 0; k < 2; ++k) seats[s][k] = f32x8(sums[s][k]);
  }

  // 3. 局面のある行だけ表へ書く。
  if (at.row < rows) {
    const size_t to = (static_cast<size_t>(row0 + at.row) * args.width + at.column(unitTile)) * kGateSlots;
    auto* const table = reinterpret_cast<u32x4*>(args.gates.data + bounds.index(to, 8 * kGateSlots, args.gates.limit));
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      u32x4 gates{};
#pragma unroll
      for (int s = 0; s < kOpponents; ++s) gates[s] = half::pack(seats[s][0][v], seats[s][1][v]);
      table[v] = gates;
    }
  }
  bounds.trap();
}

// 積の 1 要素の log₂e·√kOpponents 倍。a は log₂e 倍で受け取る。x' = log₂e·x について、log₂e·silu(x) = x'/(1 + 2^(−x'))。
__device__ __forceinline__ float opponentProduct(float a, float b, const u32x4& gates) {
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < kOpponents; ++s) {
    const float bent = half::addLow(a, gates[s]);
    const float active = bent * fastReciprocal(1.0f + fastExp2(-bent));
    sum = fusedMultiplyAdd(active, half::addHigh(b, gates[s]), sum);
  }
  return sum;
}

__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void productKernel(ProductArgs args) {
  __shared__ ProductShared shared;
  auto& stream = shared.mlp.stream;
  auto& inner = shared.mlp.inner;
  const int tid = threadIdx.x;
  const fp16::Place at;
  const int own = at.wave * kColumns;  // 受け持つ z の列のタイルの始まり
  const int t0 = blockIdx.x * kRows;
  const int rows = min(kRows, args.transitions - t0);
  const int width = args.width;
  const ProductWeights& w = args.weights;
  Bounds bounds;

  // 1. ⌊z/rms(z)⌉ を stream に、行の表の始まりを gates に置く。受け持ちの列の z も読んでおく。
  u32x4 next[kRowTiles][kColumns];
  fp16::loadOwn<kHidden>(next, args.transition.data, args.transition.limit, at, t0, rows, bounds);
  fp16::stageScaledTile<kHidden>(stream, args.transition.data, args.transition.limit, t0, rows, args.epsilon, tid,
                                 bounds);
  if (tid < kRows) {
    const int row = args.rows.ofTransition(t0 + min(tid, rows - 1), args.layout.rows, bounds);
    const size_t first = static_cast<size_t>(row) * width * kGateSlots;
    shared.gates[tid] = static_cast<uint32_t>(bounds.index(first, width * kGateSlots, args.gates.limit) * 2);
  }

  // 2. h を kChunk 列ずつ作り、h·W_dᵀ を足し込む。
  const tile::FragmentWeights up = tile::fragmentWeights(w.up, kHidden, at.row);
  const tile::FragmentWeights down = tile::fragmentWeights(w.down, width, at.row);
  const device::Buffer table = device::boundedBuffer(args.gates.data, args.gates.limit);
  SumFragment sum[kRowTiles][kColumns]{};
  for (int first = 0; first < width; first += kChunk) {
    const int unitTile = first / 16 + at.wave;  // 受け持つ、幅の中の列のタイル
    const fp16::Factor<2, kHidden> raise(up, unitTile, 0, bounds, width / 16);
    const SumFragment left(fp16::loadLine(w.upBias, kLog2e, at.column(unitTile), bounds));
    const SumFragment right(fp16::loadLine(w.upBias, 1.0f, width + at.column(unitTile), bounds));
    SumFragment raised[kRowTiles][2];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      raised[m][0] = left;
      raised[m][1] = right;
    }
    tile::barrier();
    fp16::multiplyRows(raised, stream, raise, at);
    // 表の読み込みは、番地を全てそろえてから続けて出す。1 つずつ出して使うと、その度に往復を待つ。
    uint32_t from[kRowTiles];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) from[m] = shared.gates[16 * m + at.row] + 8 * at.part * kGateBytes;
    device::scheduleLoads();
    u32x4 gates[kRowTiles][8];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        gates[m][v] = device::loadWords(table, from[m] + v * kGateBytes, unitTile * 16 * kGateBytes);
      }
    }
    const fp16::Factor<kColumns, kChunk> lower(down, own, first / 16, bounds);
    device::scheduleLoads();
    u32x4 mixed[kRowTiles][1];
#pragma unroll
    for (int m = 0; m < kRowTiles; ++m) {
      const f32x8 a(raised[m][0]), b(raised[m][1]);
      float products[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) products[v] = kRoom * opponentProduct(a[v], b[v], gates[m][v]);
      mixed[m][0] = half::pack8(products);
    }
    fp16::writeOwn(inner, mixed, at, at.wave);
    tile::barrier();
    fp16::multiplyRows(sum, inner, lower, at);
  }

  // 3. z ← ⌊kRoom·z + h·W_dᵀ⌉。
#pragma unroll
  for (int m = 0; m < kRowTiles; ++m) {
#pragma unroll
    for (int j = 0; j < kColumns; ++j) next[m][j] = half::scaleAdd8(next[m][j], kRoom, f32x8(sum[m][j]));
  }
  fp16::storeOwn<kHidden>(args.transition.data, args.transition.limit, next, at, t0, rows, bounds);
  bounds.trap();
}

int groups(int count, int size) { return (count + size - 1) / size; }

}  // namespace

void launchStateProduct(const ProductArgs& args, gpu::Stream stream) {
  gateKernel<<<dim3(groups(args.layout.rows, kGateRows) * (args.width / kChunk)), dim3(kThreads), 0, stream>>>(args);
  productKernel<<<dim3(groups(args.transitions, kRows)), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
