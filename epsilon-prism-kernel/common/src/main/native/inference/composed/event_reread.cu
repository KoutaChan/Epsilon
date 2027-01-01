#include "inference/composed/event_reread.h"

#include "inference/composed/bf16_tiles.h"
#include "inference/composed/key_slot.h"
#include "inference/exponent.h"
#include "inference/feed_forward_tiles.h"
#include "inference/width.h"

namespace prism::composed {
namespace {

using tile::kThreads;
using tile::kWaves;

constexpr int kBlock = 16;  // オンラインの softmax で 1 ブロックにまとめるキーの数
constexpr int kAhead = 2;   // 読み込みを何段先まで発行するか

constexpr int kFixed = 31;  // V3 の局・席・牌

struct alignas(16) RereadShared {
  bf16::MlpShared mlp;           // stream: z1 → z → ⌊N_B(z)⌉、inner: ⌊N_q(z1)⌉ の 128 列 → q2 → o2
  float inverse[kRows];          // 1/rms(z1)
  float partial[kWaves][kRows];  // B のウェーブごとの部分和
  int row[kRows];
  int tile[kRows];        // τ（牌の ID、0 はなし）
  int firstEvent[kRows];  // 行の最初のイベント
  int events[kRows];      // 行のイベントの数
  uint8_t tileRelation[kMaxTiles * kMaxTiles];
};

static_assert(sizeof(RereadShared) <= device::kStaticSharedBytes);

struct BlockSource {
  u32x4 fixed;
  int tiles[kBlock];
};

// 第 2 ブロックは固定キーの末尾 16 バイトを 1 バイトずらして先頭 15 個を取る。
__device__ __forceinline__ uint32_t shiftedWord(const u32x4& bytes, int w) {
  const uint32_t next = w < 3 ? bytes[(w + 1) & 3] : 0u;
  return (bytes[w] >> 8) | (next << 24);
}

__device__ __forceinline__ uint32_t leadingBytes(int n, int w) {
  const int count = n - 4 * w;
  return count >= 4 ? 0xffffffffu : count <= 0 ? 0u : (1u << (8 * count)) - 1u;
}

struct ItemKeys {
  int count;          // キーの数（kFixed + イベントの数）
  int events;         // 行のイベントの数
  int fixedRow;       // 行の局・席・牌の最初のキーがある MEMORY の行
  int eventToken;     // 行の最初のイベントのトークン（MEMORY と関係の属性の行）
  int relationRow;    // 牌の関係の表で τ の行が始まる位置
  bool tau;           // τ があるか
  int codeAt;         // 遷移のコードの先頭
  uint32_t headKey;   // キーの中のヘッドの位置（バイト）
  uint32_t headCode;  // E の行の中のヘッドの位置（バイト）

  // キーのアドレスの材料をコンパイラから隠す。バリューの段の前に呼ぶ。
  __device__ __forceinline__ void conceal() {
    device::recomputeAddress(count);
    device::recomputeAddress(fixedRow);
    device::recomputeAddress(eventToken);
    device::recomputeAddress(headKey);
    device::recomputeAddress(headCode);
  }

  // キー j の MEMORY でのバイト位置（ヘッドの位置を含む）。キーの K と V を合わせた 1 行の範囲を確かめる。
  __device__ __forceinline__ uint32_t keyByte(int j, size_t limit, Bounds& bounds) const {
    const int key = min(j, count - 1);
    const int memoryRow = key < kFixed ? fixedRow + key : eventToken + (key - kFixed);
    return static_cast<uint32_t>(
               bounds.index(static_cast<size_t>(memoryRow) * (2 * kAttention), 2 * kAttention, limit) *
               sizeof(uint16_t)) +
           headKey;
  }

  // 各ブロックで同じ読み込みを先に発行する。イベントがない行は直前のトークンを読み、結果を捨てる。
  __device__ __forceinline__ BlockSource source(int b, const RereadArgs& args, Bounds& bounds) const {
    BlockSource s;
    const int first = kBlock * b;
    s.fixed = loadUnaligned16(args.code.data + bounds.index(static_cast<size_t>(codeAt) + min(first, kFixed - kBlock),
                                                            kBlock, args.code.limit));
#pragma unroll
    for (int k = 0; k < kBlock; ++k) {
      const int event = min(max(first + k - kFixed, 0), events - 1);
      const size_t at = static_cast<size_t>(eventToken + event) * args.columns.width + args.columns.tile;
      s.tiles[k] = args.relation.data[bounds.index(at, 1, args.relation.limit)];
    }
    return s;
  }

  // 固定キーには遷移のコードを置く。イベントは τ とイベントの牌があれば関係の種類に 1 を足す。
  __device__ __forceinline__ u32x4 codes(int b, const BlockSource& s, const uint8_t* table, int keyCodes, int tableSize,
                                         Bounds& bounds) const {
    const int first = kBlock * b;
    const int fixedKeys = min(max(kFixed - first, 0), kBlock);
    const uint32_t mixed = first + kBlock > kFixed ? 0xffffffffu : 0u;
    u32x4 events = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int k = 0; k < kBlock; ++k) {
      const int tile = s.tiles[k];
      const int relation = table[bounds.index(static_cast<size_t>(relationRow + max(tile - 1, 0)), 1, tableSize)];
      const int related = tau && tile > 0 ? 1 : 0;
      events[k >> 2] |= static_cast<uint32_t>(keyCodes + (1 + relation) * related) << (8 * (k & 3));
    }
    u32x4 packed;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t fixed = (s.fixed[w] & ~mixed) | (shiftedWord(s.fixed, w) & mixed);
      const uint32_t keep = leadingBytes(fixedKeys, w);
      packed[w] = (fixed & keep) | (events[w] & ~keep);
    }
    return packed;
  }
};

// ブロックごとに最大値を更新し、それまでの分母と値の和を同じ倍率で縮める。
__device__ __forceinline__ void updateSoftmax(float (&logits)[kBlock], float& maximum, float& total,
                                              float (&value)[2][8]) {
  float blockMaximum = logits[0];
#pragma unroll
  for (int k = 1; k < kBlock; ++k) {
    blockMaximum = fmaxf(blockMaximum, logits[k]);
  }
  const float updated = fmaxf(maximum, blockMaximum);
  const float shrink = device::exponent2(maximum - updated);  // 最初のブロックでは 2^−∞ = 0
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      value[half][d] *= shrink;
    }
  }
  // 分母は、縮める積とブロックの最初の指数の和を 1 回で丸め、残りの指数を順に足す。
#pragma unroll
  for (int k = 0; k < kBlock; ++k) {
    logits[k] = device::exponent2(logits[k] - updated);
    total = k == 0 ? fusedMultiplyAdd(total, shrink, logits[k]) : total + logits[k];
  }
  maximum = updated;
}

// 遷移の各ヘッドを隣り合う lane が受け持つ。16 キー分の K、次に V の順で 2 個先を読む。
__device__ __forceinline__ void attend(const RereadArgs& args, RereadShared& shared, int t0, int rows, int tid,
                                       Bounds& bounds) {
  constexpr int kItems = kHeads * kRows;
  constexpr int kRounds = (kItems + kThreads - 1) / kThreads;
  constexpr int kValueBytes = kAttention * sizeof(uint16_t);  // キーの中の V の位置
  constexpr int kHeadKeyBytes = 16 * sizeof(uint16_t);        // キーの K・V の中のヘッド 1 つ
  constexpr int kHeadCodeBytes = 16 * sizeof(float);          // E の行の中のヘッド 1 つ
  constexpr int kSlots = 4;                                   // リングのスロットの数（同時に使うのは kAhead + 1 個）
  constexpr int kSteps = 2 * kBlock;
  static_assert(kItems % kWave == 0, "a wave either has an item in a round or not");
  static_assert(kAhead < kSlots && kBlock % kSlots == 0, "every block starts at ring slot 0");
  auto& inner = shared.mlp.inner;
  const float logitScale = kLogitScale * kLog2e;  // softmax は exp2 で計算する
  const device::Buffer memory = device::boundedBuffer(args.memory.data, args.memory.limit);
  const device::Buffer codeKey = device::boundedBuffer(args.weights.codeKey.data, args.weights.codeKey.limit);
  const device::Buffer codeValue = device::boundedBuffer(args.weights.codeValue.data, args.weights.codeValue.limit);
  const int fixedTokens = kFixed * args.layout.rows;
  const int tableSize = args.layout.tiles * args.layout.tiles;
#pragma unroll 1
  for (int u = 0; u < kRounds; ++u) {
    const int item = tid + kThreads * u;
    const int i = item / kHeads;
    if (item >= kItems || i >= rows) {
      continue;
    }
    const int h = item % kHeads;
    const int tau = shared.tile[i];
    ItemKeys keys;
    keys.events = shared.events[i];
    keys.count = kFixed + keys.events;
    keys.fixedRow = shared.row[i] * kFixed;
    keys.eventToken = fixedTokens + shared.firstEvent[i];
    keys.relationRow = max(tau - 1, 0) * args.layout.tiles;
    keys.tau = tau > 0;
    keys.codeAt = (t0 + i) * kFixed;
    keys.headKey = h * kHeadKeyBytes;
    keys.headCode = h * kHeadCodeBytes;

    u32x4 query[2];
    query[0] = *reinterpret_cast<const u32x4*>(&inner[i][h * 16]);
    query[1] = *reinterpret_cast<const u32x4*>(&inner[i][h * 16 + 8]);
    float q[2][8];
    unpack8(query[0], q[0]);
    unpack8(query[1], q[1]);

    // ブロック b のキー k について、K と E_k（issueKey）か V と E_v（issueValue）の読み込みをスロットに発行する。
    const auto issueKey = [&](KeySlot& slot, int b, int k, const u32x4& codes) {
      slot.issue(memory, keys.keyByte(kBlock * b + k, args.memory.limit, bounds), 0, codeKey,
                 codeTableRow(codes, k, args.weights.codeKey.limit, bounds) + keys.headCode);
    };
    const auto issueValue = [&](KeySlot& slot, int b, int k, const u32x4& codes) {
      slot.issue(memory, keys.keyByte(kBlock * b + k, args.memory.limit, bounds), kValueBytes, codeValue,
                 codeTableRow(codes, k, args.weights.codeValue.limit, bounds) + keys.headCode);
    };

    KeySlot ring[kSlots];
    u32x4 codes = keys.codes(0, keys.source(0, args, bounds), shared.tileRelation, args.keyCodes, tableSize, bounds);
#pragma unroll
    for (int k = 0; k < kAhead; ++k) {
      issueKey(ring[k], 0, k, codes);
    }
    float maximum = -INFINITY;
    float total = 0.0f;
    float value[2][8]{};
    const int blocks = (keys.count + kBlock - 1) / kBlock;
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
      const BlockSource next = keys.source(b + 1, args, bounds);

      // キーの段: ℓ を求める（行のキーの外は −∞）。
      float logits[kBlock];
#pragma unroll
      for (int k = 0; k < kBlock; ++k) {
        const int ahead = k + kAhead;
        if (ahead < kBlock) {
          issueKey(ring[ahead % kSlots], b, ahead, codes);
        } else {
          issueValue(ring[ahead % kSlots], b, ahead - kBlock, codes);
        }
        device::scheduleLoads();
        // キーの範囲外は −∞ を足し、内積を分岐の外で計算する。
        // d·scale と outside（0 か −∞）の和は 1 回で丸める。
        const KeySlot& slot = ring[k % kSlots];
        const float outside = kBlock * b + k < keys.count ? 0.0f : -INFINITY;
        logits[k] = fusedMultiplyAdd(logitScale, slot.keyDot(query) + slot.codeDot(q), outside);
        device::scheduleLoads();
      }
      updateSoftmax(logits, maximum, total, value);
      const u32x4 nextCodes = keys.codes(b + 1, next, shared.tileRelation, args.keyCodes, tableSize, bounds);
      keys.conceal();
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t word = codes[w];
        device::recomputeAddress(word);
        codes[w] = word;
      }

      // バリューの段: o += 2^(ℓ − M')·(V + E_v)。終わりに次のブロックのキーの読み込みを発行する。
#pragma unroll
      for (int k = 0; k < kBlock; ++k) {
        const int ahead = kBlock + k + kAhead;
        if (ahead < kSteps) {
          issueValue(ring[ahead % kSlots], b, ahead - kBlock, codes);
        } else {
          issueKey(ring[ahead % kSlots], b + 1, ahead - kSteps, nextCodes);
        }
        device::scheduleLoads();
        ring[k % kSlots].accumulate(logits[k], value);
        device::scheduleLoads();
      }
      codes = nextCodes;
    }
    const float inverse = 1.0f / total;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        value[half][d] *= inverse;
      }
    }
    *reinterpret_cast<u32x4*>(&inner[i][h * 16]) = pack8Activation(value[0]);
    *reinterpret_cast<u32x4*>(&inner[i][h * 16 + 8]) = pack8Activation(value[1]);
  }
}

__global__ __launch_bounds__(kThreads) void rereadKernel(RereadArgs args) {
  __shared__ RereadShared shared;
  auto& stream = shared.mlp.stream;
  const auto& weights = args.weights;
  const int tid = threadIdx.x;
  const int t0 = blockIdx.x * kRows;
  const int rows = min(kRows, args.transitions - t0);
  Bounds bounds;
  tile::stageTile<kHidden>(stream, args.transition.data, args.transition.limit, t0, rows, tid, bounds);
  if (tid < rows) {
    const int t = t0 + tid;
    const int row = args.rows.ofTransition(t, args.layout.rows, bounds);
    shared.row[tid] = row;
    shared.tile[tid] = args.category.tile(t, bounds);
    shared.firstEvent[tid] = args.rows.read(row, args.rows.column.firstEvent, bounds);
    shared.events[tid] = args.rows.read(row, args.rows.column.events, bounds);
  }
  for (int e = tid; e < args.layout.tiles * args.layout.tiles; e += kThreads)
    shared.tileRelation[e] = args.tileRelation.data[bounds.index(e, 1, args.tileRelation.limit)];
  tile::barrier();

  bf16::rowInverses(shared.mlp, shared.inverse, args.epsilon, tid);
  tile::barrier();

  bf16::projectQuery(shared.mlp, shared.inverse, weights.queryNorm, weights.query, weights.queryBias, bounds);
  attend(args, shared, t0, rows, tid, bounds);
  tile::barrier();
  bf16::Residual residual;
  bf16::addOutput(shared.mlp, weights.output, weights.outputBias, residual, bounds);
  tile::storeTile<kHidden>(args.transition.data, args.transition.limit, stream, t0, rows, tid, bounds);
  tile::barrier();
  discardValue(stream, shared.partial, args.discard, args.epsilon, t0, rows, bounds);
  bounds.trap();
}

}  // namespace

void launchReread(const RereadArgs& args, gpu::Stream stream) {
  if (args.transitions == 0) return;
  const dim3 grid((args.transitions + kRows - 1) / kRows);
  rereadKernel<<<grid, dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::composed
