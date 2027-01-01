#include "inference/composed/candidate_attention.h"

#include "inference/composed/bf16_tiles.h"
#include "inference/composed/key_slot.h"
#include "inference/exponent.h"
#include "inference/feed_forward_tiles.h"
#include "inference/width.h"

namespace prism::composed {
namespace {

using tile::kThreads;
using tile::kWaves;
constexpr int kAhead = 3;

struct alignas(16) CandidateShared {
  bf16::MlpShared mlp;
  float inverse[kRows];
  float partial[kWaves][kRows];
  int row[kRows];
  int tile[kRows];
};

static_assert(sizeof(CandidateShared) <= device::kStaticSharedBytes);

// 末尾の 16 バイトは前の組と重ねて、遷移のコードの外へ出ないように読む。
template <int F>
__host__ __device__ constexpr int codePieces() {
  static_assert(F >= 16 && F <= kMaxFixed, "the key codes are read as 16-byte pieces");
  return (F + 15) / 16;
}

// コードを 16 バイトずつ読むとき、p 回目に読む先頭のバイト位置。
template <int F>
__host__ __device__ constexpr int codePieceStart(int p) {
  return p < codePieces<F>() - 1 ? 16 * p : F - 16;
}

template <int F>
__device__ __forceinline__ uint32_t codeRow(const u32x4 (&codes)[codePieces<F>()], int j, size_t limit,
                                            Bounds& bounds) {
  const int part = j / 16 < codePieces<F>() - 1 ? j / 16 : codePieces<F>() - 1;
  return codeTableRow(codes[part], j - codePieceStart<F>(part), limit, bounds);
}

// スレッドごとに遷移 1 つの 1 ヘッドを持つ。キーと値をそれぞれ 3 個先まで読み、キーの順に和を取る。
template <int F>
__device__ __forceinline__ void attendPipelined(const CandidateArgs& args, CandidateShared& shared, int t0, int rows,
                                                int tid, Bounds& bounds) {
  constexpr int kItems = kHeads * kRows;
  constexpr int kRounds = (kItems + kThreads - 1) / kThreads;
  constexpr int kKeyBytes = 2 * kAttention * sizeof(uint16_t);  // MEMORY のキー 1 つ（K と V）
  constexpr int kValueBytes = kAttention * sizeof(uint16_t);    // キーの中の V
  constexpr int kHeadKeyBytes = 16 * sizeof(uint16_t);          // キーの K・V の中のヘッド 1 つ
  constexpr int kHeadCodeBytes = 16 * sizeof(float);            // E の行の中のヘッド 1 つ
  constexpr int kSlots = kAhead + 1;
  constexpr int kPieces = codePieces<F>();
  static_assert(kItems % kWave == 0, "a wave either has an item in a round or not");
  auto& inner = shared.mlp.inner;
  const float logitScale = kLogitScale * kLog2e;  // softmax は exp2 で計算する
  const device::Buffer memory = device::boundedBuffer(args.memory.data, args.memory.limit);
  const device::Buffer codeKey = device::boundedBuffer(args.weights.codeKey.data, args.weights.codeKey.limit);
  const device::Buffer codeValue = device::boundedBuffer(args.weights.codeValue.data, args.weights.codeValue.limit);
#pragma unroll 1
  for (int u = 0; u < kRounds; ++u) {
    const int item = tid + kThreads * u;
    const int i = item % kRows;
    if (item >= kItems || i >= rows) {
      continue;
    }
    const int h = item / kRows;
    // 行の F 個のキー（K と V）は 1 つの領域として範囲を確かめ、キーの中のヘッドの位置を足す。
    const size_t keyAt = bounds.index(static_cast<size_t>(shared.row[i]) * F * (2 * kAttention), F * (2 * kAttention),
                                      args.memory.limit);
    const uint32_t rowByte = static_cast<uint32_t>(keyAt * sizeof(uint16_t)) + h * kHeadKeyBytes;
    // キーのコード（アラインしていない 16 バイトの読み込みを kPieces 回。どれもその遷移のフィールドの中）。
    const size_t codeAt = static_cast<size_t>(t0 + i) * F;
    u32x4 codes[kPieces];
#pragma unroll
    for (int p = 0; p < kPieces; ++p) {
      codes[p] = loadUnaligned16(args.code.data + bounds.index(codeAt + codePieceStart<F>(p), 16, args.code.limit));
    }
    const uint32_t tableLane = h * kHeadCodeBytes;  // E の行の中のヘッドの位置
    u32x4 query[2];
    query[0] = *reinterpret_cast<const u32x4*>(&inner[i][h * 16]);
    query[1] = *reinterpret_cast<const u32x4*>(&inner[i][h * 16 + 8]);
    float q[2][8];
    unpack8(query[0], q[0]);
    unpack8(query[1], q[1]);

    // 内積 d と ℓ = d·scale の最大値。指数は d·scale − 最大値を 1 回で丸めて求める（最大値は丸めた ℓ から選ぶ）。
    KeySlot ring[kSlots];
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
      ring[j].issue(memory, rowByte, j * kKeyBytes, codeKey,
                    codeRow<F>(codes, j, args.weights.codeKey.limit, bounds) + tableLane);
    }
    float logits[F];
    float maximum = -INFINITY;
#pragma unroll
    for (int j = 0; j < F; ++j) {
      const int ahead = j + kAhead;
      if (ahead < F) {
        ring[ahead % kSlots].issue(memory, rowByte, ahead * kKeyBytes, codeKey,
                                   codeRow<F>(codes, ahead, args.weights.codeKey.limit, bounds) + tableLane);
      }
      device::scheduleLoads();
      const KeySlot& slot = ring[j % kSlots];
      logits[j] = slot.keyDot(query) + slot.codeDot(q);
      maximum = fmaxf(maximum, roundedMultiply(logitScale, logits[j]));
      device::scheduleLoads();
    }
    float total = 0.0f;
#pragma unroll
    for (int j = 0; j < F; ++j) {
      logits[j] = device::exponent2(fusedMultiplyAdd(logitScale, logits[j], -maximum));
      total += logits[j];
    }
    const float inverse = 1.0f / total;

    // o = Σ_j p_j·(V_j + E_v[c_j])。
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
      ring[j].issue(memory, rowByte, j * kKeyBytes + kValueBytes, codeValue,
                    codeRow<F>(codes, j, args.weights.codeValue.limit, bounds) + tableLane);
    }
    float value[2][8]{};
#pragma unroll
    for (int j = 0; j < F; ++j) {
      const int ahead = j + kAhead;
      if (ahead < F) {
        ring[ahead % kSlots].issue(memory, rowByte, ahead * kKeyBytes + kValueBytes, codeValue,
                                   codeRow<F>(codes, ahead, args.weights.codeValue.limit, bounds) + tableLane);
      }
      device::scheduleLoads();
      ring[j % kSlots].accumulate(logits[j] * inverse, value);
      device::scheduleLoads();
    }
    *reinterpret_cast<u32x4*>(&inner[i][h * 16]) = pack8Activation(value[0]);
    *reinterpret_cast<u32x4*>(&inner[i][h * 16 + 8]) = pack8Activation(value[1]);
  }
}

// 牌 τ の状態を読んで W_E を掛ける。τ がない遷移は 0 を置く。
__device__ __forceinline__ void tileEntry(CandidateShared& shared, const CandidateArgs& args, int tid, Bounds& bounds) {
  const auto layout = args.layout;
  auto& stream = shared.mlp.stream;
  const int wave = tid / kWave;
  const int half = tid % kWave / 16;
  const int column = tid % 16;
  constexpr int kColumns = bf16::kColumns;
  constexpr int kVectors = kHidden / 8;
  constexpr int kPasses = kRows * kVectors / kThreads;
  const int col = (tid % kVectors) * 8;
  u32x4 values[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int r = tile::tileRow<kHidden, kRows>(pass, tid);
    const int tileId = shared.tile[r];
    const size_t token = tileId > 0 ? static_cast<size_t>(1 + layout.seats) * layout.rows +
                                          static_cast<size_t>(layout.tiles) * shared.row[r] + tileId - 1
                                    : 0;
    values[pass] =
        *reinterpret_cast<const u32x4*>(args.state.data + bounds.index(token * kHidden + col, 8, args.state.limit));
  }
  const u32x4 zero = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int r = tile::tileRow<kHidden, kRows>(pass, tid);
    *reinterpret_cast<u32x4*>(&stream[r][col]) = shared.tile[r] > 0 ? values[pass] : zero;
  }
  tile::barrier();

  int output[kColumns];
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
    output[j] = (wave * kColumns + j) * 16 + column;
  }

  f32x8 acc[bf16::kBlocks][kColumns]{};
  bf16::gemmTile<kColumns, kHidden>(acc, stream, args.weights.tileEntry, 0, output, bounds);
  tile::barrier();
#pragma unroll
  for (int j = 0; j < kColumns; ++j) {
#pragma unroll
    for (int m = 0; m < bf16::kBlocks; ++m) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        stream[m * 16 + 2 * v + half][output[j]] = bf16RoundActivation(acc[m][j][v]);
      }
    }
  }

  tile::barrier();
}

// 静的な埋め込みは牌の位置を調べる前に読む。出力は t0 = ⌊静的な埋め込み + ⌊牌の射影⌉⌉ とその 1/rms。
__device__ __forceinline__ void prepare(CandidateShared& shared, const CandidateArgs& args, int t0, int rows, int tid,
                                        Bounds& bounds) {
  constexpr int kParts = kHidden / 32;
  auto& stream = shared.mlp.stream;
  const int normRow = tid >> 2;
  const int normCol = (tid & 3) * (kHidden / 4);
  u32x4 staticPart[kParts];
  {
    const int r = min(normRow, rows - 1);
#pragma unroll
    for (int c = 0; c < kParts; ++c) {
      staticPart[c] = *reinterpret_cast<const u32x4*>(
          args.statics.data +
          bounds.index(static_cast<size_t>(t0 + r) * kHidden + normCol + 8 * c, 8, args.statics.limit));
    }
  }

  if (tid < kRows) {
    const int t = t0 + min(tid, rows - 1);
    shared.row[tid] = args.rows.ofTransition(t, args.layout.rows, bounds);
    shared.tile[tid] = args.category.tile(t, bounds);
  }
  tile::barrier();
  tileEntry(shared, args, tid, bounds);
  if (normRow < kRows) {
    u32x4 part[kParts];
#pragma unroll
    for (int c = 0; c < kParts; ++c) {
      const u32x4 entry = *reinterpret_cast<const u32x4*>(&stream[normRow][normCol + 8 * c]);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float baseLo = bf16Float(static_cast<uint16_t>(staticPart[c][w] & 0xffffu));
        const float baseHi = bf16Float(static_cast<uint16_t>(staticPart[c][w] >> 16));
        const uint16_t lo = bf16RoundActivation(baseLo + bf16Float(static_cast<uint16_t>(entry[w] & 0xffffu)));
        const uint16_t hi = bf16RoundActivation(baseHi + bf16Float(static_cast<uint16_t>(entry[w] >> 16)));
        part[c][w] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
      }
      *reinterpret_cast<u32x4*>(&stream[normRow][normCol + 8 * c]) = part[c];
    }
    const float inverse = bf16::inverseRms(part, args.epsilon);
    if ((tid & 3) == 0) {
      shared.inverse[normRow] = inverse;
    }
  }
  tile::barrier();
}

template <int F>
__global__ __launch_bounds__(kThreads) void candidateKernel(CandidateArgs args) {
  __shared__ CandidateShared shared;
  const int tid = threadIdx.x;
  const int first = blockIdx.x * kRows;
  const int rows = min(kRows, args.transitions - first);
  Bounds bounds;
  const auto& weights = args.weights;
  prepare(shared, args, first, rows, tid, bounds);
  bf16::projectQuery(shared.mlp, shared.inverse, weights.queryNorm, weights.query, weights.queryBias, bounds);
  attendPipelined<F>(args, shared, first, rows, tid, bounds);
  tile::barrier();
  bf16::mlpStage(shared.mlp, weights.mlp, args.ffn, args.epsilon, bounds);
  tile::storeTile<kHidden>(args.transition.data, args.transition.limit, shared.mlp.stream, first, rows, tid, bounds);
  // V2 はここで B を書く。V3 は z1 を 2 段目に渡す。
  if constexpr (F == 39) {
    tile::barrier();
    discardValue(shared.mlp.stream, shared.partial, args.discard, args.epsilon, first, rows, bounds);
  }
  bounds.trap();
}

}  // namespace

void launchCandidate(const CandidateArgs& args, gpu::Stream stream) {
  if (args.transitions == 0) return;
  const dim3 grid((args.transitions + kRows - 1) / kRows);
  if (args.layout.fixed() == 39)
    candidateKernel<39><<<grid, dim3(kThreads), 0, stream>>>(args);
  else
    candidateKernel<31><<<grid, dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::composed
