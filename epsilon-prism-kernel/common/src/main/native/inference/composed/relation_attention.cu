// 1 ワークグループが 1 行のヘッドの対を受け持つ。キーのタイルを先頭から読み、softmax と値の積を同時に更新する。
#include "inference/composed/relation_attention.h"

#include <utility>

#include "backend/attention_tile.h"
#include "inference/composed/attention_code.h"
#include "inference/composed/token_embedding.h"
#include "inference/exponent.h"
#include "inference/width.h"

namespace prism::composed {
namespace {

constexpr int kPairWidth = 2 * kHeadWidth;     // ヘッドの対の q・k の列の数
constexpr int kBiasChunks = kBiasEntries / 2;  // バイアスの表の 16 バイトのチャンクの数
static_assert(kBiasEntries % 2 == 0, "the bias table is copied 16 bytes at a time");
static_assert(sizeof(float2) == kEntryBytes, "a code field holds the byte offset of a two-head bias entry");

constexpr int kQkvThreads = 256;                    // qkvFragmentKernel のワークグループのスレッド数
constexpr int kFragmentBytes = 512;                 // フラグメント 1 つ（K の下の 8 要素が 16 行、上の 8 要素が 16 行）
constexpr int kStepBytes = 2 * 3 * kFragmentBytes;  // 1 ステップ（2 ヘッド × q・k・v）

template <bool kPairedBlocks>
struct FixedQueries {};

template <>
struct FixedQueries<true> {
  uint16_t fixedQuery[kMaxFixed][kPairWidth];
};

// K は 8 列ずつ行番号で入れ替える。V は転置し、次元 d は行 2(d % 8) + d / 8、
// タイル内のキー 2v + half は列 v + 8·half に置く。行の余白でバンクの衝突を避ける。
template <int kTokens, bool kPairedBlocks>
struct alignas(16) AttentionShared : FixedQueries<kPairedBlocks> {
  static constexpr int kValueStride = kTokens + 8;
  uint16_t k[kTokens][kPairWidth];
  uint16_t valueT[kPairWidth][kValueStride];
  float2 bias[kBiasEntries];  // 2 ヘッドのバイアスの表（×log2e）
};

__device__ __forceinline__ int swizzled(int token, int column) {
  return 8 * ((column >> 3) ^ ((token >> 1) & 3)) + (column & 7);
}

// q・k の行 token のうち、ヘッド head の 16 次元（タイル積和のフラグメント）。
__device__ __forceinline__ bf16x16 headFragment(const uint16_t (*m)[kPairWidth], int token, int head) {
  const int s = (token >> 1) & 3;
  const u32x4 lo = *reinterpret_cast<const u32x4*>(&m[token][8 * ((2 * head) ^ s)]);
  const u32x4 hi = *reinterpret_cast<const u32x4*>(&m[token][8 * ((2 * head + 1) ^ s)]);
  return device::joinWords(lo, hi);
}

template <int kValueStride>
__device__ __forceinline__ const uint16_t* valueRow(const uint16_t (*valueT)[kValueStride], int head, int block,
                                                    int column) {
  return &valueT[kHeadWidth * head + column][16 * block];
}

// 同じトークンを持つウェーブの前後半をつなぐ。
__device__ __forceinline__ bf16x16 joinHalves(u32x4 own) {
  u32x4 first;
  u32x4 second;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    first[w] = device::lowerHalfWord(own[w]);
    second[w] = device::upperHalfWord(own[w]);
  }
  return device::joinWords(first, second);
}

__device__ __forceinline__ f32x4 biasChunk(const AttentionArgs& args, Bounds& bounds, int pair, int e) {
  const size_t at = bounds.index((static_cast<size_t>(pair) * kBiasEntries + 2 * e) * 2, 4, args.bias.limit);
  return *reinterpret_cast<const f32x4*>(args.bias.data + at);
}

// 関係の区分を 0・1、2・3、4・5、6 の順に足す。
__device__ __forceinline__ float2 pairBias(const float2 (&bias)[kBiasEntries], uint32_t code) {
  const float2 b01 = bias[pairTableOffset(code, 0) / kEntryBytes];
  const float2 b23 = bias[kPairEntries + pairTableOffset(code, 1) / kEntryBytes];
  const float2 b45 = bias[2 * kPairEntries + pairTableOffset(code, 2) / kEntryBytes];
  const float2 b6 = bias[3 * kPairEntries + lastTableOffset(code) / kEntryBytes];
  return make_float2(((b01.x + b23.x) + b45.x) + b6.x, ((b01.y + b23.y) + b45.y) + b6.y);
}

struct HeadState {
  float running = -INFINITY;
  float total = 0.0f;
  f32x8 out{};
};

// キー 16 個ごとに最大値を更新し、前の和の原点を移す。分母は偶数・奇数のキーを最後に合わせる。
__device__ __forceinline__ void attendBlock(HeadState& s, const float (&logit)[8], const uint16_t* value) {
  float block = logit[0];
#pragma unroll
  for (int v = 1; v < 8; ++v) {
    block = fmaxf(block, logit[v]);
  }
  block = fmaxf(block, swapHalves(block));
  const float origin = fmaxf(s.running, block);
  const float alpha = device::exponent2(s.running - origin);
  s.running = origin;
  float e[8];
  e[0] = device::exponent2(logit[0] - origin);
  float sum = e[0];
#pragma unroll
  for (int v = 1; v < 8; ++v) {
    e[v] = device::exponent2(logit[v] - origin);
    sum += e[v];
  }
  s.total = fusedMultiplyAdd(s.total, alpha, sum);
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    s.out[v] *= alpha;
  }

  s.out = attention_tile::accumulate(value, e, s.out);
}

template <class Shared>
__device__ __forceinline__ void attendKeys(HeadState (&state)[2], const bf16x16 (&query)[2], const Shared& shared,
                                           const AttentionArgs& args, Bounds& bounds, int row, int qt, int blocks,
                                           int lane) {
  const int column = lane % 16;
  constexpr float scale = kLogitScale * kLog2e;
  const size_t codes = codeIndex(row, qt, 0) + static_cast<size_t>(lane) * 8;
  u32x4 nextCodes[2];
  {
    const size_t at = bounds.index(codes, 8, args.codes.limit);
    nextCodes[0] = *reinterpret_cast<const u32x4*>(args.codes.data + at);
    nextCodes[1] = *reinterpret_cast<const u32x4*>(args.codes.data + at + 4);
  }
  for (int kt = 0; kt < blocks; ++kt) {
    const u32x4 code0 = nextCodes[0];
    const u32x4 code1 = nextCodes[1];
    if (kt + 1 < blocks) {
      const size_t at = bounds.index(codes + static_cast<size_t>(kt + 1) * kCodeWords, 8, args.codes.limit);
      nextCodes[0] = *reinterpret_cast<const u32x4*>(args.codes.data + at);
      nextCodes[1] = *reinterpret_cast<const u32x4*>(args.codes.data + at + 4);
    }
    f32x8 score[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      score[h] = attention_tile::score(shared.k, 16 * kt, h, query[h]);
    }
    float logit[2][8];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint32_t code = v < 4 ? code0[v] : code1[v - 4];
      const float2 bias = pairBias(shared.bias, code);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        logit[h][v] = fusedMultiplyAdd(score[h][v], scale, h == 0 ? bias.x : bias.y);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      attendBlock(state[h], logit[h], valueRow(shared.valueT, h, kt, column));
    }
  }
}

__device__ __forceinline__ void storeHead(const HeadState& s, bool inside, size_t at, const AttentionArgs& args,
                                          Bounds& bounds) {
  const float inverse = 1.0f / (s.total + swapHalves(s.total));
  float values[8];
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    values[v] = s.out[v] * inverse;
  }
  const u32x4 words = pack8Activation(values);
  if (inside) {
    *reinterpret_cast<u32x4*>(args.o.data + bounds.index(at, 8, args.o.limit)) = words;
  }
}

// 層 0 はヘッド 2 本の q・k・v の連続する 192 バイトを読む。
template <class Shared>
__device__ __forceinline__ void loadFolded(Shared& shared, bf16x16 (&query)[2], const AttentionArgs& args,
                                           Bounds& bounds, int row, int firstEvent, int tokens, int pair, int m,
                                           int lane) {
  constexpr int kWidth = 3 * kAttention;
  const int column = lane & 15;
  const int half = lane >> 4;
  const int key = 16 * m + column;
  const int token = min(key, tokens - 1);
  const int index = args.layout.index(row, firstEvent, token);
  const auto qkv = args.input;
  const size_t base =
      bounds.index(static_cast<size_t>(index) * kWidth + foldColumn(kPairWidth * pair), 3 * kPairWidth, qkv.limit);
  u32x4 part[3][2];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int at =
          foldColumn(j * kAttention + kPairWidth * pair + kHeadWidth * h + 8 * half) - foldColumn(kPairWidth * pair);
      part[j][h] = *reinterpret_cast<const u32x4*>(qkv.data + base + at);
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    query[h] = joinHalves(part[0][h]);
    *reinterpret_cast<u32x4*>(&shared.k[key][8 * ((2 * h + half) ^ ((key >> 1) & 3))]) = part[1][h];
  }
  // キー 16m + 2v + half' は V^T の列 16m + v + 8·half' に、次元 d = 8·half + i は行 r(d) = 2i + half に置く。
  const int value = 16 * m + (column >> 1) + 8 * (column & 1);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t word = part[2][h][i / 2];
      shared.valueT[kHeadWidth * h + 2 * i + half][value] = static_cast<uint16_t>(i % 2 == 0 ? word : word >> 16);
    }
  }
}

// 層 2 のイベントは層 0 の MLP が作った K・V を読む。
template <class Shared>
__device__ __forceinline__ void loadEventKeys(Shared& shared, const AttentionArgs& args, Bounds& bounds, int firstEvent,
                                              int fixed, int tokens, int pair, int m, int lane) {
  const int column = lane & 15;
  const int half = lane >> 4;
  const int key = 16 * m + column;
  if (key < fixed) {
    return;
  }
  const int event = firstEvent + min(key, tokens - 1) - fixed;
  const size_t base = bounds.index(static_cast<size_t>(event) * (2 * kAttention) + kPairWidth * pair,
                                   kAttention + kPairWidth, args.eventKeyValue.limit);
  u32x4 part[2][2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int offset = j * kAttention + kHeadWidth * h + 8 * half;
      part[j][h] = *reinterpret_cast<const u32x4*>(args.eventKeyValue.data + base + offset);
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    *reinterpret_cast<u32x4*>(&shared.k[key][8 * ((2 * h + half) ^ ((key >> 1) & 3))]) = part[0][h];
  }
  // キー 16m + 2v + half' は V^T の列 16m + v + 8·half' に、次元 d = 8·half + i は行 r(d) = 2i + half に置く。
  const int value = 16 * m + (column >> 1) + 8 * (column & 1);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t word = part[1][h][i / 2];
      shared.valueT[kHeadWidth * h + 2 * i + half][value] = static_cast<uint16_t>(i % 2 == 0 ? word : word >> 16);
    }
  }
}

struct Row {
  int number;
  int firstEvent;
  int fixed;
  int tokens;
  int blocks;
  int pair;
};

// 1 ウェーブの担当は、短い行と層 2 では 1 タイルの両ヘッド、層 1 の長い行では 2 タイルの片方のヘッド。
// 先頭の Queries タイルだけが q を持つ。
template <int Blocks, int Queries, bool Paired, class Shared>
__device__ __forceinline__ void projectTiles(Shared& shared, bf16x16 (&query)[2], const AttentionArgs& args,
                                             Bounds& bounds, device::Buffer weights, const Row& row, int tokens,
                                             int first, int lane) {
  const int column = lane & 15;
  const int half = lane >> 4;
  const auto inputs = device::boundedBuffer(args.input.data, args.input.limit);
  uint32_t inputRow[Blocks];
  uint32_t touched[Blocks][3];
#pragma unroll
  for (int b = 0; b < Blocks; ++b) {
    const int token = min(16 * (first + b) + column, tokens - 1);
    const size_t source = args.layout.index(row.number, row.firstEvent, token);
    inputRow[b] = static_cast<uint32_t>(bounds.index(source * kHidden, kHidden, args.input.limit)) * sizeof(uint16_t);
    // 入力の後ろ 3 本のキャッシュラインを射影より前に読む。
#pragma unroll
    for (int t = 0; t < 3; ++t) touched[b][t] = device::loadWord(inputs, inputRow[b], 128 * (t + 1));
  }
#pragma unroll
  for (int head = 0; head < (Paired ? 1 : 2); ++head) {
    const int h = Paired ? device::firstLane(threadIdx.x / kWave) % 2 : head;
    f32x8 acc[Blocks][3];
    attention_tile::project<Blocks, Queries>(acc, weights, h, inputs, inputRow);
    const int base = kPairWidth * row.pair + kHeadWidth * h;
    if constexpr (Queries > 0) {
      const size_t at = bounds.index(static_cast<size_t>(base + 8 * half), 8, args.qkvBias.limit);
      const f32x8 bias = *reinterpret_cast<const f32x8*>(args.qkvBias.data + at);
#pragma unroll
      for (int b = 0; b < Queries; ++b) {
        float values[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          values[v] = acc[b][0][v] + bias[v];
        }
        const u32x4 rounded = pack8Activation(values);
        if constexpr (!Paired) {
          static_assert(Queries == 1);
          query[h] = joinHalves(rounded);
        } else {
          const int t = 16 * (first + b) + column;
          *reinterpret_cast<u32x4*>(&shared.fixedQuery[t][8 * ((2 * h + half) ^ ((t >> 1) & 3))]) = rounded;
        }
      }
    }
    {
      const float bias = args.qkvBias.data[bounds.index(kAttention + base + column, 1, args.qkvBias.limit)];
#pragma unroll
      for (int b = 0; b < Blocks; ++b) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const int key = 16 * (first + b) + 2 * v + half;
          shared.k[key][swizzled(key, kHeadWidth * h + column)] = bf16RoundActivation(acc[b][1][v] + bias);
        }
      }
    }
    {
      const float bias = args.qkvBias.data[bounds.index(2 * kAttention + base + column, 1, args.qkvBias.limit)];
      const int dimension = 2 * (column & 7) + (column >> 3);
#pragma unroll
      for (int b = 0; b < Blocks; ++b) {
        float values[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          values[v] = acc[b][2][v] + bias;
        }
        *reinterpret_cast<u32x4*>(&shared.valueT[kHeadWidth * h + dimension][16 * (first + b) + 8 * half]) =
            pack8Activation(values);
      }
    }

    if constexpr (!Paired) device::scheduleLoads();
  }
#pragma unroll
  for (int b = 0; b < Blocks; ++b) {
    device::keepPrefetched(touched[b][0], touched[b][1], touched[b][2]);
  }
}

// 5 タイル以上の行では、末尾の単独タイルは必ずイベントだけを持つ。
template <class Shared>
__device__ __forceinline__ void projectPairs(Shared& shared, bf16x16 (&query)[2], const AttentionArgs& args,
                                             Bounds& bounds, device::Buffer weights, const Row& row, int wave,
                                             int lane) {
  const int first = 2 * (device::firstLane(wave) / 2);
  if (first >= row.blocks) return;
  if (first + 1 == row.blocks) {
    projectTiles<1, 0, true>(shared, query, args, bounds, weights, row, row.tokens, first, lane);
  } else if (row.fixed > 16 * (first + 1)) {
    projectTiles<2, 2, true>(shared, query, args, bounds, weights, row, row.tokens, first, lane);
  } else if (row.fixed > 16 * first) {
    projectTiles<2, 1, true>(shared, query, args, bounds, weights, row, row.tokens, first, lane);
  } else {
    projectTiles<2, 0, true>(shared, query, args, bounds, weights, row, row.tokens, first, lane);
  }
}

template <int Threads, class Shared>
__device__ __forceinline__ void loadBias(Shared& shared, const AttentionArgs& args, int pair, Bounds& bounds) {
  static_assert(Threads <= kBiasChunks);
  constexpr int kBiasCopies = (kBiasChunks + Threads - 1) / Threads;
  const int tid = threadIdx.x;
  int at[kBiasCopies];
  f32x4 chunk[kBiasCopies];
#pragma unroll
  for (int c = 0; c < kBiasCopies; ++c) {
    at[c] = tid + c * Threads < kBiasChunks ? tid + c * Threads : tid;
    chunk[c] = biasChunk(args, bounds, pair, at[c]);
  }
#pragma unroll
  for (int c = 0; c < kBiasCopies; ++c) {
    reinterpret_cast<f32x4*>(shared.bias)[at[c]] = chunk[c];
  }
}

template <Attention Mode, int Waves>
__global__ __launch_bounds__(kWave* Waves) void attentionKernel(AttentionArgs args, int start) {
  constexpr int kTokens = kTokenTile * Waves;
  constexpr bool kPaired = Mode == Attention::kProjectEvents && Waves > attentionWaves(0);
  using Shared = AttentionShared<kTokens, kPaired>;
  static_assert(sizeof(Shared) <= device::kStaticSharedBytes);
  __shared__ Shared shared;
  Bounds bounds;
  const int pair = blockIdx.x;
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int index = args.rowOrder.data[bounds.index(static_cast<size_t>(start) + blockIdx.y, 1, args.rowOrder.limit)];
  const int firstEvent = args.rows.read(index, args.rows.column.firstEvent, bounds);
  const int fixed = args.layout.fixed();
  const int tokens = fixed + args.rows.read(index, args.rows.column.events, bounds);
  (void)bounds.index(tokens, 0, kTokens);
  const int blocks = (tokens + 15) / 16;
  loadBias<kWave * Waves>(shared, args, pair, bounds);
  bf16x16 query[2];
  if constexpr (Mode == Attention::kFolded) {
    if (wave < blocks) loadFolded(shared, query, args, bounds, index, firstEvent, tokens, pair, wave, lane);
  } else {
    constexpr int kPairElements = (kHidden / 16) * kStepBytes / sizeof(uint16_t);
    const size_t at = bounds.index(static_cast<size_t>(pair) * kPairElements, kPairElements, args.qkv.limit);
    const auto weights = device::boundedBuffer(args.qkv.data + at, kPairElements);
    const Row row{index, firstEvent, fixed, tokens, blocks, pair};
    if constexpr (kPaired) {
      projectPairs(shared, query, args, bounds, weights, row, wave, lane);
    } else {
      const int projected = Mode == Attention::kCopyEvents ? fixed : tokens;
      if (16 * wave < fixed) {
        projectTiles<1, 1, false>(shared, query, args, bounds, weights, row, projected, wave, lane);
      } else if (16 * wave < projected) {
        projectTiles<1, 0, false>(shared, query, args, bounds, weights, row, projected, wave, lane);
      }
      if constexpr (Mode == Attention::kCopyEvents) {
        if (wave < blocks && 16 * (wave + 1) > fixed && tokens > fixed) {
          // 混在タイルでは別の lane が射影の端数を書き終えてから、同じ場所をイベントで上書きする。
          if (16 * wave < fixed) waveSync();
          loadEventKeys(shared, args, bounds, firstEvent, fixed, tokens, pair, wave, lane);
        }
      }
    }
  }
  device::sharedBarrier();

  const int queries = Mode == Attention::kFolded ? tokens : fixed;
  if (16 * wave < queries) {
    const int position = 16 * wave + lane % 16;
    if constexpr (kPaired) {
      query[0] = headFragment(shared.fixedQuery, position, 0);
      query[1] = headFragment(shared.fixedQuery, position, 1);
    }
    HeadState state[2];
    attendKeys(state, query, shared, args, bounds, index, wave, blocks, lane);
    const size_t at = static_cast<size_t>(args.layout.index(index, firstEvent, position)) * kAttention +
                      kPairWidth * pair + 8 * (lane / 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) storeHead(state[h], position < queries, at + kHeadWidth * h, args, bounds);
  }
  bounds.trap();
}

// W_qkv をヘッドの対と K のステップの順に置く。q は積の左に来るので列の偶奇を並べ替える。
__global__ __launch_bounds__(kQkvThreads) void qkvFragmentKernel(QkvFragmentArgs args) {
  constexpr int kChunks = (kHidden / 16) * kStepBytes / 16;  // ヘッドの対 1 つ分のコピーに含まれる 16 バイトの数
  const int pair = blockIdx.x;
  Bounds bounds;

  for (int c = threadIdx.x; c < kChunks; c += kQkvThreads) {
    // c = (((k·2 + h)·3 + j)·2 + upper)·16 + r（upper は K 方向の上の 8 要素なら 1）。
    const int r = c % 16;
    const int upper = (c / 16) % 2;
    const int j = (c / 32) % 3;
    const int h = (c / 96) % 2;
    const int k = c / 192;
    const int base = kPairWidth * pair + kHeadWidth * h;
    const int unit = j == 0 ? base + (r >> 1) + 8 * (r & 1) : j * kAttention + base + r;
    const size_t from = bounds.index(static_cast<size_t>(unit) * kHidden + 16 * k + 8 * upper, 8, args.qkv.limit);
    const size_t to = bounds.index((static_cast<size_t>(pair) * kChunks + c) * 8, 8, args.fragments.limit);
    *reinterpret_cast<u32x4*>(args.fragments.data + to) = *reinterpret_cast<const u32x4*>(args.qkv.data + from);
  }
  bounds.trap();
}

template <Attention Mode, int Group>
void launchGroup(const AttentionArgs& args, const int* starts, gpu::Stream stream) {
  constexpr int waves = attentionWaves(Group);
  const int count = starts[Group + 1] - starts[Group];
  if (!count) return;
  // x をヘッドの対にして、同じ行を続けて起動する。
  attentionKernel<Mode, waves><<<dim3(kHeads / 2, count), dim3(kWave * waves), 0, stream>>>(args, starts[Group]);
  PRISM_GPU(gpu::lastError());
}

template <Attention Mode, int... Groups>
void launchGroups(const AttentionArgs& args, const int* starts, gpu::Stream stream,
                  std::integer_sequence<int, Groups...>) {
  (launchGroup<Mode, Groups>(args, starts, stream), ...);
}

}  // namespace

void launchAttention(Attention mode, const AttentionArgs& args, const int (&starts)[kAttentionGroups + 1],
                     gpu::Stream stream) {
  constexpr auto groups = std::make_integer_sequence<int, kAttentionGroups>{};
  switch (mode) {
    case Attention::kFolded:
      launchGroups<Attention::kFolded>(args, starts, stream, groups);
      break;
    case Attention::kProjectEvents:
      launchGroups<Attention::kProjectEvents>(args, starts, stream, groups);
      break;
    case Attention::kCopyEvents:
      launchGroups<Attention::kCopyEvents>(args, starts, stream, groups);
      break;
  }
}

void launchQkvFragments(const QkvFragmentArgs& args, gpu::Stream stream) {
  qkvFragmentKernel<<<dim3(kHeads / 2), dim3(kQkvThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::composed
