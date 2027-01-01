#include "inference/transition/fixed_attention.h"

#include <cstddef>
#include <utility>

#include "backend/lane_transpose.h"
#include "inference/exponent.h"
#include "inference/half_precision.h"
#include "inference/relation_terms.h"
#include "inference/width.h"

namespace prism::PRISM_RULE::transition {
namespace {

constexpr int kQueryTiles = kBiasColumns / kMatrixTile;
static_assert(kMatrixTile == kKeyTile && 2 * kQueryTiles <= 8, "the tiles cover the tables");

// ρ の最後の区分は、牌のクエリと席のキーの対では、kTileToSeat から安全度の順に並ぶ。
constexpr int kSafetySegment = kRelationSegments - 1;
constexpr int kTileToSeat = 7;

// 行によらない属性だけを持つトークン。
__device__ __forceinline__ RelationToken plainToken(int type, int owner, int tile) {
  return RelationToken{
      static_cast<uint32_t>(tile) | static_cast<uint32_t>(owner) << 8 | static_cast<uint32_t>(type) << 16, 0u, 0u};
}

// 位置 position の局・席・牌。席の最後の打牌の番号は 1。
__device__ __forceinline__ RelationToken fixedToken(int position) {
  if (position >= kFirstTile) return plainToken(2, 0, position - kFirstTile + 1);
  RelationToken token = plainToken(position == 0 ? 0 : 1, position, 0);
  token.b = position == 0 ? 0u : 1u << 8;
  return token;
}

// 番号 number のイベント。factor は、持ち主・立直との前後・時間の段の組。
__device__ __forceinline__ RelationToken eventToken(int factor, int number) {
  RelationToken token = plainToken(kEventType, factor % kOwners, 0);
  token.a |= static_cast<uint32_t>(factor / kOwners % kPhases) << 18 | static_cast<uint32_t>(factor / kOwners / kPhases)
                                                                           << 20;
  token.b = static_cast<uint32_t>(number);
  return token;
}

constexpr int kTableThreads = 256;

// ワークグループは 1 つのヘッドの表を作る。
__global__ PRISM_BLOCK_BOUNDS(kTableThreads, 1) void headTableKernel(HeadTableArgs args) {
  __shared__ float rho[kRelationSegments * kRelationEntries];
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  Bounds bounds;
  for (int e = tid; e < kRelationSegments * kRelationEntries; e += kTableThreads) {
    rho[e] = args.rho.data[bounds.index(static_cast<size_t>(e) * args.heads + head, 1, args.rho.limit)];
  }
  __syncthreads();
  const auto sum = [&](const RelationToken& query, const RelationToken& key, int relation, bool safety) {
    int segments[kRelationSegments];
    relationSegments<BlockKind::FIXED, BlockKind::MIXED>(query, key, relation, kSeats, segments);
    float value = 0.0f;
#pragma unroll
    for (int s = 0; s < kRelationSegments; ++s) {
      if (safety || s != kSafetySegment) value += rho[kRelationEntries * s + segments[s]];
    }
    return value;
  };
  // 牌の無いイベントと、牌の関係の無い牌のキーの差。
  const auto eventTerm = [&](int factor) {
    const RelationToken tile = plainToken(2, 0, 0);
    return sum(tile, eventToken(factor, 1), 0, true) - sum(tile, tile, 0, true);
  };

  HeadTables& tables = args.tables.data[bounds.index(head, 1, args.tables.limit)];
  for (int e = tid; e < kBiasRows * kBiasColumns; e += kTableThreads) {
    const int row = e / kBiasColumns;
    const int column = e % kBiasColumns;
    float value = 0.0f;
    if (column < kFixed) {
      const RelationToken query = fixedToken(column);
      if (row < kFirstTile) {
        value = sum(query, fixedToken(row), 0, column < kFirstTile || row < 2);
      } else if (column == 0) {
        value = row == kNowTileRow    ? sum(query, plainToken(2, 0, 0), 0, true)
                : row == kNowEventRow ? sum(query, eventToken(0, 1), 0, true) - eventTerm(0)
                                      : 0.0f;
      } else if (column < kFirstTile) {
        if (row < kSeatEventRow) {
          RelationToken tile = plainToken(2, 0, 0);
          tile.c = 0x010101u * static_cast<uint32_t>(row - kFirstTile);
          value = sum(query, tile, 0, true);
        } else if (row < kSeatEventRow + kOwners * (1 + kPhases)) {
          const int kind = row - kSeatEventRow;
          const bool after = kind >= kOwners;
          const int factor = after ? kind - kOwners : kind;
          value = sum(query, eventToken(factor, after ? 2 : 1), 0, true) - eventTerm(factor);
        }
      } else {
        const int tile = row < kNoTileRow ? row - kFirstTile + 1 : 0;
        const size_t pair = static_cast<size_t>(column - kFirstTile) * kTiles + max(tile - 1, 0);
        const int relation = args.tileRelation.data[bounds.index(pair, 1, args.tileRelation.limit)];
        value = sum(query, plainToken(2, 0, tile), relation, true);
      }
    }
    tables.bias[row][column] = value / args.scale;
  }
  for (int e = tid; e <= kSafeties; e += kTableThreads) {
    tables.safety[e] = e < kSafeties ? rho[kRelationEntries * kSafetySegment + kTileToSeat + e] / args.scale : 0.0f;
  }
  if (tid <= kNoFactor) {
    // 割る数は、局・席・牌の係数が FP16 の正規化数に収まる 2^12 まで。越えた係数は 1 にする。
    float highest = 0.0f;
    for (int e = 0; e < kUnitFactor; ++e) highest = fmaxf(highest, eventTerm(e) * kLog2e);
    const float exponent = (tid < kUnitFactor ? eventTerm(tid) * kLog2e : 0.0f) - fminf(ceilf(highest), 12.0f);
    tables.factor[tid] = half::twice(tid < kNoFactor ? exp2f(fminf(exponent, 0.0f)) : 0.0f);
  }
  bounds.trap();
}

constexpr int kNoteThreads = 2 * kWave;

struct NoteShared {
  RelationToken token[kMaxRowTokens];
  int position[kTiles + 1];  // 牌の番号から、その牌のトークンの位置
};

// ワークグループは 1 行の印を作る。
__global__ PRISM_BLOCK_BOUNDS(kNoteThreads, 1) void keyNoteKernel(KeyNoteArgs args) {
  __shared__ NoteShared shared;
  const TokenLayout layout = args.layout;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  Bounds bounds;
  const int firstEvent = args.rows.read(row, args.rows.column.firstEvent, bounds);
  const int events = args.rows.read(row, args.rows.column.events, bounds);
  const int tokens = min(kFixed + max(events, 0), kMaxRowTokens);
  (void)bounds.index(static_cast<size_t>(kFixed + events), 0, kMaxRowTokens);
  const int width = args.columns.width;
  const int now = args.relation.data[bounds.index(
      static_cast<size_t>(layout.index(row, firstEvent, 0)) * width + args.columns.event, 1, args.relation.limit)];
  for (int p = tid; p < tokens; p += kNoteThreads) {
    const size_t at = static_cast<size_t>(layout.index(row, firstEvent, p)) * width;
    uint8_t attributes[kMaxAttributes];
#pragma unroll
    for (int c = 0; c < kMaxAttributes; ++c) {
      attributes[c] = c < width ? args.relation.data[bounds.index(at + c, 1, args.relation.limit)] : 0;
    }
    RelationToken token = relationToken(layout.type(p), attributes, now, args.columns);
#if PRISM_CHECKED
    checkRelationTile(token, kTiles, bounds);
#endif
    (void)bounds.index(token.owner(), 1, kOwners);
    // 局・席・牌は、表を作った時の属性を持つ。
    const bool named =
        p >= kFixed || ((token.tile() > 0) == (p >= kFirstTile) && token.owner() == (p < kFirstTile ? p : 0));
    (void)bounds.index(named ? 0 : 1, 1, 1);
    shared.token[p] = token;
    if (p >= kFirstTile && p < kFixed) shared.position[token.tile()] = p;
  }
  __syncthreads();

  RowNotes& notes = args.notes.data[bounds.index(row, 1, args.notes.limit)];
  const int tiles = (tokens + kKeyTile - 1) / kKeyTile;
  if (tid == 0) notes.tiles = tiles;
  for (int i = tid; i < static_cast<int>(sizeof(notes.safety)); i += kNoteThreads) {
    const int lane = i / 8;
    const int query = kMatrixTile * (i % 8 / 2) + fragmentColumnOfLane(lane);
    const int seat = 2 * (i % 2 + 1) + fragmentParityOfLane(lane);
    const bool present = query >= kFirstTile && query < kFixed && seat <= kSeats;
    notes.safety[lane][i % 8] = static_cast<uint8_t>(present ? shared.token[query].safetyFrom(seat) : kSafeties);
  }
  for (int k = tid; k < tiles * kKeyTile; k += kNoteThreads) {
    // 行の外のキーは、項が 0 の局のキーにする。
    const int p = k < tokens ? k : 0;
    const bool event = p >= kFixed;
    const RelationToken key = shared.token[p];
    const int phase = key.phase();
    KeyTileNotes& tile = notes.keys[k / kKeyTile];
    const int place = (k % kKeyTile >> 1) + kKeyTile / 2 * (k & 1);
#pragma unroll
    for (int kind = 0; kind < kKinds; ++kind) {
      int biasRow = p;
      if (p >= kFirstTile && kind == 0) {
        biasRow = event ? kNowEventRow : kNowTileRow;
      } else if (p >= kFirstTile && kind > kSeats) {
        biasRow = key.tile() > 0 ? shared.position[key.tile()] : kNoTileRow;
      } else if (event) {
        const int last = shared.token[kind].lastDiscard();
        const bool after = last > 0 && key.event() > last;
        biasRow = kSeatEventRow + key.owner() + (after ? kOwners * (1 + phase) : 0);
      } else if (p >= kFirstTile) {
        biasRow = kFirstTile + key.safetyFrom(kind);
      }
      tile.row[kind][place] = static_cast<uint16_t>(biasRow * sizeof(float[kBiasColumns]));
    }
    tile.factor[place] = static_cast<uint16_t>(k >= tokens ? kNoFactor
                                               : event     ? key.owner() + kOwners * (phase + kPhases * key.ageStep())
                                                           : kUnitFactor);
    tile.source[k % kKeyTile] = static_cast<uint32_t>(
        event ? args.eventRows.data[bounds.index(static_cast<size_t>(firstEvent) + p - kFixed, 1, args.eventRows.limit)]
              : args.firstFixed + row * kFixed + p);
  }
  bounds.trap();
}

// 続きの 16 キーの 16 成分を、成分ごとの行に入れ替えた写し。行は続きの 8 キーの塊 2 つで、塊 part の位置は、row(成分) と 16·part の xor。16
// バイトずつの読み書きは 8 lane ごとに進むので、書く時に並ぶ続きの 8 行と、読む時に並ぶ 8 行を、どちらも別々の bank に置く。
struct alignas(16) TurnedTile {
  char bytes[kHeadWidth * kKeyTile * sizeof(uint16_t)];

  __device__ __forceinline__ static uint32_t row(int component) {
    return 32u * component + 16u * (((component >> 2) ^ (component >> 3)) & 1);
  }

  // lane がキー lane & 15 の、成分 8·half から続く 8 つを持つ時に、入れ替えて置く。
  __device__ __forceinline__ void store(const u32x4& own, int lane) {
    const uint32_t place =
        row(8 * fragmentParityOfLane(lane) + lane % 8) ^ static_cast<uint32_t>(16 * ((lane >> 3) & 1));
    *reinterpret_cast<u32x4*>(bytes + place) = transposeOctet(own, lane);
  }

  // A のフラグメント。行 r は成分 (r >> 1) + 8·(r & 1) で、積の結果の半分は、続きの 8 成分を持つ。
  __device__ __forceinline__ Fp16Fragment fragment(int column) const {
    const uint32_t place = row((column >> 1) + 8 * (column & 1));
    return sharedFragment<Fp16Fragment>(*reinterpret_cast<const u32x4*>(bytes + place),
                                        *reinterpret_cast<const u32x4*>(bytes + (place ^ 16u)));
  }
};

constexpr int kGroupWaves = 8;
constexpr int kGroupThreads = kGroupWaves * kWave;
constexpr int kGroupRows = 24;  // ワークグループが受け持つ行の数

struct alignas(16) GroupShared {
  HeadTables tables;
  TurnedTile values[kGroupWaves];
  int next;
};

// 組の、まだ誰も受け持っていない次の行（ウェーブで一様）。
__device__ __forceinline__ int takeRow(int* next, int lane) {
  int row = 0;
  if (lane == 0) row = atomicAdd(next, 1);
  return uniform(row);
}

// 配列の要素 at から続く T。ウェーブで一様な先頭と、lane ごとの 32 bit のバイト位置に分ける。
template <class T, class E>
__device__ __forceinline__ const T& placeOf(const Span<const E>& span, uint32_t at, Bounds& bounds) {
  const uint32_t checked = static_cast<uint32_t>(bounds.index(at, sizeof(T) / sizeof(E), span.limit));
  return *reinterpret_cast<const T*>(reinterpret_cast<const char*>(span.data) +
                                     checked * static_cast<uint32_t>(sizeof(E)));
}

// タイルの印の、バイト位置 at の値。
template <class T>
__device__ __forceinline__ T noteAt(const char* tile, uint32_t at) {
  return *reinterpret_cast<const T*>(tile + at);
}

// lane の 8 キーの、bias の要素の位置（バイト）。offset はクエリの列の分。
__device__ __forceinline__ void splitPlaces(const u32x4& rows, uint32_t offset, uint32_t (&places)[8]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t word = rows[w] + offset * 0x00010001u;
    places[2 * w] = word & 0xffffu;
    places[2 * w + 1] = word >> 16;
  }
}

// 続きの 8 lane がキー 1 つずつ持つ係数を、2 つずつ詰めて、8 lane の全てに配る。
template <int... Words>
__device__ __forceinline__ void shareFactors(uint32_t own, uint32_t (&factors)[4],
                                             std::integer_sequence<int, Words...>) {
  const float pair = device::bits<float>(joinNeighbors(own, 0x05040100u));
  ((factors[Words] = device::bits<uint32_t>(shareLane<2 * Words>(pair))), ...);
}

// 確率の指数の上限と、上限を越えた時に最大を合わせ直す所。
constexpr float kLimit = 15.0f;
constexpr float kPeak = 9.0f;

// クエリのタイル 1 つの、ソフトマックスの途中。lane はクエリ 16q + (lane & 15) の、キー 2v + half の確率の和と、成分 8·half から続く 8 つの和を持つ。
// 確率は、係数を除いた 2^(ℓ·log₂e − origin) の FP16 の値。
struct QueryTile {
  Fp16Fragment query;
  SumFragment sum;
  float origin;
  float total;

  // キーのタイル 1 つを足す。score は係数を除いた ℓ / scale。first なら、和を 0 から始める。
  __device__ __forceinline__ void attend(const f32x8& score, const uint32_t (&factors)[4], const Fp16Fragment& values,
                                         float scale, bool first) {
    float exponents[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const float s = score[v];
      exponents[v] = fusedMultiplyAdd(s, scale, -origin);
    }
    float highest = exponents[0];
#pragma unroll
    for (int v = 1; v < 8; ++v) highest = fmaxf(highest, exponents[v]);
    if (first || device::ballot(highest > kLimit) != 0) {
      const float excess = fmaxf(highest, swapHalves(highest)) - kPeak;
      const float rise = first ? excess : fmaxf(excess, 0.0f);
      const float decay = first ? 0.0f : device::exponent2(-rise);
      origin += rise;
      total *= decay;
#pragma unroll
      for (int v = 0; v < 8; ++v) exponents[v] -= rise;
      scaleColumns(sum, decay);
    }
    u32x4 halves;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t pair =
          half::packTruncated(device::exponent2(exponents[2 * w]), device::exponent2(exponents[2 * w + 1]));
      total = half::dot(pair, factors[w], total);
      halves[w] = pair;
    }
    sum = mma(values, half::joinHalves(halves), sum);
  }
};

// ワークグループは、ヘッド 1 つと続きの行を受け持つ。ウェーブは行を 1 つずつ受け取り、全てのクエリのタイルを最後まで計算する。
__global__ PRISM_BLOCK_BOUNDS(kGroupThreads, 2) void attentionKernel(AttentionArgs args) {
  static_assert(sizeof(GroupShared) <= device::kStaticSharedBytes, "the group exceeds the static shared memory");
  __shared__ GroupShared shared;
  const TokenLayout layout = args.layout;
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int column = fragmentColumnOfLane(lane);
  const int half = fragmentParityOfLane(lane);
  const float scale = args.scale * kLog2e;
  const int firstRow = blockIdx.y * kGroupRows;
  const int rows = min(kGroupRows, layout.rows - firstRow);
  Bounds bounds;

  constexpr int kChunks = sizeof(HeadTables) / sizeof(u32x4);
  const auto* tables = reinterpret_cast<const u32x4*>(args.tables.data + bounds.index(head, 1, args.tables.limit));
  for (int c = tid; c < kChunks; c += kGroupThreads) reinterpret_cast<u32x4*>(&shared.tables)[c] = tables[c];
  if (tid == 0) shared.next = 0;
  device::sharedBarrier();
  TurnedTile& turned = shared.values[uniform(tid / kWave)];
  const auto bias = [&](uint32_t place, int q) {
    return *reinterpret_cast<const float*>(reinterpret_cast<const char*>(shared.tables.bias) + place +
                                           q * kMatrixTile * sizeof(float));
  };

  for (int taken = takeRow(&shared.next, lane); taken < rows; taken = takeRow(&shared.next, lane)) {
    const int row = firstRow + taken;
    const RowNotes& notes = args.notes.data[bounds.index(row, 1, args.notes.limit)];
    const int tiles = uniform(notes.tiles);
    QueryTile state[kQueryTiles];
#pragma unroll
    for (int q = 0; q < kQueryTiles; ++q) {
      const uint32_t token = row * kFixed + min(kMatrixTile * q + column, kFixed - 1);
      state[q].query =
          half::fragment(placeOf<uint16_t[kHeadWidth]>(args.query, token * kAttention + head * kHeadWidth, bounds));
      state[q].sum = SumFragment{};
      state[q].origin = 0.0f;
      state[q].total = 0.0f;
    }
    // 印のうち、lane が読む所。K はキー column、V は、確率の並び v + 8·half の column 番目のキー。
    const auto* tile = reinterpret_cast<const char*>(notes.keys);
    const uint32_t keySource = offsetof(KeyTileNotes, source) + column * sizeof(uint32_t);
    const uint32_t valueSource = offsetof(KeyTileNotes, source) + (2 * (column & 7) + (column >> 3)) * sizeof(uint32_t);
    const uint32_t valueFactor = offsetof(KeyTileNotes, factor) + column * sizeof(uint16_t);
    const uint32_t ownFactor = offsetof(KeyTileNotes, factor) + (8 * half + (column & 7)) * sizeof(uint16_t);
    const uint32_t tileRows = offsetof(KeyTileNotes, row) + ((kKinds - 1) * kKeyTile + 8 * half) * sizeof(uint16_t);
    const uint32_t firstRows =
        offsetof(KeyTileNotes, row) + (min(column, kKinds - 1) * kKeyTile + 8 * half) * sizeof(uint16_t);
    uint32_t nextKey = noteAt<uint32_t>(tile, keySource);
    uint32_t nextValue = noteAt<uint32_t>(tile, valueSource);
    for (int t = 0; t < tiles; ++t, tile += sizeof(KeyTileNotes)) {
      const uint32_t keyAt = nextKey * (2 * kAttention) + head * kHeadWidth;
      const uint32_t valueAt = nextValue * (2 * kAttention) + kAttention + head * kHeadWidth + 8 * half;
      if (t + 1 < tiles) {
        nextKey = noteAt<uint32_t>(tile + sizeof(KeyTileNotes), keySource);
        nextValue = noteAt<uint32_t>(tile + sizeof(KeyTileNotes), valueSource);
      }
      const Fp16Fragment key = half::fragment(placeOf<uint16_t[kHeadWidth]>(args.keyValue, keyAt, bounds));
      const u32x4 value = placeOf<u32x4>(args.keyValue, valueAt, bounds);
      const uint32_t valueScale = shared.tables.factor[noteAt<uint16_t>(tile, valueFactor)];
      uint32_t factors[4];
      shareFactors(shared.tables.factor[noteAt<uint16_t>(tile, ownFactor)], factors,
                   std::make_integer_sequence<int, 4>{});
      uint32_t firstPlaces[8], tilePlaces[8];
      splitPlaces(noteAt<u32x4>(tile, firstRows), column * sizeof(float), firstPlaces);
      splitPlaces(noteAt<u32x4>(tile, tileRows), column * sizeof(float), tilePlaces);
      turned.store(half::scale8(value, valueScale), lane);
      waveSync();
      const Fp16Fragment values = turned.fragment(column);
#pragma unroll
      for (int q = 0; q < kQueryTiles; ++q) {
        f32x8 score;
#pragma unroll
        for (int v = 0; v < 8; ++v) score[v] = bias(q == 0 ? firstPlaces[v] : tilePlaces[v], q);
        if (t == 0) {
          score[1] += shared.tables.safety[notes.safety[lane][2 * q]];
          score[2] += shared.tables.safety[notes.safety[lane][2 * q + 1]];
        }
        const SumFragment products = mma(key, state[q].query, SumFragment(score));
        state[q].attend(f32x8(products), factors, values, scale, t == 0);
      }
      waveSync();
    }
#pragma unroll
    for (int q = 0; q < kQueryTiles; ++q) {
      const float inverse = 1.0f / (state[q].total + swapHalves(state[q].total));
      const f32x8 sum(state[q].sum);
      float outputs[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) outputs[v] = sum[v] * inverse;
      const u32x4 words = half::pack8(outputs);
      const int token = kMatrixTile * q + column;
      if (token < kFixed) {
        const size_t at = static_cast<size_t>(layout.index(row, 0, token)) * kAttention + head * kHeadWidth + 8 * half;
        *reinterpret_cast<u32x4*>(args.output.data + bounds.index(at, 8, args.output.limit)) = words;
      }
    }
  }
  bounds.trap();
}

}  // namespace

void launchHeadTables(const HeadTableArgs& args, gpu::Stream stream) {
  headTableKernel<<<dim3(args.heads), dim3(kTableThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void launchKeyNotes(const KeyNoteArgs& args, gpu::Stream stream) {
  keyNoteKernel<<<dim3(args.layout.rows), dim3(kNoteThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void launchAttention(const AttentionArgs& args, gpu::Stream stream) {
  const int groups = (args.layout.rows + kGroupRows - 1) / kGroupRows;
  // 同じ行のヘッドが隣り合って走る。
  attentionKernel<<<dim3(kHeads, groups), dim3(kGroupThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
