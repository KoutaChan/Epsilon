#include "inference/composed/relation_codes.h"

#include "inference/composed/attention_code.h"
#include "inference/exponent.h"
#include "inference/relation_terms.h"
#include "inference/width.h"

namespace prism::composed {
namespace {

constexpr int kThreads = 256;
static_assert(kThreads == kCodeWords, "a thread writes one word of a tile pair");

// ワードが引く 4 つの項が、区分ごとのコードが指す ρ の行の和になっているか。
constexpr bool addressesSegments(uint32_t code, const int (&segments)[kRelationSegments]) {
  for (int table = 0; table < kPairTables; ++table) {
    const int entry = static_cast<int>(pairTableOffset(code, table) / kEntryBytes);
    if (pairTableFirst(entry) != segments[2 * table] || pairTableSecond(entry) != segments[2 * table + 1]) return false;
  }
  return static_cast<int>(lastTableOffset(code) / kEntryBytes) == segments[kRelationSegments - 1];
}

// 区分はワードの別々の bit に入る。1 つの組か区分 6 のコードを全て試し、ほかの区分を 0 と 15 にして、混ざらない事を見る。
constexpr bool addressesEveryCode() {
  for (int other = 0; other < kRelationEntries; other += kRelationEntries - 1) {
    for (int table = 0; table <= kPairTables; ++table) {
      for (int a = 0; a < kRelationEntries; ++a) {
        for (int b = 0; b < (table < kPairTables ? kRelationEntries : 1); ++b) {
          int segments[kRelationSegments] = {other, other, other, other, other, other, other};
          segments[2 * table] = a;
          if (table < kPairTables) segments[2 * table + 1] = b;
          if (!addressesSegments(attentionCode(segments), segments)) return false;
        }
      }
    }
  }
  return addressesSegments(kPaddedKeyCode, {0, 0, 0, 0, 0, 0, kRelationEntries - 1});
}
static_assert(addressesEveryCode(), "a word addresses the rows of its segment codes");

__device__ __forceinline__ BlockKind tileKind(int tile, int fixed) {
  const int first = kTokenTile * tile;
  return first + kTokenTile <= fixed ? BlockKind::FIXED : first >= fixed ? BlockKind::EVENT : BlockKind::MIXED;
}

// 1 行のトークン。
struct RowTokens {
  const RelationToken* token;
  const uint8_t* tileRelation;
  int count;
  int fixed;
  int seats;
  int tiles;

  // 位置 position のトークン。行の外の位置は、行の最後のトークンを読む。
  template <BlockKind Kind>
  __device__ __forceinline__ RelationToken read(int position) const {
    return token[Kind == BlockKind::FIXED ? position : min(position, count - 1)];
  }
  template <BlockKind Kind>
  __device__ __forceinline__ bool contains(int position) const {
    return Kind == BlockKind::FIXED || position < count;
  }
};

template <BlockKind Query, BlockKind Key>
__device__ __forceinline__ uint32_t pairCode(const RowTokens& row, const RelationToken& query, int queryPosition,
                                             int keyPosition, Bounds& bounds) {
  const RelationToken key = row.read<Key>(keyPosition);
  int segments[kRelationSegments];
  relationSegments<Query, Key>(query, key, row.tileRelation[query.tileIndex() * row.tiles + key.tileIndex()], row.seats,
                               segments);
  const bool queryInside = row.contains<Query>(queryPosition);
  const bool keyInside = row.contains<Key>(keyPosition);
#pragma unroll
  for (int s = 0; s < kRelationSegments; ++s) {
    const bool last = s == kRelationSegments - 1;  // 最後のコードは、行の外のキーの印
    (void)bounds.index(queryInside && keyInside ? segments[s] : 0, 1, last ? kRelationEntries - 1 : kRelationEntries);
  }
  return !keyInside ? kPaddedKeyCode : queryInside ? attentionCode(segments) : 0u;
}

// 1 つのクエリのタイルと、行の全てのキーのタイルの対を書く。タイルの型の組ごとに、0 と決まる項を省いた式を使う。
template <BlockKind Query>
__device__ __forceinline__ void writeQueryTile(const RelationCodeArgs& args, const RowTokens& tokens, int row,
                                               int queryTile, Bounds& bounds) {
  const int lane = threadIdx.x >> 3;
  const int v = threadIdx.x & 7;
  const int queryPosition = kTokenTile * queryTile + (lane & 15);
  const RelationToken query = tokens.read<Query>(queryPosition);
  const int keyTiles = (tokens.count + kTokenTile - 1) / kTokenTile;
  for (int keyTile = 0; keyTile < keyTiles; ++keyTile) {
    const int keyPosition = kTokenTile * keyTile + 2 * v + (lane >> 4);
    uint32_t code;
    switch (tileKind(keyTile, tokens.fixed)) {
      case BlockKind::FIXED:
        code = pairCode<Query, BlockKind::FIXED>(tokens, query, queryPosition, keyPosition, bounds);
        break;
      case BlockKind::MIXED:
        code = pairCode<Query, BlockKind::MIXED>(tokens, query, queryPosition, keyPosition, bounds);
        break;
      case BlockKind::EVENT:
        code = pairCode<Query, BlockKind::EVENT>(tokens, query, queryPosition, keyPosition, bounds);
        break;
    }
    args.codes.data[bounds.index(codeIndex(row, queryTile, keyTile) + threadIdx.x, 1, args.codes.limit)] = code;
  }
}

// ワークグループは 1 行を受け持つ。
__global__ __launch_bounds__(kThreads) void relationCodeKernel(RelationCodeArgs args) {
  __shared__ RelationToken token[kMaxRowTokens];
  __shared__ uint8_t tileRelation[kMaxTiles * kMaxTiles];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const TokenLayout layout = args.layout;
  const RelationColumns columns = args.columns;
  Bounds bounds;

  const int firstEvent = args.rows.read(row, args.rows.column.firstEvent, bounds);
  const int events = args.rows.read(row, args.rows.column.events, bounds);
  const int fixed = layout.fixed();
  const int count = fixed + events;
  const int now = args.relation.data[bounds.index(
      static_cast<size_t>(layout.index(row, firstEvent, 0)) * columns.width + columns.event, 1, args.relation.limit)];
  for (int p = tid; p < count; p += kThreads) {
    const size_t at = static_cast<size_t>(layout.index(row, firstEvent, p)) * columns.width;
    uint8_t attributes[kMaxAttributes];
#pragma unroll
    for (int c = 0; c < kMaxAttributes; ++c) {
      attributes[c] = c < columns.width ? args.relation.data[bounds.index(at + c, 1, args.relation.limit)] : 0;
    }
    (void)bounds.index(attributes[columns.owner], 1, static_cast<size_t>(layout.seats) + 1);
    token[p] = relationToken(layout.type(p), attributes, now, columns);
#if PRISM_CHECKED
    checkRelationTile(token[p], layout.tiles, bounds);
#endif
  }
  for (int e = tid; e < layout.tiles * layout.tiles; e += kThreads) {
    tileRelation[e] = args.tileRelation.data[bounds.index(e, 1, args.tileRelation.limit)];
  }
  __syncthreads();

  const RowTokens tokens{token, tileRelation, count, fixed, layout.seats, layout.tiles};
  for (int queryTile = 0; queryTile * kTokenTile < count; ++queryTile) {
    switch (tileKind(queryTile, fixed)) {
      case BlockKind::FIXED:
        writeQueryTile<BlockKind::FIXED>(args, tokens, row, queryTile, bounds);
        break;
      case BlockKind::MIXED:
        writeQueryTile<BlockKind::MIXED>(args, tokens, row, queryTile, bounds);
        break;
      case BlockKind::EVENT:
        writeQueryTile<BlockKind::EVENT>(args, tokens, row, queryTile, bounds);
        break;
    }
  }
  bounds.trap();
}

// ワークグループは 1 つのヘッドの対の表を作る。
__global__ __launch_bounds__(kThreads) void relationBiasKernel(RelationBiasArgs args) {
  const int pair = blockIdx.x;
  Bounds bounds;
  const auto rho = [&](int segment, int code, int head) {
    const size_t at = static_cast<size_t>(kRelationEntries * segment + code) * kHeads + head;
    return args.rho.data[bounds.index(at, 1, args.rho.limit)];
  };
  for (int e = threadIdx.x; e < kBiasEntries; e += kThreads) {
    const int table = e / kPairEntries;
    const int entry = e % kPairEntries;
    const size_t at = bounds.index((static_cast<size_t>(pair) * kBiasEntries + e) * 2, 2, args.table.limit);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int head = 2 * pair + h;
      float bias;
      if (table < kPairTables) {
        bias = rho(2 * table, pairTableFirst(entry), head) + rho(2 * table + 1, pairTableSecond(entry), head);
      } else {
        bias = entry == kRelationEntries - 1 ? -INFINITY : rho(kRelationSegments - 1, entry, head);
      }
      args.table.data[at + h] = bias * kLog2e;
    }
  }
  bounds.trap();
}

}  // namespace

void launchRelationCodes(const RelationCodeArgs& args, gpu::Stream stream) {
  relationCodeKernel<<<dim3(args.layout.rows), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

void launchRelationBias(const RelationBiasArgs& args, gpu::Stream stream) {
  relationBiasKernel<<<dim3(kHeads / 2), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::composed
