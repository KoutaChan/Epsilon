#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "training/device_lines.h"
#include "training/device_sum.h"
#include "training/layer_tiles.h"
#include "training/table_attention.h"
#include "training/split_products.h"

namespace prism::PRISM_RULE::training {
namespace {

// 遷移ごとのクエリが、行の記憶と、コードで引く表の補正を読む Attention:
//   ℓ_j = (q·K_j + Σ_i q·E_k[c_ij])·scale、p = softmax(ℓ)、o = Σ_j p_j·(V_j + Σ_i E_v[c_ij])
//
// 表の行は少ない（256 未満）ので、先に全ての行との積 S を求めてから、キーごとにコードで引く。値の側は、行ごとに確率を足した W を求めてから、表を
// 掛ける。逆伝播も同じ形になる:
//   順伝播  S = Q·E_kᵀ、W[c_ij] += p_j、o = Σ_j p_j·V_j + W·E_v
//   逆伝播  S = dO·E_vᵀ、g_j = do·V_j + Σ_i S[c_ij]、s_j = p_j·(g_j − Σ_k p_k·g_k)、W_k[c_ij] += s_j、W_v[c_ij] += p_j、
//           dq = (Σ_j s_j·K_j + W_k·E_k)·scale、dE_k += W_kᵀ·Q·scale、dE_v += W_vᵀ·dO
//
// ワークグループは 1 つのヘッドを受け持ち、16 遷移の束を順に計算する。行列の積では、ウェーブが表の行を分け合う。キーごとの計算では、続きの 16 lane が
// 1 つの遷移を受け持つ。範囲の外のコードの代わりに、全て 0 の行 kZero を引く。q・K・V・o とその勾配は BF16、確率と表は FP32。
//
// 行列の積は F16 の命令で求める。どの値にも、範囲に入れるための 2 の冪を掛け、FP32 の値は 2 項に分ける。冪はワークグループで共通にして、積の結果を
// ウェーブの間でそのまま足せるようにする。
//
// W は整数で足す。刻みは、確率では 2^-kProbabilityBits、s では、遷移のキーの中で最も大きい |s| の 2^-kWeightBits 倍以下。kFixed 個の和は INT32 に
// 収まり、刻みは FP32 の和の丸めより粗くならない。
constexpr int kTableWidth = kMatrixTile;
constexpr int kTableBatch = kMatrixTile;
constexpr int kKeyPasses = (kFixed + kMatrixTile - 1) / kMatrixTile;
constexpr float kLog2e = 1.4426950408889634f;
constexpr int kProbabilityBits = 30, kWeightBits = 25;
constexpr int kFinestWeightBits = 120;           // 一番細かい、W_k の刻み
constexpr int kWeightDrop = 31 - kHalfExponent;  // INT32 の W に 2^-kWeightDrop を掛けると、F16 に入る
static_assert(kKeyPasses * kMatrixTile < 1 << (31 - kWeightBits), "the sum of all keys must fit in INT32");

// 2 の冪を掛けて F16 に入れる行列。
enum Operand { kQueries, kUpstreams, kKeyRows, kValueRows, kOperands };

// Codes 個の表を引く Attention の、表の行。ウェーブは、続きの 16 行のタイルを kTiles 個受け持つ。
template <int Codes>
struct TableRows {
  static constexpr int kTiles = Codes > 1 ? 2 : 1;
  static constexpr int kCount = kTiles * tile::kWaves * kMatrixTile;
  static constexpr int kZero = kCount - 1;
  static constexpr int kStride = kCount + 4;  // 続きの 8 遷移を、別々の bank に置く

  // 前半は S の置き場、後半は W の置き場として使う。
  union Values {
    float products[kTableBatch][kStride];
    int weights[kTableBatch][kStride];
  };
};

// ウェーブごとの、束の遷移の 16 成分の部分和。
using PartialVectors = float[tile::kWaves][kTableBatch][kTableWidth];

// ウェーブごとの、行列の成分の二乗の最大（ベクトルでは、長さの二乗）。
using OperandSquares = float[tile::kWaves][kOperands];

template <int Codes>
struct alignas(16) TableForwardShared {
  typename TableRows<Codes>::Values rows;  // S。キーごとに引いた後は W
  PartialVectors partial;
  OperandSquares squares;
};

template <int Codes>
struct alignas(16) TableBackwardShared {
  typename TableRows<Codes>::Values keys, values;  // S（引いた後は W_k）と W_v
  PartialVectors partial;
  OperandSquares squares;
  float units[kTableBatch];  // 遷移の W_k の刻み（2 の冪）
};

using TableVector = float[kTableWidth];

// base から bytes バイト目の値。base がウェーブで一様なら、lane ごとの番地の足し算は要らない。
template <class T>
__device__ __forceinline__ T& valueAt(T* base, uint32_t bytes) {
  return *(T*)((const char*)base + bytes);
}

__device__ __forceinline__ void loadRow(const uint16_t* base, uint32_t bytes, u32x4 (&row)[2]) {
  const u32x4* at = &valueAt(reinterpret_cast<const u32x4*>(base), bytes);
  row[0] = at[0];
  row[1] = at[1];
}

// BF16 の 16 成分どうしの内積。
__device__ __forceinline__ float dot(const u32x4 (&a)[2], const u32x4 (&b)[2]) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kTableWidth / 2; ++i) {
    const uint32_t left = a[i >> 2][i & 3], right = b[i >> 2][i & 3];
    sum = dotPair(asPair(left), asPair(right), sum);
  }
  return sum;
}

// sum += weight · row。
__device__ __forceinline__ void accumulate(TableVector& sum, float weight, const u32x4 (&row)[2]) {
#pragma unroll
  for (int i = 0; i < kTableWidth / 2; ++i) {
    const uint32_t word = row[i >> 2][i & 3];
    sum[2 * i] = fusedMultiplyAdd(weight, lowFloat(word), sum[2 * i]);
    sum[2 * i + 1] = fusedMultiplyAdd(weight, highFloat(word), sum[2 * i + 1]);
  }
}

// 束の遷移のベクトル [遷移, width] の、フラグメント。lane は、1 つの遷移の 16 成分を持つ。束の外の遷移は、最後の遷移と同じ値になる。
__device__ __forceinline__ bf16x16 vectorsByItem(const uint16_t* vectors, int count, int width, int column) {
  u32x4 row[2];
  loadRow(vectors, min(column, count - 1) * width * sizeof(uint16_t), row);
  return device::joinWords(row[0], row[1]);
}

// 同じベクトルの転置。lane は、1 つの成分の 16 遷移を持つ。
__device__ __forceinline__ bf16x16 vectorsByComponent(const uint16_t* vectors, int count, int width, int column) {
  Lines<const uint32_t> pairs(reinterpret_cast<const uint32_t*>(vectors), width / 2);
  uint32_t pair = (column >> 1) * sizeof(uint32_t);
  device::recomputeAddress(pair);
  uint32_t own[kTableBatch];
#pragma unroll
  for (int item = 0; item < kTableBatch; ++item) {
    own[item] = valueAt(pairs.at(0), pair);
    pairs.advance(item + 1 < count);
  }
  const uint32_t select = (column & 1) == 0 ? 0x05040100u : 0x07060302u;
  u32x8 words;
#pragma unroll
  for (int w = 0; w < kTableBatch / 2; ++w) {
    words[w] = selectHalves(own[2 * w], own[2 * w + 1], select);
  }
  return device::bits<bf16x16>(words);
}

// キーかバリューの表。基本の表は [行, width / 2]、区分の表は [行, width] で、segments はその半分の始まりを指す。
template <class T>
struct AttentionTable {
  T *base, *segments;

  __device__ __forceinline__ T* row(const TableAttention& d, int row) const {
    return row < d.baseCodes ? base + static_cast<size_t>(row) * (d.width / 2)
                             : segments + static_cast<size_t>(row - d.baseCodes) * d.width;
  }
};

template <class T>
__device__ __forceinline__ AttentionTable<T> keyTable(T* keys, T* segments) {
  return {keys, segments};
}

template <class T>
__device__ __forceinline__ AttentionTable<T> valueTable(const TableAttention& d, T* values, T* segments) {
  return {values, segments + d.width / 2};
}

// 表の 16 行のタイル number の、列 first からの 16 成分。無い行は 0。tableByRow は、lane が 1 つの行の 16 成分を持ち、
// tableByComponent は、1 つの成分の 16 行を持つ。
__device__ __forceinline__ void tableByRow(const TableAttention& d, const AttentionTable<const float>& table,
                                           int number, int first, int column, TableVector& values) {
  const int last = d.baseCodes + d.layout.tableRows - 1, row = kMatrixTile * number + column;
  const auto* at = reinterpret_cast<const f32x4*>(table.row(d, min(row, last)) + first);
#pragma unroll
  for (int part = 0; part < kTableWidth / 4; ++part) {
    const f32x4 four = at[part];
#pragma unroll
    for (int i = 0; i < 4; ++i) values[4 * part + i] = row <= last ? four[i] : 0.0f;
  }
}

__device__ __forceinline__ void tableByComponent(const TableAttention& d, const AttentionTable<const float>& table,
                                                 int number, int first, int column, TableVector& values) {
  const int last = d.baseCodes + d.layout.tableRows - 1;
#pragma unroll
  for (int i = 0; i < kMatrixTile; ++i) {
    const int row = kMatrixTile * number + i;
    const float value = valueAt(table.row(d, min(row, last)) + first, column * sizeof(float));
    values[i] = row <= last ? value : 0.0f;
  }
}

// 成分の二乗の最大。
__device__ __forceinline__ float largestSquare(const TableVector& values) {
  float largest = 0.0f;
#pragma unroll
  for (int i = 0; i < kTableWidth; ++i) largest = fmaxf(largest, fabsf(values[i]));
  return largest * largest;
}

// ワークグループが受け持つ count 個の遷移のベクトル [遷移, width] の、長さの二乗の最大。lane が受け持つ分だけを見る。
__device__ __forceinline__ float longestSquare(const uint16_t* vectors, int count, int width, int tid) {
  float longest = 0.0f;
  for (int item = tid; item < count; item += tile::kThreads) {
    u32x4 row[2];
    loadRow(vectors, item * width * sizeof(uint16_t), row);
    longest = fmaxf(longest, dot(row, row));
  }
  return longest;
}

// 行列ごとの、値を F16 に入れるために掛ける 2 の冪。lane ごとの二乗の最大 squares から、ワークグループで共通に決める。
struct OperandScales {
  int exponents[kOperands];

  __device__ __forceinline__ OperandScales(OperandSquares& shared, const float (&squares)[kOperands],
                                           const TileThread& at) {
    storeWaveMaxima(shared[at.wave], squares, at.lane);
    shareLocalWrites();
#pragma unroll
    for (int i = 0; i < kOperands; ++i) {
      float largest = 0.0f;
#pragma unroll
      for (int w = 0; w < tile::kWaves; ++w) largest = fmaxf(largest, shared[w][i]);
      exponents[i] = uniform(kHalfExponent - lengthExponent(largest));
    }
  }

  __device__ __forceinline__ float of(Operand operand) const { return powerOfTwo(exponents[operand]); }
  __device__ __forceinline__ HalfFragments split(const TableVector& values, Operand operand) const {
    const float scale = of(operand);
    return HalfFragments(values, [&](int) { return scale; });
  }
};

// 2 の冪の逆数。
__device__ __forceinline__ float powerInverse(float power) {
  return __uint_as_float(0x7f000000u - __float_as_uint(power));
}

__device__ __forceinline__ Fp16Fragment raisedVectors(const bf16x16& vectors, float scale) {
  return rowFragment<Fp16Fragment>(scaledHalves(vectors, scale));
}

// S の、ウェーブが受け持つ表の行。
template <int Codes>
__device__ __forceinline__ void storeProducts(typename TableRows<Codes>::Values& values, const Fp16Fragment& vectors,
                                              const HalfFragments (&table)[TableRows<Codes>::kTiles],
                                              const TileThread& at) {
  constexpr int kTiles = TableRows<Codes>::kTiles;
#pragma unroll
  for (int m = 0; m < kTiles; ++m) {
    const f32x8 product(multiplyHalves(vectors, table[m], SumFragment{}));
    const int row = (at.wave * kTiles + m) * kMatrixTile + at.column;
#pragma unroll
    for (int v = 0; v < 8; ++v) values.products[accumulatorRow(v, at.half)][row] = product[v];
  }
}

// W の値に掛けて、F16 に入れる 2 の冪。
__device__ __forceinline__ float droppedWeight(int) { return powerOfTwo(-kWeightDrop); }

// W の、表の 16 行のタイル number のフラグメント。weightsByItem は、lane が 1 つの遷移の 16 行を持ち、weightsByRow は、1 つの行の 16 遷移を持つ。
// scaleOf(i) は、i 番目の値に掛ける 2 の冪。
template <int Stride>
__device__ __forceinline__ HalfFragments weightsByItem(const int (&weights)[kTableBatch][Stride], int number,
                                                       int column) {
  const auto* at = reinterpret_cast<const u32x4*>(&weights[column][kMatrixTile * number]);
  float values[kMatrixTile];
#pragma unroll
  for (int part = 0; part < kMatrixTile / 4; ++part) {
    const u32x4 four = at[part];
#pragma unroll
    for (int i = 0; i < 4; ++i) values[4 * part + i] = static_cast<float>(static_cast<int>(four[i]));
  }
  return HalfFragments(values, droppedWeight);
}

template <int Stride, class ScaleOf>
__device__ __forceinline__ HalfFragments weightsByRow(const int (&weights)[kTableBatch][Stride], int number, int column,
                                                      ScaleOf&& scaleOf) {
  float values[kMatrixTile];
#pragma unroll
  for (int i = 0; i < kMatrixTile; ++i) values[i] = static_cast<float>(weights[i][kMatrixTile * number + column]);
  return HalfFragments(values, scaleOf);
}

// 16 lane が受け持つ遷移の、表の行の値を 0 にする。
template <int Stride>
__device__ __forceinline__ void clearRows(int (&weights)[Stride], int column) {
#pragma unroll
  for (int first = 0; first < (Stride & ~(4 * kMatrixTile - 1)); first += 4 * kMatrixTile) {
    *reinterpret_cast<u32x4*>(weights + first + 4 * column) = u32x4{0u, 0u, 0u, 0u};
  }
}

// 1 つの遷移の、キー pass * 16 + column。キーの数を越えるキーは、最後のキーと同じ物を読む。
struct TransitionKey {
  int index, key;
  bool held, tile;  // キーの数の内か、牌のキーか

  __device__ __forceinline__ TransitionKey(const TableAttention& d, int pass, int column)
      : index(pass * kMatrixTile + column),
        key(min(index, d.keys - 1)),
        held(index < d.keys),
        tile(pass > 0 || column >= d.keys - d.tiles) {}
};

// キーが引く、表の行の番号。コードは、遷移の codeWidth 列の、キーか牌の番号の位置にある。Codes は、基本の表と区分の表の数の和。
template <int Codes>
__device__ __forceinline__ void keyRows(const TableAttention& d, const TableAttentionArrays& a, int transition,
                                        const TransitionKey& at, int (&rows)[Codes]) {
  const uint32_t place = transition * d.codeWidth + at.key;
  rows[0] = valueAt(a.codes, place);
  if constexpr (Codes > 1) {
#pragma unroll
    for (int s = 0; s + 1 < Codes; ++s) {
      const SegmentSpan& span = d.layout.spans[s];
      const int code = valueAt(a.codes + span.column - (d.keys - d.tiles), place);
      rows[1 + s] = at.tile ? d.baseCodes + span.firstRow + code : TableRows<Codes>::kZero;
    }
  }
}

// 16 lane の最大。
__device__ __forceinline__ float tileMaximum(float value) {
  value = fmaxf(value, exchange<8>(value));
  value = fmaxf(value, exchange<4>(value));
  value = fmaxf(value, exchange<2>(value));
  return fmaxf(value, exchange<1>(value));
}

// 16 lane が持つ 16 成分ずつの和。column 番目の成分の和を返す。
__device__ __forceinline__ float tileColumns(TableVector& values, int column) {
  foldColumns<8>(values, column);
  foldColumns<4>(values, column);
  foldColumns<2>(values, column);
  foldColumns<1>(values, column);
  return values[0];
}

// ウェーブの部分和を置く。C のフラグメントの行は遷移、列は成分。
__device__ __forceinline__ void storePartial(PartialVectors& partial, const f32x8& sum, const TileThread& at) {
#pragma unroll
  for (int v = 0; v < 8; ++v) partial[at.wave][accumulatorRow(v, at.half)][at.column] = sum[v];
}

// lane の遷移と成分の、全てのウェーブの部分和。
__device__ __forceinline__ float sumPartial(const PartialVectors& partial, int item, int column) {
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < tile::kWaves; ++w) sum += partial[w][item][column];
  return sum;
}

template <int Codes>
__global__ __launch_bounds__(tile::kThreads) void tableAttentionForward(TableAttention d, TableAttentionArrays a,
                                                                        uint16_t* attended, float* probs, int batches) {
  constexpr int kTiles = TableRows<Codes>::kTiles;
  static_assert(sizeof(TableForwardShared<Codes>) <= device::kStaticSharedBytes);
  __shared__ TableForwardShared<Codes> shared;
  const TileThread at(threadIdx.x);
  const int half = d.width / 2;
  const int head = blockIdx.y;
  const int channel = head * kTableWidth;
  const int item = 2 * at.wave + at.half;
  const float scale = d.scale * kLog2e;

  TableVector keys[kTiles], values[kTiles];
  float squares[kOperands] = {};
#pragma unroll
  for (int m = 0; m < kTiles; ++m) {
    const int number = at.wave * kTiles + m;
    tableByRow(d, keyTable(a.keys, a.segments), number, channel, at.column, keys[m]);
    tableByComponent(d, valueTable(d, a.values, a.segments), number, channel, at.column, values[m]);
    squares[kKeyRows] = fmaxf(squares[kKeyRows], largestSquare(keys[m]));
    squares[kValueRows] = fmaxf(squares[kValueRows], largestSquare(values[m]));
  }
  const int begin = blockIdx.x * batches * kTableBatch, owned = min(batches * kTableBatch, d.transitions - begin);
  squares[kQueries] = longestSquare(a.query + static_cast<size_t>(begin) * half + channel, owned, half, at.tid);
  const OperandScales scales(shared.squares, squares, at);
  HalfFragments keyRowsOfWave[kTiles], valueRowsOfWave[kTiles];
#pragma unroll
  for (int m = 0; m < kTiles; ++m) {
    keyRowsOfWave[m] = scales.split(keys[m], kKeyRows);
    valueRowsOfWave[m] = scales.split(values[m], kValueRows);
  }
  const float raisedQuery = scales.of(kQueries);
  const float productScale = powerOfTwo(-scales.exponents[kQueries] - scales.exponents[kKeyRows]);
  shareLocalWrites();
  for (int batch = 0; batch < batches; ++batch) {
    const int first = (blockIdx.x * batches + batch) * kTableBatch;
    const int count = min(kTableBatch, d.transitions - first);
    if (count <= 0) break;
    const uint16_t* queries = a.query + static_cast<size_t>(first) * half + channel;
    storeProducts<Codes>(shared.rows, raisedVectors(vectorsByItem(queries, count, half, at.column), raisedQuery),
                         keyRowsOfWave, at);
    shareLocalWrites();

    const bool live = item < count;
    const int own = min(item, count - 1), transition = first + own;
    const uint32_t memory = a.groups[transition] * d.keys, weights = (transition * d.heads + head) * d.keys;
    u32x4 query[2];
    loadRow(queries, own * half * sizeof(uint16_t), query);
    int rows[kKeyPasses][Codes];
    float logits[kKeyPasses];
    float peak = -INFINITY;
#pragma unroll
    for (int pass = 0; pass < kKeyPasses; ++pass) {
      const TransitionKey key(d, pass, at.column);
      u32x4 row[2];
      loadRow(a.memory + channel, (memory + key.key) * d.width * sizeof(uint16_t), row);
      keyRows(d, a, transition, key, rows[pass]);
      float offset = shared.rows.products[item][rows[pass][0]];
#pragma unroll
      for (int i = 1; i < Codes; ++i) offset += shared.rows.products[item][rows[pass][i]];
      const float score = fusedMultiplyAdd(offset, productScale, dot(query, row));
      logits[pass] = key.held ? score * scale : -INFINITY;
      peak = fmaxf(peak, logits[pass]);
    }
    peak = tileMaximum(peak);
    float mass = 0.0f;
#pragma unroll
    for (int pass = 0; pass < kKeyPasses; ++pass) {
      logits[pass] = fastExp2(logits[pass] - peak);
      mass += logits[pass];
    }
    const float inverse = 1.0f / tileSum(mass);
    waveSync();
    clearRows(shared.rows.weights[item], at.column);
    waveSync();
    TableVector output = {};
#pragma unroll
    for (int pass = 0; pass < kKeyPasses; ++pass) {
      const TransitionKey key(d, pass, at.column);
      const float probability = logits[pass] * inverse;
      if (live && key.held) valueAt(probs, (weights + key.index) * sizeof(float)) = probability;
      const int share = fixedPoint(probability, kProbabilityBits);
#pragma unroll
      for (int i = 0; i < Codes; ++i) addShared(&shared.rows.weights[item][rows[pass][i]], share);
      u32x4 value[2];
      loadRow(a.memory + half + channel, (memory + key.key) * d.width * sizeof(uint16_t), value);
      accumulate(output, probability, value);
    }
    float sum = tileColumns(output, at.column);
    shareLocalWrites();

    SumFragment partial = {};
#pragma unroll
    for (int m = 0; m < kTiles; ++m) {
      const HalfFragments weights = weightsByItem(shared.rows.weights, at.wave * kTiles + m, at.column);
      partial = multiplyHalves(weights, valueRowsOfWave[m], partial);
    }
    storePartial(shared.partial, f32x8(partial), at);
    shareLocalWrites();

    sum += ldexpf(sumPartial(shared.partial, item, at.column),
                  kWeightDrop - kProbabilityBits - scales.exponents[kValueRows]);
    if (live) *placeOf<uint16_t>(attended, transition * half + channel + at.column) = roundedBf16(sum);
  }
}

// クエリと表の勾配、確率に掛かる勾配（score [遷移, ヘッド, キー]）。表の勾配は、書き先の値へアトミックに足す。
template <int Codes>
__global__ PRISM_BLOCK_BOUNDS(tile::kThreads, 2) void tableAttentionQueryGradient(TableAttention d,
                                                                                  TableAttentionArrays a,
                                                                                  TableAttentionBackward b,
                                                                                  int batches) {
  constexpr int kTiles = TableRows<Codes>::kTiles;
  static_assert(sizeof(TableBackwardShared<Codes>) <= device::kStaticSharedBytes);
  __shared__ TableBackwardShared<Codes> shared;
  const TileThread at(threadIdx.x);
  const int half = d.width / 2;
  const int head = blockIdx.y;
  const int channel = head * kTableWidth;
  const int item = 2 * at.wave + at.half;

  TableVector keys[kTiles], values[kTiles];
  float squares[kOperands] = {};
#pragma unroll
  for (int m = 0; m < kTiles; ++m) {
    const int number = at.wave * kTiles + m;
    tableByComponent(d, keyTable(a.keys, a.segments), number, channel, at.column, keys[m]);
    tableByRow(d, valueTable(d, a.values, a.segments), number, channel, at.column, values[m]);
    squares[kKeyRows] = fmaxf(squares[kKeyRows], largestSquare(keys[m]));
    squares[kValueRows] = fmaxf(squares[kValueRows], largestSquare(values[m]));
  }
  const int begin = blockIdx.x * batches * kTableBatch, owned = min(batches * kTableBatch, d.transitions - begin);
  const size_t vector = static_cast<size_t>(begin) * half + channel;
  squares[kQueries] = longestSquare(a.query + vector, owned, half, at.tid);
  squares[kUpstreams] = longestSquare(b.upstream + vector, owned, half, at.tid);
  const OperandScales scales(shared.squares, squares, at);
  HalfFragments keyRowsOfWave[kTiles], valueRowsOfWave[kTiles];
  SumFragment keyGradient[kTiles] = {}, valueGradient[kTiles] = {};
#pragma unroll
  for (int m = 0; m < kTiles; ++m) {
    keyRowsOfWave[m] = scales.split(keys[m], kKeyRows);
    valueRowsOfWave[m] = scales.split(values[m], kValueRows);
  }
  const float raisedQuery = scales.of(kQueries), raisedUpstream = scales.of(kUpstreams);
  const float productScale = powerOfTwo(-scales.exponents[kUpstreams] - scales.exponents[kValueRows]);
  const float partialScale = powerOfTwo(kWeightDrop - scales.exponents[kKeyRows]);
  // keyGradient に足した W_k の単位。大きい方へだけ変える。
  float weightUnit = powerOfTwo(kWeightDrop - kFinestWeightBits);
  shareLocalWrites();
  for (int batch = 0; batch < batches; ++batch) {
    const int first = (blockIdx.x * batches + batch) * kTableBatch;
    const int count = min(kTableBatch, d.transitions - first);
    if (count <= 0) break;
    const uint16_t* queries = a.query + static_cast<size_t>(first) * half + channel;
    const uint16_t* upstreams = b.upstream + static_cast<size_t>(first) * half + channel;
    storeProducts<Codes>(shared.keys, raisedVectors(vectorsByItem(upstreams, count, half, at.column), raisedUpstream),
                         valueRowsOfWave, at);
    shareLocalWrites();

    // 束の外の遷移は、確率を 0 にして、どの和にも効かなくする。
    const bool live = item < count;
    const int own = min(item, count - 1), transition = first + own;
    const uint32_t memory = a.groups[transition] * d.keys, weights = (transition * d.heads + head) * d.keys;
    u32x4 upstream[2];
    loadRow(upstreams, own * half * sizeof(uint16_t), upstream);
    int rows[kKeyPasses][Codes];
    float probability[kKeyPasses], score[kKeyPasses];
    float mean = 0.0f;
#pragma unroll
    for (int pass = 0; pass < kKeyPasses; ++pass) {
      const TransitionKey key(d, pass, at.column);
      u32x4 value[2];
      loadRow(a.memory + half + channel, (memory + key.key) * d.width * sizeof(uint16_t), value);
      keyRows(d, a, transition, key, rows[pass]);
      const float held = valueAt(b.probs, (weights + key.key) * sizeof(float));
      probability[pass] = live && key.held ? held : 0.0f;
      float offset = shared.keys.products[item][rows[pass][0]];
#pragma unroll
      for (int i = 1; i < Codes; ++i) offset += shared.keys.products[item][rows[pass][i]];
      score[pass] = fusedMultiplyAdd(offset, productScale, dot(upstream, value));
      mean = fusedMultiplyAdd(probability[pass], score[pass], mean);
    }
    mean = tileSum(mean);
    float weight[kKeyPasses], largest = 0.0f;
#pragma unroll
    for (int pass = 0; pass < kKeyPasses; ++pass) {
      weight[pass] = probability[pass] * (score[pass] - mean);
      largest = fmaxf(largest, fabsf(weight[pass]));
    }
    int exponent;
    frexpf(fmaxf(tileMaximum(largest), ldexpf(0.5f, kWeightBits - kFinestWeightBits)), &exponent);
    const int bits = kWeightBits - exponent;
    const float unit = powerOfTwo(-bits);
    if (at.column == 0) shared.units[item] = unit;
    waveSync();
    clearRows(shared.keys.weights[item], at.column);
    clearRows(shared.values.weights[item], at.column);
    waveSync();
    TableVector gradient = {};
#pragma unroll
    for (int pass = 0; pass < kKeyPasses; ++pass) {
      const TransitionKey key(d, pass, at.column);
      if (live && key.held) valueAt(b.score, (weights + key.index) * sizeof(float)) = weight[pass];
      const int part = fixedPoint(weight[pass], bits), share = fixedPoint(probability[pass], kProbabilityBits);
#pragma unroll
      for (int i = 0; i < Codes; ++i) {
        addShared(&shared.keys.weights[item][rows[pass][i]], part);
        addShared(&shared.values.weights[item][rows[pass][i]], share);
      }
      u32x4 row[2];
      loadRow(a.memory + channel, (memory + key.key) * d.width * sizeof(uint16_t), row);
      accumulate(gradient, weight[pass], row);
    }
    float sum = tileColumns(gradient, at.column);
    shareLocalWrites();

    const Fp16Fragment queryT = raisedVectors(vectorsByComponent(queries, count, half, at.column), raisedQuery);
    const Fp16Fragment upstreamT = raisedVectors(vectorsByComponent(upstreams, count, half, at.column), raisedUpstream);
    // 遷移ごとに違う刻みの W_k を、どれも F16 に入る、共通の単位にそろえる。
    float itemScales[kTableBatch], largestUnit = 0.0f;
#pragma unroll
    for (int i = 0; i < kTableBatch; ++i) {
      itemScales[i] = shared.units[i];
      largestUnit = fmaxf(largestUnit, itemScales[i]);
    }
    const float lastUnit = weightUnit;
    weightUnit = fmaxf(weightUnit, largestUnit * (1 << kWeightDrop));
    const float perUnit = powerInverse(weightUnit), kept = lastUnit * perUnit;
#pragma unroll
    for (int i = 0; i < kTableBatch; ++i) itemScales[i] *= perUnit;
    SumFragment partial = {};
#pragma unroll
    for (int m = 0; m < kTiles; ++m) {
      const int number = at.wave * kTiles + m;
      partial = multiplyHalves(weightsByItem(shared.keys.weights, number, at.column), keyRowsOfWave[m], partial);
      opaque(partial);
      keyGradient[m] =
          multiplyHalves(weightsByRow(shared.keys.weights, number, at.column, [&](int i) { return itemScales[i]; }),
                         queryT, keyGradient[m] * kept);
      opaque(keyGradient[m]);
      valueGradient[m] = multiplyHalves(weightsByRow(shared.values.weights, number, at.column, droppedWeight),
                                        upstreamT, valueGradient[m]);
      opaque(valueGradient[m]);
    }
    storePartial(shared.partial, f32x8(partial), at);
    shareLocalWrites();

    sum += sumPartial(shared.partial, item, at.column) * unit * partialScale;
    if (live) *placeOf<uint16_t>(b.query, transition * half + channel + at.column) = roundedBf16(sum * d.scale);
  }

  // C のフラグメントの列は成分なので、続きの lane が同じキャッシュラインに足す。
  const AttentionTable<float> keyTarget = keyTable(b.keys, b.segments);
  const AttentionTable<float> valueTarget = valueTable(d, b.values, b.segments);
  const float keyScale = weightUnit * powerOfTwo(-scales.exponents[kQueries]) * d.scale;
  const int valueBits = kProbabilityBits - kWeightDrop + scales.exponents[kUpstreams];
#pragma unroll
  for (int m = 0; m < kTiles; ++m) {
    const f32x8 keySums(keyGradient[m]), valueSums(valueGradient[m]);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const int row = (at.wave * kTiles + m) * kMatrixTile + accumulatorRow(v, at.half);
      if (row >= d.baseCodes + d.layout.tableRows) continue;
      addGlobal(keyTarget.row(d, row) + channel + at.column, keySums[v] * keyScale);
      addGlobal(valueTarget.row(d, row) + channel + at.column, ldexpf(valueSums[v], -valueBits));
    }
  }
}

// 記憶の勾配 [行, キー, 2·ヘッド·16]。ワークグループは 1 行を受け持ち、スレッドは 1 つの列の全てのキーを持つ。
template <int Keys>
__global__ __launch_bounds__(tile::kThreads) void tableAttentionMemoryGradient(TableAttention d, TableAttentionArrays a,
                                                                               TableAttentionBackward b) {
  const int half = d.width / 2;
  const int row = blockIdx.x;
  const int32_t* range = a.ranges.columns + static_cast<size_t>(row) * a.ranges.width;
  const int first = range[a.ranges.first], last = first + range[a.ranges.count];
  for (int column = threadIdx.x; column < d.width; column += tile::kThreads) {
    const bool value = column >= half;
    const int channel = value ? column - half : column;
    const float* weights = value ? b.probs : b.score;
    const uint16_t* vectors = value ? b.upstream : a.query;
    float sum[Keys] = {};
    for (int transition = first; transition < last; ++transition) {
      const float factor = bf16Float(vectors[static_cast<size_t>(transition) * half + channel]);
      const float* at = weights + (static_cast<size_t>(transition) * d.heads + channel / kTableWidth) * Keys;
#pragma unroll
      for (int key = 0; key < Keys; ++key) sum[key] = fusedMultiplyAdd(at[key], factor, sum[key]);
    }
    uint16_t* target = b.memory + static_cast<size_t>(row) * Keys * d.width + column;
    const float scale = value ? 1.0f : d.scale;
#pragma unroll
    for (int key = 0; key < Keys; ++key) target[static_cast<size_t>(key) * d.width] = roundedBf16(sum[key] * scale);
  }
}

}  // namespace

namespace {

void check(const TableAttention& d) {
  const int tableRows = d.layout.count == 0 ? TableRows<1>::kZero : TableRows<1 + kKeySegments>::kZero;
  const bool valid = d.transitions > 0 && d.rows > 0 && d.keys == kFixed && d.tiles == kTiles && d.baseCodes > 0 &&
                     d.width == kHidden && d.heads == kHeads && d.baseCodes + d.layout.tableRows <= tableRows &&
                     d.scale > 0.0f && d.codeWidth >= d.keys;
  if (!valid) {
    throw std::invalid_argument("invalid table attention shape " + std::to_string(d.transitions) + " x " +
                                std::to_string(d.keys) + " x " + std::to_string(d.width));
  }
}

// ワークグループが受け持つ遷移の束の数と、1 つのヘッドのワークグループの数。表の準備と、表の勾配を足す回数を減らすため、全ての計算ユニットに仕事が渡る
// 範囲で、束を 1 つのワークグループにまとめる。
struct TableGroups {
  int batches, groups;

  explicit TableGroups(const TableAttention& d) {
    constexpr int kGroups = 288;
    const int count = (d.transitions + kTableBatch - 1) / kTableBatch;
    batches = std::max(1, count * d.heads / kGroups);
    groups = (count + batches - 1) / batches;
  }
};

// 初回は基本と区分の表を引く。読み直す段は基本の表だけを使う。
template <class Launch>
void dispatchCodes(const TableAttention& d, Launch&& launch) {
  if (d.layout.count == 0) {
    launch(std::integral_constant<int, 1>{});
  } else {
    launch(std::integral_constant<int, 1 + kKeySegments>{});
  }
}

}  // namespace

void tableAttentionForward(const TableAttention& d, const TableAttentionArrays& a, uint16_t* output, float* probs,
                           gpu::Stream stream) {
  check(d);
  const TableGroups n(d);
  dispatchCodes(d, [&](auto codes) {
    tableAttentionForward<decltype(codes)::value>
        <<<dim3(n.groups, d.heads), dim3(tile::kThreads), 0, stream>>>(d, a, output, probs, n.batches);
  });
  PRISM_GPU(gpu::lastError());
}

void tableAttentionBackward(const TableAttention& d, const TableAttentionArrays& a, const TableAttentionBackward& b,
                            gpu::Stream stream) {
  check(d);
  const TableGroups n(d);
  dispatchCodes(d, [&](auto codes) {
    tableAttentionQueryGradient<decltype(codes)::value>
        <<<dim3(n.groups, d.heads), dim3(tile::kThreads), 0, stream>>>(d, a, b, n.batches);
  });
  tableAttentionMemoryGradient<kFixed><<<dim3(d.rows), dim3(tile::kThreads), 0, stream>>>(d, a, b);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
