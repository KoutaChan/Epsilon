// 埋め込みのカーネルの部品。ワークグループは kTokens トークンを、ウェーブは kTokensPerWave トークンを受け持ち、lane は出力の続きの列を持つ。
// 表と特徴の記述は lane に分けて読む: lane t は表 t を、lane k は特徴 k を持つ。
#pragma once

#include "backend/device.h"
#include "inference/embedding.h"
#include "inference/input_batch.h"

namespace prism::embedding {

inline constexpr int kThreads = 256;
inline constexpr int kWaves = kThreads / kWave;
inline constexpr int kTokens = 64;
inline constexpr int kTokensPerWave = kTokens / kWaves;
static_assert(kMaxTables <= kWave && kMaxDense <= kWave, "lane t holds table t and lane k dense feature k");

// ウェーブの中で lane 番目の lane が持つ value を返す（結果はウェーブで一様）。
__device__ __forceinline__ float laneFloat(float value, int lane) {
  return device::bits<float>(device::laneWord(device::bits<uint32_t>(value), lane));
}

// 入力のバイト列と、その領域。
struct InputBytes {
  Span<const uint8_t> bytes;
  uint32_t section[kSections];  // 領域の先頭（バイト）
  int width[kSections];
};

inline InputBytes inputBytes(const InputView& input) {
  InputBytes view{{input.data(), input.batch().bytes}, {}, {}};
  for (int s = 0; s < kSections; ++s) {
    view.section[s] = static_cast<uint32_t>(input.batch().section[s]);
    view.width[s] = input.widthOf(static_cast<Section>(s));
  }
  return view;
}

// 1 つのトークンの入力の行の始まり（バイト）。
struct InputRows {
  uint32_t category;
  uint32_t scalar;
  uint32_t exact;
};

// 型 1 つの入力の領域。
struct SlotInput {
  InputRows base;
  int categoryWidth;
  int scalarWidth;
  int exactWidth;

  __device__ __forceinline__ SlotInput(const InputBytes& input, const EmbeddingSpec& spec) {
    const int scalar = spec.scalar;
    const int exact = spec.exact;
    base.category = input.section[spec.category];
    base.scalar = scalar >= 0 ? input.section[scalar] : 0u;
    base.exact = exact >= 0 ? input.section[exact] : 0u;
    categoryWidth = input.width[spec.category];
    scalarWidth = scalar >= 0 ? input.width[scalar] : 0;
    exactWidth = exact >= 0 ? input.width[exact] : 0;
  }

  __device__ __forceinline__ InputRows rows(int token) const {
    const uint32_t t = static_cast<uint32_t>(token);
    return {base.category + t * categoryWidth, base.scalar + t * scalarWidth * 2, base.exact + t * exactWidth * 4};
  }
};

// lane t（< 表の数）が持つ、表 t の記述。使わないフィールドは列 0・ストライド 0 なので行の番号に効かない。表を持たない lane の行の番号は 0。
struct LaneTable {
  uint32_t offset;
  uint32_t foldOffset;
  int rows;
  int mostMembers;  // 1 つの表のフィールドの数の、この型での最大（ウェーブで一様）
  uint32_t column[kMaxMembers];
  int stride[kMaxMembers];

  __device__ __forceinline__ LaneTable(const EmbeddingSpec& spec, int tables, int lane) {
    const EmbeddingTable& table = spec.table[min(lane, kMaxTables - 1)];
    const bool held = lane < tables;
    offset = held ? table.offset : 0u;
    foldOffset = held ? table.foldOffset : 0u;
    rows = held ? table.rows : 1;
    const int members = held ? table.members : 0;
#pragma unroll
    for (int m = 0; m < kMaxMembers; ++m) {
      column[m] = m < members ? static_cast<uint32_t>(table.column[m]) : 0u;
      stride[m] = m < members ? table.stride[m] : 0;
    }
    mostMembers = 0;
    while (mostMembers < kMaxMembers && device::ballot(mostMembers < members) != 0) ++mostMembers;
  }
};

// トークンの、lane の表のフィールドの値。
struct Members {
  uint32_t value[kMaxMembers];

  __device__ __forceinline__ Members(const LaneTable& table, const InputBytes& input, const InputRows& rows,
                                     Bounds& bounds) {
#pragma unroll
    for (int m = 0; m < kMaxMembers; ++m) {
      value[m] = m < table.mostMembers
                     ? input.bytes.data[bounds.index(rows.category + table.column[m], 1, input.bytes.limit)]
                     : 0u;
    }
  }

  // 表の行の番号。語彙の中にあることは、入力を書く側が確かめる。
  __device__ __forceinline__ int row(const LaneTable& table, Bounds& bounds) const {
    int entry = 0;
#pragma unroll
    for (int m = 0; m < kMaxMembers; ++m) {
      if (m < table.mostMembers) entry += static_cast<int>(value[m]) * table.stride[m];
    }
    (void)bounds.index(static_cast<size_t>(entry), 1, static_cast<size_t>(table.rows));
    return entry;
  }
};

// lane k（< 特徴の数）が持つ、特徴 k の読み元と列。特徴を持たない lane の値は 0。
struct LaneFeature {
  int kind;
  uint32_t column;

  __device__ __forceinline__ LaneFeature(const EmbeddingSpec& spec, int features, int lane) {
    const int source = spec.source[min(lane, kMaxDense - 1)];
    kind = lane < features ? source >> 16 : -1;
    column = static_cast<uint32_t>(source & 0xffff);
  }

  __device__ __forceinline__ bool from(DenseSource source) const { return kind == static_cast<int>(source); }

  // 特徴のビットを読む。読み元ごとに別のレジスタへ読む（1 つの変数に読むと 3 つの読み込みが同じレジスタにまとまり、読み込みのたびに前の結果を
  // 待つ）。lane の読み元は 1 つなので、論理和が読んだ値になる。
  struct Bits {
    uint32_t flag = 0;
    uint32_t scalar = 0;
    uint32_t exact = 0;
  };
  __device__ __forceinline__ Bits read(const InputBytes& input, const InputRows& rows, Bounds& bounds) const {
    Bits bits;
    const uint8_t* bytes = input.bytes.data;
    if (from(DenseSource::kFlag)) {
      bits.flag = bytes[bounds.index(rows.category + column, 1, input.bytes.limit)];
    }
    if (from(DenseSource::kScalar)) {
      bits.scalar =
          *reinterpret_cast<const uint16_t*>(bytes + bounds.index(rows.scalar + column * 2, 2, input.bytes.limit));
    }
    if (from(DenseSource::kExact)) {
      bits.exact =
          *reinterpret_cast<const uint32_t*>(bytes + bounds.index(rows.exact + column * 4, 4, input.bytes.limit));
    }
    return bits;
  }

  // 特徴の値。厳密な値は BF16 に丸めて使う。
  __device__ __forceinline__ float value(const Bits& read) const {
    const uint32_t bits = read.flag | read.scalar | read.exact;
    if (from(DenseSource::kScalar)) return bf16Float(static_cast<uint16_t>(bits));
    if (from(DenseSource::kExact)) return bf16Float(bf16Round(device::bits<float>(bits)));
    return static_cast<float>(bits);
  }
};

// 重みのバイト列の読み込み。row は行の先頭のバイト位置（ウェーブで一様）、column は lane ごとの位置。
class WeightBytes {
 public:
  __device__ __forceinline__ explicit WeightBytes(const Span<const uint8_t>& weights, Bounds& bounds)
      : resource_(device::boundedBuffer(weights.data, weights.limit)), limit_(weights.limit), bounds_(bounds) {}

  __device__ __forceinline__ u32x4 words(uint32_t row, uint32_t column) const {
    (void)bounds_.index(static_cast<size_t>(row) + column, 16, limit_);
    return device::loadWords(resource_, column, static_cast<int>(row));
  }
  __device__ __forceinline__ f32x4 floats(uint32_t row, uint32_t column) const {
    return device::bits<f32x4>(words(row, column));
  }
  // 続きの 8 個の FP32。
  __device__ __forceinline__ f32x8 line(uint32_t row, uint32_t column) const {
    const f32x4 low = floats(row, column);
    const f32x4 high = floats(row, column + 16);
    return f32x8{low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3]};
  }

 private:
  device::Buffer resource_;
  size_t limit_;
  Bounds& bounds_;
};

// 丸める前の埋め込みの 1/rms。IEEE の丸めの割り算・和・平方根・割り算で計算する（rsqrt の近似は使わない。CPU の参照実装と同じ値）。
template <int H, class Sums>
__device__ __forceinline__ float inverseRms(const Sums& sums, float epsilon) {
  constexpr int kPerLane = H / kWave;
  float square = 0.0f;
#pragma unroll
  for (int c = 0; c < kPerLane; ++c) square = fusedMultiplyAdd(sums[c], sums[c], square);
  return 1.0f / sqrtf(roundedAdd(waveSum(square) / static_cast<float>(H), epsilon));
}

// r·s + b を、積と和で 2 回丸めて計算する（CPU の参照実装と同じ式）。
__device__ __forceinline__ float scaleAdd(float r, float s, float b) { return roundedAdd(roundedMultiply(r, s), b); }

}  // namespace prism::embedding
