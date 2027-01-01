#pragma once

#include "training/board_sets.h"
#include "training/layer_tiles.h"

namespace prism::PRISM_RULE::training {
namespace {

// 左に重みを、右に値の行を置く積和の部品。重みは、フラグメントの順の写し。lane & 15 が値の行に、積の結果の要素 v が列のタイルの 8·half + v 番目の出力に
// なるので、続きの 8 出力をまとめて読み書きできる。

// lane が重みの写しから読む、列のタイルの中の出力。
__device__ __forceinline__ int weightLine(int column) { return column % 2 * 8 + column / 2; }

// ウェーブが、16 トークンの行を、lane が 1 トークンずつ受け持つ並びと、1 命令で行の続きを読み書きする並び（RowItem）の間で入れ替えるための、共有メモリの
// 場所。全体メモリの行は、後の並びで読み書きする。8 成分ずつの位置をトークンの番号だけずらすので、どちらの並びでも、続く 8 lane の番地は違うバンクになる。
template <int Octets>
struct alignas(16) TurnedRows {
  static_assert(Octets % 8 == 0);
  uint16_t values[kMatrixTile * Octets * 8];

  __device__ __forceinline__ uint16_t* at(int token, int octet) {
    return values + (token * Octets + octet / 8 * 8 + (octet + token) % 8) * 8;
  }
};

// 1 行 Octets 個ずつの 8 成分を、16 トークンの分だけ行の順に続けて並べた物の、pass 番目の 1 命令で lane が受け持つ所。
template <int Octets>
struct RowItem {
  static_assert(kMatrixTile * Octets % kWave == 0);
  static constexpr int kPasses = kMatrixTile * Octets / kWave;
  int token, octet;

  __device__ __forceinline__ RowItem(int pass, int lane)
      : token((pass * kWave + lane) / Octets), octet((pass * kWave + lane) % Octets) {}
};

// 16 トークンの、1 行 Octets 個ずつの 8 成分を全体メモリから読み、並びを入れ替える。read(token, octet) が 8 成分を読む。Held 個ずつ共有メモリに置くたびに、
// take(first, count) が、turned から、lane の行の first 番目から count 個を取り出す。
template <int Octets, int Held, class Read, class Take>
__device__ __forceinline__ void turnRows(TurnedRows<Held>& turned, const TileThread& at, const Read& read,
                                         const Take& take) {
  constexpr int kParts = (Octets + Held - 1) / Held, kCount = Octets / kParts;
  static_assert(kParts * kCount == Octets);
  using Item = RowItem<kCount>;
  u32x4 rows[kParts][Item::kPasses];
#pragma unroll
  for (int part = 0; part < kParts; ++part) {
#pragma unroll
    for (int pass = 0; pass < Item::kPasses; ++pass) {
      const Item item(pass, at.lane);
      rows[part][pass] = read(item.token, part * kCount + item.octet);
    }
  }
  device::scheduleLoads();
#pragma unroll
  for (int part = 0; part < kParts; ++part) {
#pragma unroll
    for (int pass = 0; pass < Item::kPasses; ++pass) {
      const Item item(pass, at.lane);
      storeVector(turned.at(item.token, item.octet), rows[part][pass]);
    }
    __syncwarp();
    take(part * kCount, kCount);
    __syncwarp();
  }
}

// lane の行の元の値 own を RMSNorm に通した物を line に置き、1/rms を返す。上と下の半分の lane は、同じ行の 8 成分の組を 1 つおきに（own[i] は
// 2i + half 番目）計算して、入れ替える。
template <int Octets>
__device__ __forceinline__ float normalizeLine(u32x4 (&line)[Octets], const u32x4 (&own)[Octets / 2],
                                               const Span<const float>& gain, float epsilon, const TileThread& at,
                                               Bounds& bounds) {
  constexpr int kHalf = Octets / 2;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kHalf; ++i) {
#pragma unroll
    for (int w = 0; w < 4; ++w) sum = dotPair(asPair(own[i][w]), asPair(own[i][w]), sum);
  }
  const float r = inverseSqrt(matrix::meanPlusEpsilon<8 * Octets>(sum + swapHalves(sum), epsilon));
#pragma unroll
  for (int i = 0; i < kHalf; ++i) {
    const u32x4 part = normalizedVector(own[i], gain, 8 * (2 * i + at.half), r, bounds);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t mine = part[w], other = swapHalves(mine);
      line[2 * i][w] = at.half == 0 ? mine : other;
      line[2 * i + 1][w] = at.half == 0 ? other : mine;
    }
    device::scheduleLoads();
  }
  return r;
}

// lane ごとに持つトークンの値を、RowItem<8> の pass 番目の lane が受け持つトークンの値に直す。
__device__ __forceinline__ float itemValue(float value, int pass, int lane) {
  float values[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = device::bits<float>(device::laneWord(device::bits<uint32_t>(value), 4 * pass + i));
  }
  return lane < 16 ? (lane < 8 ? values[0] : values[1]) : (lane < 24 ? values[2] : values[3]);
}

// 行の射影。values は、lane の行の 16 成分ずつの値。列のタイル 0〜tiles - 1 について、積の前に begin(tile) を呼び、積を store(tile, 積) に渡す。重みは、
// 次の列のタイルへ移る所でも途切れないように、続けて先に読む。tiles は、続けて展開する数 Unrolled の倍数。
template <int Unrolled = 1, int Steps, class Begin, class Store>
__device__ __forceinline__ void projectLine(const Bf16Fragment (&values)[Steps], const tile::FragmentWeights& weight,
                                            int tiles, const Begin& begin, const Store& store, Bounds& bounds) {
  // 先読みを 2 ステップ先に保ち、展開した部分の終わりで先頭に戻る。三麻の河の出口は 5 ステップ。
  constexpr int kAhead = 2, kNext = (Steps - 1 + kAhead) / Steps;
  constexpr int kRing = Unrolled * Steps % 4 == 0 ? 4 : Steps == 5 ? 5 : 3;
  static_assert(Unrolled * Steps % kRing == 0);
  const auto baseOf = [&](int tile) { return tile::fragmentBase<Steps>(weight, tile < tiles ? tile : 0, 0, bounds); };
  Bf16Fragment ring[kRing];
#pragma unroll
  for (int step = 0; step < kAhead; ++step) {
    ring[step] = matrix::fragmentAt(weight, baseOf(step / Steps) + step % Steps * tile::kFragmentBytes);
  }
#pragma unroll 1
  for (int first = 0; first < tiles; first += Unrolled) {
#pragma unroll
    for (int i = 0; i < Unrolled; ++i) {
      const int tile = first + i;
      int base[kNext + 1];
#pragma unroll
      for (int next = 0; next <= kNext; ++next) base[next] = baseOf(tile + next);
      begin(tile);
      SumFragment product = {};
      opaque(product);
#pragma unroll
      for (int step = 0; step < Steps; ++step) {
        const int now = i * Steps + step, ahead = step + kAhead;
        ring[(now + kAhead) % kRing] =
            matrix::fragmentAt(weight, base[ahead / Steps] + ahead % Steps * tile::kFragmentBytes);
        device::scheduleLoads();
        product = mma(ring[now % kRing], values[step], product);
        device::scheduleLoads();
      }
      opaque(product);
      store(tile, f32x8(product));
    }
  }
}

constexpr int kTurned = 16;  // 並びを入れ替える時に、1 度に共有メモリへ置く、1 行の 8 成分の組の数
constexpr int kPartTiles = 4,
              kPartOctets = 2 * kPartTiles;  // 続けて読み書きする行の一部の、列のタイルと、8 成分の組の数
using PartItem = RowItem<kPartOctets>;

// 行の射影の値を、1 命令で行の続きを読み書きする並びに直して渡す。続く kPartTiles 個の列のタイルごとに、積の前に begin(pass, item, column) を、積の
// 後に store(pass, item, column, 値) を呼ぶ。column は、item が受け持つ 8 成分の始めの列。finish(column, 積) は、積の 8 成分を丸めた値を返す。
template <int Steps, class Begin, class Finish, class Store>
__device__ __forceinline__ void projectRows(const Bf16Fragment (&values)[Steps], const tile::FragmentWeights& weight,
                                            int tiles, TurnedRows<kTurned>& turned, const TileThread& at,
                                            const Begin& begin, const Finish& finish, const Store& store,
                                            Bounds& bounds) {
  projectLine(
      values, weight, tiles,
      [&](int tile) {
        if (tile % kPartTiles != 0) return;
#pragma unroll
        for (int pass = 0; pass < PartItem::kPasses; ++pass) {
          const PartItem item(pass, at.lane);
          begin(pass, item, tile * kMatrixTile + 8 * item.octet);
        }
      },
      [&](int tile, const f32x8& product) {
        const int part = tile % kPartTiles, first = (tile - part) * kMatrixTile, octet = 2 * part + at.half;
        storeVector(turned.at(at.column, octet), finish(first + 8 * octet, product));
        if (part + 1 < kPartTiles && tile + 1 < tiles) return;
        __syncwarp();
#pragma unroll
        for (int pass = 0; pass < PartItem::kPasses; ++pass) {
          const PartItem item(pass, at.lane);
          const u32x4 row = loadVector(turned.at(item.token, item.octet));
          if (item.octet < 2 * (part + 1)) store(pass, item, first + 8 * item.octet, row);
        }
        __syncwarp();
      },
      bounds);
}

// 正規化した入力の射影の、入力の勾配。始めが place(token) の行の、gradient に (lowered·W)·gain − source·scale を足す。lowered と scale は lane の行の
// 値。inside(token) でない行は書かない。
template <int Steps, class Place, class Inside>
__device__ __forceinline__ void addInputGradient(const Bf16Fragment (&lowered)[Steps],
                                                 const tile::FragmentWeights& weight, const Span<const float>& gain,
                                                 float scale, const Span<const uint16_t>& source,
                                                 const Span<uint16_t>& gradient, const Place& place,
                                                 const Inside& inside, TurnedRows<kTurned>& turned,
                                                 const TileThread& at, Bounds& bounds) {
  constexpr int kPasses = PartItem::kPasses;
  static_assert(2 * kPartOctets <= kTurned);
  const Span<const uint16_t> gradients{gradient.data, gradient.limit};
  float scales[kPasses];
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) scales[pass] = itemValue(scale, pass, at.lane);
  u32x4 units[kPasses], later[kPasses];
  float gains[8] = {};
  projectLine<kPartTiles>(
      lowered, weight, static_cast<int>(gain.limit) / kMatrixTile,
      [&](int tile) {
        if (tile % kPartTiles != 0) return;
        const int first = tile * kMatrixTile;
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
          const PartItem item(pass, at.lane);
          const uint32_t from = place(item.token) + first + 8 * item.octet;
          units[pass] = loadResult(source, from, bounds);
          later[pass] = loadResult(gradients, from, bounds);
        }
        loadRows(*placeOf<float[8]>(gain, first + 8 * (at.lane % kPartOctets), bounds), gains);
      },
      [&](int tile, const f32x8& product) {
        const int part = tile % kPartTiles, octet = 2 * part + at.half;
        *reinterpret_cast<f32x4*>(turned.at(at.column, octet)) = f32x4{product[0], product[1], product[2], product[3]};
        *reinterpret_cast<f32x4*>(turned.at(at.column, kPartOctets + octet)) =
            f32x4{product[4], product[5], product[6], product[7]};
        if (part + 1 < kPartTiles) return;
        const int first = (tile - part) * kMatrixTile;
        __syncwarp();
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
          const PartItem item(pass, at.lane);
          const f32x4 low = *reinterpret_cast<const f32x4*>(turned.at(item.token, item.octet));
          const f32x4 high = *reinterpret_cast<const f32x4*>(turned.at(item.token, kPartOctets + item.octet));
          float unit[8], values[8];
          unpack8(units[pass], unit);
          unpack8(later[pass], values);
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const float change = v < 4 ? low[v % 4] : high[v % 4];
            values[v] += fusedMultiplyAdd(change, gains[v], -unit[v] * scales[pass]);
          }
          const RoundedVector rounded(values);
          if (inside(item.token)) {
            storeResult(gradient, place(item.token) + first + 8 * item.octet, rounded, bounds);
          }
        }
        __syncwarp();
      },
      bounds);
}

// 行のタイルの積和。sum[m][j] に、行のタイル m と、重みの写しの列のタイル j の、ステップ first から Steps 個の積を足す。value(m, i) は、行のタイル m の
// lane の行の、i 番目の 16 成分。
template <int Rows, int Tiles, int Steps, class Value>
__device__ __forceinline__ void multiplyValues(SumFragment (&sum)[Rows][Tiles], const tile::FragmentWeights& weight,
                                               int first, const Value& value, Bounds& bounds) {
  constexpr int kAhead = Steps < 2 ? Steps : 2, kRing = kAhead + 1;
  int base[Tiles];
  Bf16Fragment ahead[kRing][Tiles], next[Rows];
#pragma unroll
  for (int j = 0; j < Tiles; ++j) base[j] = tile::fragmentBase<Steps>(weight, j, first, bounds);
  const auto load = [&](int step) {
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
      ahead[step % kRing][j] = matrix::fragmentAt(weight, base[j] + step * tile::kFragmentBytes);
    }
  };
#pragma unroll
  for (int step = 0; step < kAhead; ++step) load(step);
#pragma unroll
  for (int m = 0; m < Rows; ++m) next[m] = value(m, 0);
#pragma unroll
  for (int step = 0; step < Steps; ++step) {
    if (step + kAhead < Steps) load(step + kAhead);
    device::scheduleLoads();
#pragma unroll
    for (int m = 0; m < Rows; ++m) {
      const Bf16Fragment now = next[m];
      if (step + 1 < Steps) next[m] = value(m, step + 1);
#pragma unroll
      for (int j = 0; j < Tiles; ++j) sum[m][j] = mma(ahead[step % kRing][j], now, sum[m][j]);
      device::scheduleLoads();
    }
  }
  materialize(sum);
}

// 組ごとに GroupColumns 列の値が並ぶ行の、ステップ step の 16 成分。octet(place, part) は、組の場所 place の part 番目の 8 成分。Groups 個より後は 0。
template <int GroupColumns, int Groups, class Octet>
__device__ __forceinline__ Bf16Fragment groupValues(int step, const Octet& octet) {
  constexpr int kParts = GroupColumns / 8;
  const int low = 2 * step, high = low + 1;
  const u32x4 first = octet(low / kParts, low % kParts);
  const u32x4 second = high < Groups * kParts ? octet(high / kParts, high % kParts) : u32x4{0u, 0u, 0u, 0u};
  return rowFragment<Bf16Fragment>(first, second);
}

}  // namespace
}  // namespace prism::PRISM_RULE::training
