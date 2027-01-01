#pragma once

#include <limits>
#include <type_traits>

#include "training/device_lines.h"
#include "training/device_sum.h"
#include "backend/lane_transpose.h"
#include "backend/training_shared.h"
#include "inference/rule.h"
#include "training/linear_gradient.h"

namespace prism::PRISM_RULE::training {
namespace {

// 線形層 y = x·Wᵀ + b の重みとバイアスの勾配: dW[p, q] = Σ_t g[t, p]·x[t, q]、db[p] = Σ_t g[t, p]。g・x は BF16、積の累積は FP32。入力の平均
// Σ_t x[t, q] / 行の数 も、同じ読み込みから求められる。
//
// ワークグループは、出力の Outputs × Inputs のブロック 1 つと、続きのトークン shape.span 個を受け持ち、ウェーブはブロックを 64 × 64 までに分けて C の
// フラグメント 16 個までを持つ。タイルの積和の A・B のフラグメントは K の向き（トークン）に連続していなければならないので、32 トークンずつ、行と列を入れ替えて
// 共有メモリに置く。続きの 8 トークンの同じ 8 成分を読んだ 8 lane が、隣の lane と 2 トークンずつ持ち寄り、成分 1 つの 2 トークンごとに書く。共有メモリは
// 2 面を交互に使い、次の 32 トークンの読み込みを積和の裏で進める。その次の 32 トークンの位置も先に求め、位置の表を引く待ち時間も隠す。
//
// 受け持ちの和は、書き先の値へアトミックに足す（足す順は決まらないので、下の桁は回ごとに変わる）。
constexpr int kGradientTokens = 32;                                        // 1 歩で足すトークンの数
constexpr int kGradientOctets = kGradientTokens / 8;                       // 1 歩の中の、続きの 8 トークンの組の数
constexpr int kGradientTile = 64;                                          // ウェーブ 1 つが受け持つ p と q の数の上限
constexpr int kGradientRowBytes = 2 * kGradientTokens * sizeof(uint16_t);  // 共有メモリの 1 行。2 面が 1 行に並ぶ
constexpr int kGradientBlock = 256;                                        // ブロックの幅の上限

// 行の読み方の width は、1 行から続けて読める成分の数で、求める行列の幅より広くてもよい。kRun は、成分の位置が続いている幅で、ウェーブの lane の数より
// 狭ければ、lane ごとに 8 成分の位置を求める。
//
// トークンの行を続けて並べた配列 [トークン, width]。
struct DenseRows {
  static constexpr int kRun = kGradientBlock;
  Span<const uint16_t> array;
  int width;

  __device__ __forceinline__ size_t at(int token, int column) const {
    return static_cast<size_t>(token) * width + column;
  }
};

// 幅 stride の行を続けて並べた配列 [トークン, stride] の、始めの成分を読む。行の終わりより後には、次の行の値が入る。配列の後に、width 個の余白が要る。
struct MarginRows {
  static constexpr int kRun = kGradientBlock;
  static constexpr int width = kGradientTile;
  Span<const uint16_t> array;
  int stride;

  __device__ __forceinline__ size_t at(int token, int column) const {
    return static_cast<size_t>(token) * stride + column;
  }
};

// 固定のトークンの並び [行, fixed, width] の、first 番目から続く kTiles 個の牌だけを続けて読む。
struct TileRows {
  static constexpr int kRun = kGradientBlock;
  Span<const uint16_t> array;
  int fixed, first, width;

  __device__ __forceinline__ size_t at(int token, int column) const {
    const int row = token / kTiles;
    return static_cast<size_t>(row * fixed + first + token - row * kTiles) * width + column;
  }
};

// 固定のトークンの並び [行, fixed, width] の、行ごとに first 番目から続く perRow 個だけを続けて読む。
struct FixedRows {
  static constexpr int kRun = kGradientBlock;
  Span<const uint16_t> array;
  int fixed, first, perRow, width;

  __device__ __forceinline__ size_t at(int token, int column) const {
    const int row = token / perRow;
    return static_cast<size_t>(row * fixed + first + token - row * perRow) * width + column;
  }
};

template <class Gradient, class Input>
struct LinearGradientArgs {
  LinearGradientShape shape;
  Gradient gradient;
  Input input;
  Span<float> weight;
  Span<float> bias;
  Span<float> center;
};

// 幅 width のブロックのうち、ウェーブ 1 つが受け持つ成分の数。
constexpr int gradientPart(int width) { return width < kGradientTile ? width : kGradientTile; }

// ブロックを受け持つスレッドの数。
constexpr int gradientThreads(int outputs, int inputs) {
  return outputs / gradientPart(outputs) * (inputs / gradientPart(inputs)) * kWave;
}

// 行は、ブロックの出力の成分と、それに続く入力の成分。
template <int Outputs, int Inputs>
struct alignas(16) GradientShared {
  char rows[Outputs + Inputs][kGradientRowBytes];
};

// 共有メモリの行 row の、始めの塊の位置（バイト）。行は続きの 8 トークン（16 バイト）の塊 8 つで、塊 part の位置は、これと 16·part の xor。
__device__ __forceinline__ uint32_t gradientRow(int row) {
  return static_cast<uint32_t>(row * kGradientRowBytes + (row % 8 ^ row / 8 % 2 * 2) * 16);
}

// 成分 component を置く行。奇数番目のタイルでは、続きの 4 行どうしを入れ替える。16 バイトずつの読み出しは 8 lane ごとに、4 バイトずつの書き込みは 32 lane
// ごとに進み、この並びでは、どちらも、同時に進む lane の全てが別々の bank に当たる。
constexpr __device__ __forceinline__ int gradientLine(int component) {
  return component ^ component / kMatrixTile % 2 * 4;
}

// 位置 place（gradientRow と塊の位置の xor）から rows 行だけ後の行の、続きの 16 トークンの値。
__device__ __forceinline__ Bf16Fragment gradientFragment(const char* shared, uint32_t place, int rows) {
  const int at = rows * kGradientRowBytes;
  return sharedFragment<Bf16Fragment>(*reinterpret_cast<const u32x4*>(shared + place + at),
                                      *reinterpret_cast<const u32x4*>(shared + (place ^ 16u) + at));
}

// 相方の lane（lane ^ Distance）と、2 値を 1 つずつ受け持って、受け持つ値の、2 つの lane の和を求める。上の lane が second を受け持つ。
template <int Distance>
__device__ __forceinline__ float shareSums(float first, float second, int lane) {
  const bool upper = (lane & Distance) != 0;
  const uint32_t given = __float_as_uint(upper ? first : second);
  return (upper ? second : first) + __uint_as_float(chooseLanes<Distance>(given, given, 0u));
}

// トークン token の成分 first〜first + 7 を、成分ごとに読む。行の終わりより後の成分には、行の最後の値が入る。
template <class Rows>
__device__ __forceinline__ u32x4 loadRowEnd(const Rows& rows, int token, int first, Bounds& bounds) {
  uint32_t parts[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    parts[i] = rows.array.data[bounds.index(rows.at(token, min(first + i, rows.width - 1)), 1, rows.array.limit)];
  }
  return u32x4{parts[0] | parts[1] << 16, parts[2] | parts[3] << 16, parts[4] | parts[5] << 16,
               parts[6] | parts[7] << 16};
}

// ブロックの幅 Width の側の、1 スレッドの受け持ち。1 歩ごとに、1 トークンの 8 成分を kLoads 組読む。続きの 8 lane は、続きの 8 トークンの同じ成分を、
// ウェーブの 4 つの 8 lane は、続きの 32 成分を分け合う。
template <class Rows, int Width, int Waves>
struct GradientSide {
  static constexpr int kSpread = Waves / kGradientOctets * kWave;  // 組と次の組の、成分の間隔
  static constexpr int kLoads = Width / kSpread;
  static constexpr bool kScattered = Rows::kRun < kWave;
  static constexpr int kRuns = kScattered ? kLoads : Width > Rows::kRun ? Width / Rows::kRun : 1;
  static constexpr int kPart = Width > Rows::kRun ? Rows::kRun : Width;
  static_assert(Width % kSpread == 0, "the loads must cover the block exactly once");

  const Rows& rows;
  int width;  // 求める行列の幅
  int block;  // ブロックの始まりの成分
  int first;  // ウェーブの、始めの組の成分
  int lane;
  uint32_t at[kRuns];
  u32x4 next[kLoads];

  __device__ __forceinline__ GradientSide(const Rows& rows, int width, int block, int group, int lane)
      : rows(rows), width(width), block(block), first(block + group), lane(lane) {}

  // トークン token の、始めの組の位置を求める。
  __device__ __forceinline__ void locate(int token) {
#pragma unroll
    for (int r = 0; r < kRuns; ++r) {
      if constexpr (kScattered) {
        at[r] = static_cast<uint32_t>(rows.at(token, min(first + r * kSpread + lane / 8 * 8, rows.width - 8)));
        continue;
      }
      const int column = kRuns == 1 ? block : min(block + r * kPart, rows.width - kPart);
      at[r] = static_cast<uint32_t>(rows.at(token, column)) + static_cast<uint32_t>(first - block + lane / 8 * 8);
    }
  }

  // 先に求めた位置から、トークン token を読む。求める幅の外の成分には、どの値が入ってもよい（和の書き先を持たない）。
  __device__ __forceinline__ void load(int token, Bounds& bounds) {
    if constexpr (kScattered) {
#pragma unroll
      for (int i = 0; i < kLoads; ++i) {
        next[i] = *reinterpret_cast<const u32x4*>(rows.array.data + bounds.index(at[i], 8, rows.array.limit));
      }
      return;
    }
    if (block + Width <= rows.width) {
#pragma unroll
      for (int i = 0; i < kLoads; ++i) next[i] = loadRun(i, bounds);
      return;
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int column = first + i * kSpread;
      if (column + kWave <= rows.width) {
        next[i] = loadRun(i, bounds);
      } else if (column < width) {
        // ループの外へ出させない（組の数だけのレジスタを、最後まで持ち続ける）。
        int part = lane / 8 * 8;
        opaque(part);
        next[i] = loadRowEnd(rows, token, column + part, bounds);
      } else {
        next[i] = u32x4{0u, 0u, 0u, 0u};
      }
    }
  }

  // 読んだ値を、トークンが範囲の中にある lane だけに残す。
  __device__ __forceinline__ void keep(bool inside) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) next[i] = inside ? next[i] : u32x4{0u, 0u, 0u, 0u};
  }

  // 読んだ値を、隣の lane と、成分ごとの続きの 2 トークンにまとめて、共有メモリの lines に置く。places は、始めの組の、成分 2 つごとの位置。summed なら、
  // まとめた 2 トークンの和を sums に足す。
  __device__ __forceinline__ void store(char* lines, const uint32_t (&places)[4], bool summed,
                                        float (&sums)[kLoads][4]) const {
    const uint32_t select = neighborSelect(lane);
    uint32_t tokens[kLoads][4];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t word = next[i][w];
        tokens[i][w] = joinNeighbors(word, select);
        *reinterpret_cast<uint32_t*>(lines + places[w] + i * kSpread * kGradientRowBytes) = tokens[i][w];
      }
    }
    if (!summed) return;
    const bf16x2 ones = asPair(0x3f803f80u);
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        sums[i][w] = dotPair(asPair(tokens[i][w]), ones, sums[i][w]);
        // ここで足させる。積和の後へ遅らせると、足す値と和の両方を、積和の間も持ち続ける。
        opaque(sums[i][w]);
      }
    }
  }

  // 成分ごとの和に scale を掛けて、書き先に足す。範囲の外の成分は書かない。
  __device__ __forceinline__ void addSums(const Span<float>& target, const float (&sums)[kLoads][4], float scale,
                                          Bounds& bounds) const {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int column = first + lane + i * kSpread;
      const float low = shareSums<2>(sums[i][0], sums[i][1], lane), high = shareSums<2>(sums[i][2], sums[i][3], lane);
      const float sum = shareSums<4>(low, high, lane);
      if (column < width) {
        addGlobal(target.data + bounds.index(column, 1, target.limit), sum * scale);
      }
    }
  }

 private:
  // 先に求めた位置から、i 番目の組の、続きの 8 成分を読む。
  __device__ __forceinline__ u32x4 loadRun(int i, Bounds& bounds) const {
    const int offset = i * kSpread % kPart;
    const uint32_t start = at[i * kSpread / kPart];
    const char* line = reinterpret_cast<const char*>(rows.array.data);
    return *reinterpret_cast<const u32x4*>(
        line + static_cast<uint32_t>(2 * bounds.index(start, offset + 8, rows.array.limit)) + 2 * offset);
  }
};

template <int Outputs, int Inputs, bool Bias, bool Center, class Gradient, class Input>
__global__ __launch_bounds__(gradientThreads(Outputs, Inputs)) void linearGradientKernel(
    LinearGradientArgs<Gradient, Input> args) {
  constexpr int kWaves = gradientThreads(Outputs, Inputs) / kWave;
  static_assert(sizeof(GradientShared<Outputs, Inputs>) <= device::kStaticSharedBytes,
                "the block exceeds the static shared memory of the device");
  static_assert(kWaves % kGradientOctets == 0, "the waves must cover the tokens exactly once");
  __shared__ GradientShared<Outputs, Inputs> shared;

  const LinearGradientShape shape = args.shape;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = uniform(tid / kWave);
  const int column = fragmentColumnOfLane(lane);
  const int half = fragmentParityOfLane(lane);
  const int firstOutput = blockIdx.x * Outputs;
  const int firstInput = blockIdx.y * Inputs;
  const int begin = blockIdx.z * shape.span;
  const int rows = min(shape.rows, begin + shape.span);
  const int steps = (rows - begin + kGradientTokens - 1) / kGradientTokens;
  // バイアスの和は q の先頭の、入力の和は p の先頭のブロックだけが求める。
  const bool biased = Bias && firstInput == 0;
  const bool centered = Center && firstOutput == 0;
  Bounds bounds;

  // 読み込みでは、ウェーブは 32 トークンのうちの続きの 8 トークンを受け持つ。
  const int octet = wave % kGradientOctets;
  const int group = wave / kGradientOctets * kWave;
  const int own = begin + 8 * octet + lane % 8;
  GradientSide<Gradient, Outputs, kWaves> gradient(args.gradient, shape.outputs, firstOutput, group, lane);
  GradientSide<Input, Inputs, kWaves> input(args.input, shape.inputs, firstInput, group, lane);
  auto locate = [&](int step) {
    const int token = min(own + step * kGradientTokens, rows - 1);
    gradient.locate(token);
    input.locate(token);
  };
  // 先に求めた位置から、step 番目の 32 トークンを読む。
  auto load = [&](int step) {
    const int token = own + step * kGradientTokens;
    gradient.load(min(token, rows - 1), bounds);
    input.load(min(token, rows - 1), bounds);
    if (begin + (step + 1) * kGradientTokens > rows) {
      gradient.keep(token < rows);
      input.keep(token < rows);
    }
  };

  // 積和では、ウェーブはブロックの中の kOutputPart × kInputPart（行列の行 p0〜、列 q0〜）を受け持つ。
  constexpr int kOutputPart = gradientPart(Outputs), kInputPart = gradientPart(Inputs);
  constexpr int kOutputTiles = kOutputPart / kMatrixTile, kInputTiles = kInputPart / kMatrixTile;
  const int blockOutput = kOutputPart * (wave % (Outputs / kOutputPart));
  const int blockInput = kInputPart * (wave / (Outputs / kOutputPart));
  const int p0 = firstOutput + blockOutput, q0 = firstInput + blockInput;
  const bool covered = p0 < shape.outputs && q0 < shape.inputs;
  const uint32_t outputPlace = gradientRow(blockOutput + column);
  const uint32_t inputPlace = gradientRow(Outputs + blockInput + column);
  // 読み込みで書く、始めの組の、成分 2 つごとの位置。
  uint32_t ownPlaces[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int line = gradientLine(group + lane / 8 * 8 + 2 * w + lane % 2);
    ownPlaces[w] = (gradientRow(line) ^ static_cast<uint32_t>(16 * octet)) + lane % 8 / 2 * sizeof(uint32_t);
  }
  char* const lines = &shared.rows[0][0];

  locate(0);
  load(0);
  locate(1);
  SumFragment sum[kOutputTiles][kInputTiles] = {};
  float bias[decltype(gradient)::kLoads][4] = {}, center[decltype(input)::kLoads][4] = {};
  const auto sideOf = [](int step) { return (step & 1) * static_cast<uint32_t>(kGradientRowBytes / 2); };
  // 読んだ step 番目の 32 トークンを共有メモリに置き、次の 32 トークンを読み始める。
  auto advance = [&](int step) {
    uint32_t places[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) places[w] = ownPlaces[w] ^ sideOf(step);
    gradient.store(lines, places, biased, bias);
    input.store(lines + Outputs * kGradientRowBytes, places, centered, center);
    if (step + 1 < steps) {
      load(step + 1);
      locate(step + 2);
    }
  };
  if (kStoresBetweenProducts && steps > 0) advance(0);
  for (int step = 0; step < steps; ++step) {
    const uint32_t side = sideOf(step);
    if (!kStoresBetweenProducts) advance(step);
    shareLocalWrites();
    // 待ち合わせの後は、もう片方の面をどのウェーブも読まない。
    const bool ahead = kStoresBetweenProducts && step + 1 < steps;
    if (!covered) {
      if (ahead) advance(step + 1);
      continue;
    }
#pragma unroll
    for (int k = 0; k < kGradientTokens; k += kMatrixTile) {
      if (k == kGradientTokens / 2 && ahead) advance(step + 1);
      const uint32_t part = side + k * static_cast<uint32_t>(sizeof(uint16_t));
      Bf16Fragment a[kOutputTiles];
#pragma unroll
      for (int i = 0; i < kOutputTiles; ++i) a[i] = gradientFragment(lines, outputPlace ^ part, i * kMatrixTile);
#pragma unroll
      for (int j = 0; j < kInputTiles; ++j) {
        const Bf16Fragment b = gradientFragment(lines, inputPlace ^ part, j * kMatrixTile);
#pragma unroll
        for (int i = 0; i < kOutputTiles; ++i) sum[i][j] = mma(a[i], b, sum[i][j]);
        scheduleBoundary();
      }
    }
  }

  // C のフラグメントの要素 v は、共有メモリの行 2v + half に置いた成分 p と、行 column に置いた成分 q の値。
  const auto addTile = [&](auto inside) {
    Lines<float> line(args.weight.data + static_cast<size_t>(p0) * shape.inputs + q0, 2 * shape.inputs);
    const int columns[2] = {gradientLine(column), gradientLine(kMatrixTile + column) - kMatrixTile};
#pragma unroll
    for (int i = 0; i < kOutputTiles; ++i) {
      f32x8 own[kInputTiles];
#pragma unroll
      for (int j = 0; j < kInputTiles; ++j) own[j] = f32x8(sum[i][j]);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const int p = p0 + i * kMatrixTile + accumulatorRow(v, half);
#pragma unroll
        for (int j = 0; j < kInputTiles; ++j) {
          if (decltype(inside)::value || (p < shape.outputs && q0 + j * kMatrixTile + columns[j % 2] < shape.inputs)) {
            addGlobal((float*)line.at(half * shape.inputs + columns[j % 2], j * kMatrixTile), own[j][v ^ i % 2 * 2]);
          }
        }
        line.advance();
      }
    }
  };
  if (p0 + kOutputPart <= shape.outputs && q0 + kInputPart <= shape.inputs) {
    addTile(std::true_type{});
  } else if (covered) {
    addTile(std::false_type{});
  }
  if (biased) {
    gradient.addSums(args.bias, bias, 1.0f, bounds);
  }
  if (centered) {
    input.addSums(args.center, center, 1.0f / static_cast<float>(shape.averaged), bounds);
  }
  bounds.trap();
}

// トークンを分ける束の長さ。時間を 32 トークンの歩の数で数え、最も短い長さを選ぶ。units 個の計算ユニット（の対）は、held 組までを同時に計算し、
// 時間は受け持つ歩の数の合計で決まると見る。組の入れ替わりを 10 歩、最後に残る組の遅れを束の 1/4 と見込む。
inline int gradientSpan(int rows, int blocks, int units, int held) {
  constexpr int kLeast = 4, kMost = 128;
  int best = kLeast;
  float shortest = std::numeric_limits<float>::infinity();
  for (int steps = kLeast; steps <= kMost; ++steps) {
    const int tokens = steps * kGradientTokens;
    const int groups = blocks * ((rows + tokens - 1) / tokens);
    const int share = (groups + units - 1) / units;
    const float time = static_cast<float>(share * steps + 10 * ((share + held - 1) / held)) + 0.25f * steps;
    if (time < shortest) {
      shortest = time;
      best = steps;
    }
  }
  return best * kGradientTokens;
}

// 重みの勾配を求める。
template <int Outputs, int Inputs, bool Bias, bool Center = false, class Gradient, class Input>
void launchLinearGradient(LinearGradientArgs<Gradient, Input> args, gpu::Stream stream) {
  const int blockOutputs = (args.shape.outputs + Outputs - 1) / Outputs;
  const int blockInputs = (args.shape.inputs + Inputs - 1) / Inputs;
  constexpr int kThreads = gradientThreads(Outputs, Inputs);
  static const int held = gpu::heldGroups(linearGradientKernel<Outputs, Inputs, Bias, Center, Gradient, Input>,
                                          kThreads, sizeof(GradientShared<Outputs, Inputs>));
  args.shape.span = gradientSpan(args.shape.rows, blockOutputs * blockInputs, gpu::computeUnits(), held);
  if (args.shape.averaged == 0) args.shape.averaged = args.shape.rows;
  const int count = (args.shape.rows + args.shape.span - 1) / args.shape.span;
  linearGradientKernel<Outputs, Inputs, Bias, Center>
      <<<dim3(blockOutputs, blockInputs, count), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace
}  // namespace prism::PRISM_RULE::training
