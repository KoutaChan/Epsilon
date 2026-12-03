#include "board_mixing.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "inference_device.h"
#if !defined(__HIPCC__)
#include <mma.h>
#endif

namespace prism::board {
namespace {
constexpr int kThreads = 128;
constexpr int kTile = 16;
enum class Output { kPlain, kResidual, kRelu, kFolded };

void checkLaunch() { PRISM_GPU(gpu::lastError()); }

__device__ float unpack(uint16_t v) { return __uint_as_float(unsigned(v) << 16); }
__device__ uint16_t pack(float f) {
  unsigned u = __float_as_uint(f);
  return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

__global__ void rmsKernel(const uint16_t* x, const float* gain, float epsilon, int width, uint16_t* out) {
  __shared__ float sums[kThreads];
  size_t at = size_t(blockIdx.x) * width;
  int lane = threadIdx.x;
  float sum = 0;
  for (int c = lane; c < width; c += kThreads) {
    float v = unpack(x[at + c]);
    sum = fmaf(v, v, sum);
  }
  sums[lane] = sum;
  __syncthreads();
  for (int step = kThreads / 2; step; step /= 2) {
    if (lane < step) sums[lane] += sums[lane + step];
    __syncthreads();
  }
  float inverse = rsqrtf(sums[0] / width + epsilon);
  for (int c = lane; c < width; c += kThreads) out[at + c] = pack(unpack(x[at + c]) * inverse * gain[c]);
}

__device__ void store(float value, int r, int c, int width, int stride, const float* bias, Output kind,
                      uint16_t* dest) {
  uint16_t bits = pack(value + (bias ? bias[c] : 0.0f));
  size_t i = size_t(r) * stride + c;
  switch (kind) {
    case Output::kFolded: {
      int a = width / 3;
      i = size_t(r) * stride + (c % a / 32) * 96 + (c / a) * 32 + c % 32;
      break;
    }
    case Output::kResidual:
      bits = pack(unpack(dest[i]) + unpack(bits));
      break;
    case Output::kRelu:
      bits = pack(fmaxf(0.0f, unpack(bits)));
      break;
    case Output::kPlain:
      break;
  }
  dest[i] = bits;
}

// タイルの端が欠けるときは有効な行を重ねて読み、はみ出した出力は書かない。
__global__ void linearKernel(const uint16_t* x, const uint16_t* weight, const float* bias, int rows, int inputs,
                             int outputs, int stride, Output kind, uint16_t* dest) {
  int lane = threadIdx.x % 32;
  int warp = threadIdx.x / 32;
  int r0 = blockIdx.y * kTile;
  int c0 = (blockIdx.x * (kThreads / 32) + warp) * kTile;
  if (c0 >= outputs) return;
#if defined(__HIPCC__)
  f32x8 acc{};
  int r = min(r0 + lane % 16, rows - 1);
  int c = min(c0 + lane % 16, outputs - 1);
  for (int k = 0; k < inputs; k += kTile) {
    acc = mma(fragment(x + size_t(r) * inputs + k), fragment(weight + size_t(c) * inputs + k), acc);
  }
  for (int i = 0; i < 8; i++) {
    int row = r0 + 2 * i + lane / 16;
    if (row < rows && c0 + lane % 16 < outputs) store(acc[i], row, c, outputs, stride, bias, kind, dest);
  }
#else
  namespace wm = nvcuda::wmma;
  __shared__ __align__(32) uint16_t tail[kThreads / 32][256];
  __shared__ __align__(32) uint16_t weightTail[kThreads / 32][256];
  __shared__ __align__(32) float result[kThreads / 32][256];
  wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
  wm::fill_fragment(acc, 0.0f);
  for (int k = 0; k < inputs; k += kTile) {
    const uint16_t* a = x + size_t(r0) * inputs + k;
    int lda = inputs;
    if (r0 + 16 > rows) {
      for (int i = lane; i < 256; i += 32) tail[warp][i] = x[size_t(min(r0 + i / 16, rows - 1)) * inputs + k + i % 16];
      __syncwarp();
      a = tail[warp];
      lda = 16;
    }
    wm::fragment<wm::matrix_a, 16, 16, 16, __nv_bfloat16, wm::row_major> left;
    wm::fragment<wm::matrix_b, 16, 16, 16, __nv_bfloat16, wm::col_major> right;
    wm::load_matrix_sync(left, reinterpret_cast<const __nv_bfloat16*>(a), lda);
    const uint16_t* b = weight + size_t(c0) * inputs + k;
    int ldb = inputs;
    if (c0 + 16 > outputs) {
      for (int i = lane; i < 256; i += 32)
        weightTail[warp][i] = weight[size_t(min(c0 + i / 16, outputs - 1)) * inputs + k + i % 16];
      __syncwarp();
      b = weightTail[warp];
      ldb = 16;
    }
    wm::load_matrix_sync(right, reinterpret_cast<const __nv_bfloat16*>(b), ldb);
    wm::mma_sync(acc, left, right, acc);
  }
  wm::store_matrix_sync(result[warp], acc, 16, wm::mem_row_major);
  __syncwarp();
  for (int i = lane; i < 256; i += 32) {
    int row = r0 + i / 16;
    int col = c0 + i % 16;
    if (row < rows && col < outputs) store(result[warp][i], row, col, outputs, stride, bias, kind, dest);
  }
#endif
}

void linear(const uint16_t* x, const uint16_t* w, const float* bias, int rows, int inputs, int outputs, uint16_t* out,
            Stream stream, Output kind = Output::kPlain, int stride = 0) {
  if (!rows) return;
  dim3 grid((outputs + 63) / 64, (rows + 15) / 16);
  linearKernel<<<grid, kThreads, 0, stream>>>(x, w, bias, rows, inputs, outputs, stride ? stride : outputs, kind, out);
  checkLaunch();
}

__device__ void rawInput(Shape s, const uint8_t* cols, int seats, int tile, uint16_t* out) {
  for (int i = 0; i < 4; i++) {
    out[i] = pack(cols[s.hand] > i);
    out[4 + i] = pack(cols[s.unseen] > i);
  }
  out[8] = pack((int(cols[s.dora]) - (tile == s.nuki)) * 0.25f);
  out[9] = pack(cols[s.red]);
  out[10] = pack(cols[s.green]);
  int next = kMeldChannel;
  for (int seat = 0; seat < seats; seat++) {
    int meld = cols[s.meld + seat];
    for (int kind = 0; kind < kMeldKinds; kind++) {
      if (s.meldKinds & (1 << kind)) out[next++] = pack(kind == kNuki ? (meld >> kind) * 0.25f : (meld >> kind) & 1);
    }
  }
}

__global__ void rawTiles(Shape s, const uint8_t* cols, int width, int seats, int tiles, uint16_t* out, int tokens) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < tokens) rawInput(s, cols + size_t(t) * width, seats, t % tiles, out + size_t(t) * s.channels);
}

__global__ void groupSums(const uint16_t* input, Neighbors neighbors, int tiles, int channels, int groups,
                          uint16_t* dest) {
  int row = blockIdx.x / tiles, query = blockIdx.x % tiles, group = blockIdx.y;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    float sum = 0;
    for (uint64_t members = neighbors.sets[neighbors.indices[query * groups + group]]; members;
         members &= members - 1) {
      int key = __ffsll(static_cast<long long>(members)) - 1;
      sum += unpack(input[(size_t(row) * tiles + key) * channels + c]);
    }
    dest[(size_t(blockIdx.x) * groups + group) * channels + c] = pack(sum);
  }
}
// 1 つのブロックが 1 行の全ての牌を受け持つ。途中の値は、段を別々に計算するときと同じ位置で BF16 に丸める
// （近傍の組ごとの和も 1 つずつ丸める）。
constexpr int kBoardHidden = 256;
constexpr int kBoardChannels = 64;
constexpr int kBoardGroups = 9;
constexpr int kWorkStride = kBoardHidden + 8;
constexpr int kChannelStride = kBoardChannels + 8;

__device__ float downLane(float x, int offset) {
#if defined(__HIPCC__)
  return __shfl_down(x, offset, 32);
#else
  return __shfl_down_sync(0xffffffff, x, offset);
#endif
}

__device__ float firstLane(float x) {
#if defined(__HIPCC__)
  return __shfl(x, 0, 32);
#else
  return __shfl_sync(0xffffffff, x, 0);
#endif
}

// 積の行を、書き先の同じ行に書く。
struct SameRows {
  __device__ int operator()(int row) const { return row; }
};

// 積の行は、全ての行の局、全ての席、全ての牌の順に並ぶトークンで、first 番目のトークンから数える。書き先はバッチの行の順。
struct RowMajor {
  int first, rows, seats, tiles;
  __device__ int operator()(int row) const {
    int token = first + row;
    int batchRow, position;
    if (token < rows) {
      batchRow = token;
      position = 0;
    } else if (token < (1 + seats) * rows) {
      int seat = token - rows;
      batchRow = seat / seats;
      position = 1 + seat % seats;
    } else {
      int tile = token - (1 + seats) * rows;
      batchRow = tile / tiles;
      position = 1 + seats + tile % tiles;
    }
    return batchRow * (1 + seats + tiles) + position;
  }
};

template <int Inputs, Output Kind, bool Gather = false, class Rows = SameRows>
__device__ void boardProduct(const uint16_t* input, int inputStride, const uint16_t* weights, int rows, int cols,
                             uint16_t* dest, int destStride, const uint16_t* indices = nullptr,
                             const float* bias = nullptr, Rows target = {}) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int colTiles = (cols + 15) / 16;
  for (int job = warp; job < ((rows + 15) / 16) * colTiles; job += blockDim.x / 32) {
    const int firstRow = 16 * (job / colTiles), firstCol = 16 * (job % colTiles);
#if defined(__HIPCC__)
    int row = min(rows - 1, firstRow + lane % 16);
    const uint16_t* right = weights + min(cols - 1, firstCol + lane % 16) * Inputs;
    f32x8 acc{};
#pragma unroll
    for (int k = 0; k < Inputs; k += 16) {
      int offset = Gather ? indices[row * kBoardGroups + k / kBoardChannels] * inputStride + k % kBoardChannels
                          : row * inputStride + k;
      acc = mma(fragment(input + offset), fragment(right + k), acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int r = firstRow + 2 * i + lane / 16, c = firstCol + lane % 16;
      if (r < rows && c < cols) store(acc[i], target(r), c, cols, destStride, bias, Kind, dest);
    }
#else
    namespace wm = nvcuda::wmma;
    // ワープごとに欠けたタイルを埋める。書き戻すのは有効な行と列だけ。
    union __align__(32) Tile {
      uint16_t tail[2][256];
      float result[256];
    };
    extern __shared__ __align__(32) unsigned char boardStorage[];
    Tile& tile = reinterpret_cast<Tile*>(boardStorage)[warp];
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.0f);
    for (int k = 0; k < Inputs; k += 16) {
      const uint16_t* a = input + firstRow * inputStride + k;
      const uint16_t* b = weights + firstCol * Inputs + k;
      int lda = inputStride, ldb = Inputs;
      if (Gather || firstRow + 16 > rows) {
        for (int i = lane; i < 256; i += 32) {
          int row = min(rows - 1, firstRow + i / 16);
          int offset = Gather ? indices[row * kBoardGroups + k / kBoardChannels] * inputStride + k % kBoardChannels
                              : row * inputStride + k;
          tile.tail[0][i] = input[offset + i % 16];
        }
        a = tile.tail[0];
        lda = 16;
      }
      if (firstCol + 16 > cols) {
        for (int i = lane; i < 256; i += 32)
          tile.tail[1][i] = weights[min(cols - 1, firstCol + i / 16) * Inputs + k + i % 16];
        b = tile.tail[1];
        ldb = 16;
      }
      __syncwarp();
      wm::fragment<wm::matrix_a, 16, 16, 16, __nv_bfloat16, wm::row_major> left;
      wm::fragment<wm::matrix_b, 16, 16, 16, __nv_bfloat16, wm::col_major> right;
      wm::load_matrix_sync(left, reinterpret_cast<const __nv_bfloat16*>(a), lda);
      wm::load_matrix_sync(right, reinterpret_cast<const __nv_bfloat16*>(b), ldb);
      wm::mma_sync(acc, left, right, acc);
    }
    wm::store_matrix_sync(tile.result, acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
      int r = firstRow + i / 16, c = firstCol + i % 16;
      if (r < rows && c < cols) store(tile.result[i], target(r), c, cols, destStride, bias, Kind, dest);
    }
    __syncwarp();
#endif
  }
}

#if defined(__HIPCC__)
constexpr int kBoardThreads = 384;
constexpr int kWarpScratchBytes = 0;
#else
constexpr int kBoardThreads = 128;
constexpr int kWarpScratchBytes = (kBoardThreads / 32) * 1024;
#endif

// 正規化した行をブロックの作業領域に書く。copy があれば、幅 kBoardHidden の行として copy にも書く。
__device__ void normalizeRows(const uint16_t* residual, const float* gain, float epsilon, int count, uint16_t* work,
                              uint16_t* copy = nullptr) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int tile = warp; tile < count; tile += blockDim.x / 32) {
    const uint16_t* x = residual + tile * kBoardHidden + lane;
    float values[8];
    float pairs[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) values[i] = unpack(x[32 * i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) pairs[i] = fmaf(values[i + 4], values[i + 4], values[i] * values[i]);
    float sum = (pairs[0] + pairs[2]) + (pairs[1] + pairs[3]);
#pragma unroll
    for (int offset = 16; offset; offset /= 2) sum += downLane(sum, offset);
    float inverse = rsqrtf(firstLane(sum) / kBoardHidden + epsilon);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint16_t bits = pack(values[i] * inverse * gain[lane + 32 * i]);
      work[tile * kWorkStride + lane + 32 * i] = bits;
      if (copy) copy[tile * kBoardHidden + lane + 32 * i] = bits;
    }
  }
}

__global__ void fixedProjection(const uint16_t* residual, const float* gain, float epsilon, const uint16_t* weight,
                                const float* bias, int rows, int outputs, uint16_t* dest) {
  extern __shared__ __align__(32) unsigned char boardStorage[];
  uint16_t* normalized = reinterpret_cast<uint16_t*>(boardStorage + kWarpScratchBytes);
  int start = int(blockIdx.x) * kTile;
  int count = min(kTile, rows - start);
  normalizeRows(residual + size_t(start) * kBoardHidden, gain, epsilon, count, normalized);
  __syncthreads();
  boardProduct<kBoardHidden, Output::kFolded>(normalized, kWorkStride, weight, count, outputs,
                                              dest + size_t(start) * outputs, outputs, nullptr, bias);
}

// 1 つのブロックが局・席・牌のトークンを 16 個受け持つ。最後の正規化を STATE に書き、同じトークンの候補のキーとバリューを
// バッチの行の順に書く。
__global__ void fusedMemory(const uint16_t* residual, const float* gain, float epsilon, const uint16_t* weight,
                            const float* bias, int rows, int seats, int tiles, uint16_t* state, uint16_t* dest) {
  extern __shared__ __align__(32) unsigned char boardStorage[];
  uint16_t* normalized = reinterpret_cast<uint16_t*>(boardStorage + kWarpScratchBytes);
  int start = int(blockIdx.x) * kTile;
  int count = min(kTile, rows * (1 + seats + tiles) - start);
  normalizeRows(residual + size_t(start) * kBoardHidden, gain, epsilon, count, normalized,
                state + size_t(start) * kBoardHidden);
  __syncthreads();
  boardProduct<kBoardHidden, Output::kPlain>(normalized, kWorkStride, weight, count, kBoardHidden, dest, kBoardHidden,
                                             nullptr, bias, RowMajor{start, rows, seats, tiles});
}

__device__ void mixTiles(Shape shape, BoardWeights w, int raw, Neighbors neighbors, const uint8_t* categories,
                         int categoryStride, int seats, int tiles, float epsilon, uint16_t* residual) {
  extern __shared__ __align__(32) unsigned char boardStorage[];
  uint16_t* work = reinterpret_cast<uint16_t*>(boardStorage + kWarpScratchBytes);
  uint16_t* channels = work + tiles * kWorkStride;
  const size_t start = size_t(blockIdx.x) * tiles;
  residual += start * kBoardHidden;
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  normalizeRows(residual, w.gain, epsilon, tiles, work);
  if (threadIdx.x < kBoardChannels) channels[threadIdx.x] = 0;
  if (raw && threadIdx.x < tiles) {
    int tile = threadIdx.x;
    rawInput(shape, categories + (start + tile) * categoryStride, seats, tile, channels + (1 + tile) * kChannelStride);
  }
  __syncthreads();
  boardProduct<kBoardHidden, Output::kPlain>(work, kWorkStride, w.down, tiles, kBoardChannels - raw,
                                             channels + kChannelStride + raw, kChannelStride);
  __syncthreads();
  for (int index = 1 + tiles + warp; index < neighbors.count; index += blockDim.x / 32) {
    float lo = 0, hi = 0;
    for (uint64_t keys = neighbors.sets[index]; keys; keys &= keys - 1) {
      int tile = __ffsll(static_cast<long long>(keys)) - 1;
      uint32_t pair = reinterpret_cast<const uint32_t*>(channels + (1 + tile) * kChannelStride)[lane];
      lo += unpack(static_cast<uint16_t>(pair));
      hi += unpack(static_cast<uint16_t>(pair >> 16));
    }
    reinterpret_cast<uint32_t*>(channels + index * kChannelStride)[lane] =
        uint32_t(pack(lo)) | (uint32_t(pack(hi)) << 16);
  }
  __syncthreads();
  boardProduct<kBoardGroups * kBoardChannels, Output::kRelu, true>(
      channels, kChannelStride, w.mix, tiles, kBoardChannels, work, kWorkStride, neighbors.indices);
  __syncthreads();
  boardProduct<kBoardChannels, Output::kResidual>(work, kWorkStride, w.up, tiles, kBoardHidden, residual, kBoardHidden);
}

__global__ void fusedBoard(Shape shape, BoardWeights w, int raw, Neighbors neighbors, const uint8_t* categories,
                           int categoryStride, int seats, int tiles, float epsilon, uint16_t* residual) {
  mixTiles(shape, w, raw, neighbors, categories, categoryStride, seats, tiles, epsilon, residual);
}

// 入力のチャネルを持たない盤の段を通し、次の層が牌から読む正規化を書く。
__global__ void fusedBoardNorm(BoardWeights w, Neighbors neighbors, int tiles, float epsilon, uint16_t* residual,
                               const float* nextGain, uint16_t* normalized) {
  extern __shared__ __align__(32) unsigned char boardStorage[];
  uint16_t* work = reinterpret_cast<uint16_t*>(boardStorage + kWarpScratchBytes);
  const size_t start = size_t(blockIdx.x) * tiles * kBoardHidden;
  mixTiles(Shape{}, w, 0, neighbors, nullptr, 0, 0, tiles, epsilon, residual);
  __syncthreads();
  normalizeRows(residual + start, nextGain, epsilon, tiles, work, normalized + start);
}

// 盤の段を 1 つのカーネルにまとめたブロックの、動的な共有メモリのバイト数。段を別々に計算する形なら 0。
size_t fusedBoardBytes(const Shape& s, int h, int tiles, Neighbors neighbors) {
  size_t bytes =
      kWarpScratchBytes + (size_t(tiles) * kWorkStride + size_t(neighbors.count) * kChannelStride) * sizeof(uint16_t);
  bool fused = h == kBoardHidden && s.channels == kBoardChannels && s.groups == kBoardGroups && bytes <= 48 * 1024;
  return fused ? bytes : 0;
}

void normalize(const uint16_t* x, const float* gain, float eps, int rows, int width, uint16_t* out, Stream stream) {
  if (rows) {
    rmsKernel<<<rows, kThreads, 0, stream>>>(x, gain, eps, width, out);
    checkLaunch();
  }
}

}  // namespace

size_t scratchElements(const Shape& s, int h) {
  return size_t(kChunk) * (s.channels + std::max(h, s.groups * s.channels));
}

void mix(const Shape& s, BoardWeights w, bool entry, Neighbors neighbors, const uint8_t* categories, int stride,
         int rows, int seats, int tiles, int h, float eps, uint16_t* x, uint16_t* scratch, Stream stream) {
  int raw = entry ? s.rawChannels : 0, c = s.channels;
  if (size_t bytes = fusedBoardBytes(s, h, tiles, neighbors)) {
    fusedBoard<<<rows, kBoardThreads, bytes, stream>>>(s, w, raw, neighbors, categories, stride, seats, tiles, eps, x);
    checkLaunch();
    return;
  }
  for (int start = 0; start < rows; start += kChunk / tiles) {
    int n = std::min(rows - start, kChunk / tiles) * tiles;
    auto* residual = x + size_t(start) * tiles * h;
    auto* u = scratch;
    auto* work = scratch + size_t(n) * c;
    normalize(residual, w.gain, eps, n, h, work, stream);
    linear(work, w.down, nullptr, n, h, c - raw, u + raw, stream, Output::kPlain, c);
    if (entry) {
      rawTiles<<<(n + 127) / 128, 128, 0, stream>>>(s, categories + size_t(start) * tiles * stride, stride, seats,
                                                    tiles, u, n);
      checkLaunch();
    }
    groupSums<<<dim3(n, s.groups), c, 0, stream>>>(u, neighbors, tiles, c, s.groups, work);
    checkLaunch();
    linear(work, w.mix, nullptr, n, s.groups * c, c, u, stream, Output::kRelu);
    linear(u, w.up, nullptr, n, c, h, residual, stream, Output::kResidual);
  }
}

void mixNormalized(const Shape& s, BoardWeights w, Neighbors neighbors, int rows, int tiles, int h, float eps,
                   uint16_t* x, const float* nextGain, uint16_t* normalized, uint16_t* scratch, Stream stream) {
  if (size_t bytes = fusedBoardBytes(s, h, tiles, neighbors)) {
    fusedBoardNorm<<<rows, kBoardThreads, bytes, stream>>>(w, neighbors, tiles, eps, x, nextGain, normalized);
    checkLaunch();
    return;
  }
  mix(s, w, false, neighbors, nullptr, 0, rows, 0, tiles, h, eps, x, scratch, stream);
  normalize(x, nextGain, eps, rows * tiles, h, normalized, stream);
}

void normalizedProjection(const uint16_t* x, const float* gain, float eps, const uint16_t* w, const float* bias,
                          int rows, int h, int outputs, uint16_t* dest, uint16_t* scratch, Stream stream) {
  if (h == kBoardHidden && rows > 0) {
    size_t bytes = kWarpScratchBytes + kTile * kWorkStride * sizeof(uint16_t);
    fixedProjection<<<(rows + kTile - 1) / kTile, kBoardThreads, bytes, stream>>>(x, gain, eps, w, bias, rows, outputs,
                                                                                  dest);
    checkLaunch();
    return;
  }
  for (int start = 0; start < rows; start += kChunk) {
    int n = std::min(kChunk, rows - start);
    normalize(x + size_t(start) * h, gain, eps, n, h, scratch, stream);
    linear(scratch, w, bias, n, h, outputs, dest + size_t(start) * outputs, stream, Output::kFolded);
  }
}
namespace {
__global__ void rowMajor(const uint16_t* source, uint16_t* dest, int start, int rows, int seats, int tiles, int h) {
  size_t target = size_t(RowMajor{start, rows, seats, tiles}(blockIdx.x)) * h;
  for (int c = threadIdx.x; c < h; c += blockDim.x) dest[target + c] = source[size_t(blockIdx.x) * h + c];
}
}  // namespace

void candidateMemory(const uint16_t* x, const float* gain, float eps, const uint16_t* weight, const float* bias,
                     int rows, int seats, int tiles, int h, uint16_t* state, uint16_t* dest, uint16_t* scratch,
                     Stream stream) {
  int total = rows * (1 + seats + tiles);
  if (h == kBoardHidden && total > 0) {
    size_t bytes = kWarpScratchBytes + kTile * kWorkStride * sizeof(uint16_t);
    fusedMemory<<<(total + kTile - 1) / kTile, kBoardThreads, bytes, stream>>>(x, gain, eps, weight, bias, rows, seats,
                                                                               tiles, state, dest);
    checkLaunch();
    return;
  }
  normalize(x, gain, eps, total, h, state, stream);
  for (int start = 0; start < total; start += kChunk) {
    int n = std::min(kChunk, total - start);
    linear(state + size_t(start) * h, weight, bias, n, h, h, scratch, stream);
    rowMajor<<<n, kThreads, 0, stream>>>(scratch, dest, start, rows, seats, tiles, h);
    checkLaunch();
  }
}
}  // namespace prism::board
