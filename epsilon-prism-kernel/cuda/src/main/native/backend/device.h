#pragma once
#include "backend/arithmetic.h"
#include "backend/matrix_fragment.h"
#include "backend/runtime.h"
#include "backend/wave_tile.h"
#include <cuda_bf16.h>
#include <cuda/atomic>

namespace prism {
using cuda_tile::accumulatorRow;
using cuda_tile::Bf16Fragment;
using cuda_tile::bf16x16;
using cuda_tile::bf16x2;
using cuda_tile::bufferResource;
using cuda_tile::dotPair;
using cuda_tile::exchange;
using cuda_tile::f32x4;
using cuda_tile::f32x8;
using cuda_tile::fastExp2;
using cuda_tile::fastReciprocal;
using cuda_tile::Fp16Fragment;
using cuda_tile::fragment;
using cuda_tile::fragmentColumnOfLane;
using cuda_tile::fragmentParityOfLane;
using cuda_tile::FragmentPlace;
using cuda_tile::fragmentPlace;
using cuda_tile::halfSum;
using cuda_tile::kMatrixTile;
using cuda_tile::kWave;
using cuda_tile::loadFragment;
using cuda_tile::loadUnaligned16;
using cuda_tile::mma;
using cuda_tile::pickLane;
using cuda_tile::readLane;
using cuda_tile::rowFragment;
using cuda_tile::scaleColumns;
using cuda_tile::scheduleBoundary;
using cuda_tile::sharedFragment;
using cuda_tile::shareLane;
using cuda_tile::SumFragment;
using cuda_tile::swapHalves;
using cuda_tile::u32x4;
using cuda_tile::uniform;
using cuda_tile::upperHalves;
using cuda_tile::vote;
using cuda_tile::waveSum;
using cuda_tile::waveSync;

__host__ __device__ inline uint16_t bf16RoundActivation(float x) {
  uint32_t bits = ::cuda::std::bit_cast<uint32_t>(x);
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
__host__ __device__ inline uint16_t bf16Round(float x) { return isnan(x) ? 0x7fc0u : bf16RoundActivation(x); }
__host__ __device__ inline float bf16Float(uint16_t x) { return ::cuda::std::bit_cast<float>(uint32_t(x) << 16); }
__device__ __forceinline__ uint32_t bf16RoundActivationPair(float low, float high) {
  return bf16RoundActivation(low) | (uint32_t(bf16RoundActivation(high)) << 16);
}
__device__ __forceinline__ void unpack8(u32x4 packed, float (&values)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[2 * i] = bf16Float(packed[i]);
    values[2 * i + 1] = bf16Float(packed[i] >> 16);
  }
}
__device__ __forceinline__ u32x4 pack8(const float (&values)[8]) {
  u32x4 words;
#pragma unroll
  for (int i = 0; i < 4; ++i) words[i] = bf16Round(values[2 * i]) | uint32_t(bf16Round(values[2 * i + 1])) << 16;
  return words;
}
__device__ __forceinline__ u32x4 pack8Activation(const float (&values)[8]) {
  u32x4 words;
#pragma unroll
  for (int i = 0; i < 4; ++i) words[i] = bf16RoundActivationPair(values[2 * i], values[2 * i + 1]);
  return words;
}
__device__ __forceinline__ float silu(float x) { return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x))); }
__device__ __forceinline__ float siluFast(float x) {
  return __fmul_rn(x,
                   cuda_tile::fastReciprocal(__fadd_rn(1.0f, cuda_tile::fastExp2(__fmul_rn(x, -1.4426950408889634f)))));
}
struct Bounds {
#if PRISM_CHECKED
  bool violated = false;
  __device__ size_t index(size_t at, size_t count, size_t limit) {
    bool valid = at <= limit && count <= limit - at;
    violated |= !valid;
    return valid ? at : 0;
  }
  __device__ void trap() const {
    if (violated) asm volatile("trap;");
  }
#else
  __device__ size_t index(size_t at, size_t, size_t) { return at; }
  __device__ void trap() const {}
#endif
};

// カーネルの、ワークグループのスレッドの数と、計算ユニットに同時に置くワークグループの数。レジスタは、その数が入る分までしか使わない。
#define PRISM_BLOCK_BOUNDS(threads, groups) __launch_bounds__(threads, groups)

namespace device {
// ウェーブどうしが共有メモリを使わないカーネルの、組のスレッドの数。
inline constexpr int kIndependentThreads = 64;
// 一つのブロックで静的に確保できる共有メモリの上限。
inline constexpr size_t kStaticSharedBytes = 48 * 1024;
inline constexpr int kBoardSides = 4;  // 盤の段の、帯の列を分け持つウェーブの数
inline constexpr int kMlpRows = 48;    // MLP のワークグループが受け持つ行の数
inline constexpr int kMlpChunks = 1;   // 局・席・牌の MLP が同時に計算する、隠れ層の tile::kChunk 列の組の数

using Buffer = cuda_tile::BufferResource;
using U16x4 = cuda_tile::u16x4;

__device__ __forceinline__ void keepPrefetched(uint32_t a, uint32_t b, uint32_t c) {
  asm volatile("" : : "r"(a), "r"(b), "r"(c));
}
// 先頭から elements 個の要素を読める領域。
template <class T>
__device__ __forceinline__ Buffer boundedBuffer(const T* base, size_t elements) {
  return bufferResource(base, elements);
}
template <class T>
__device__ __forceinline__ void recomputeAddress(T& value) {
  asm volatile("" : "+r"(value));
}
__device__ __forceinline__ void recomputeAddress(FragmentPlace& place) {
#pragma unroll
  for (int i = 0; i < 2; ++i) asm volatile("" : "+r"(place.rows[i]));
}
// 計算の場所は、コンパイラーに任せる。
template <class T>
__device__ __forceinline__ void computeHere(T&) {}
__device__ __forceinline__ void scheduleLoads() {}
__device__ __forceinline__ int firstLane(int x) { return cuda_tile::uniform(x); }
__device__ __forceinline__ uint32_t laneWord(uint32_t x, int lane) { return cuda_tile::readLane(x, lane); }
__device__ __forceinline__ unsigned ballot(bool p) { return cuda_tile::vote(p); }
__device__ __forceinline__ unsigned ballot(unsigned members, bool p) { return __ballot_sync(members, p); }
template <class T>
__device__ __forceinline__ T shuffle(unsigned members, T value, int sourceLane) {
  return __shfl_sync(members, value, sourceLane);
}
__device__ __forceinline__ float exponent2(float x) { return cuda_tile::fastExp2(x); }
__device__ __forceinline__ uint32_t upperPair(uint32_t x, uint32_t y) { return cuda_tile::upperHalves(x, y); }
__device__ __forceinline__ uint32_t lowerHalfWord(uint32_t x) { return laneWord(x, cuda_tile::tileLane() & 15); }
__device__ __forceinline__ uint32_t upperHalfWord(uint32_t x) { return laneWord(x, cuda_tile::tileLane() | 16); }
__device__ __forceinline__ u32x4 loadWords(Buffer base, uint32_t offset, int displacement) {
  return cuda_tile::bufferLoad16(base, offset, displacement);
}
__device__ __forceinline__ uint32_t loadWord(Buffer base, uint32_t offset, int displacement) {
  return cuda_tile::bufferLoad4(base, offset, displacement);
}
using cuda_tile::dotPair;
__device__ __forceinline__ bf16x16 joinWords(u32x4 lo, u32x4 hi) { return cuda_tile::combineHalves(lo, hi); }
__device__ __forceinline__ void sharedBarrier() { __syncthreads(); }
__device__ __forceinline__ unsigned long long loadTag(const unsigned long long* p) {
  return ::cuda::atomic_ref<const unsigned long long, ::cuda::thread_scope_device>(*p).load(
      ::cuda::memory_order_relaxed);
}
template <class T, class U>
__host__ __device__ inline T bits(U x) {
  return ::cuda::std::bit_cast<T>(x);
}
template <class T>
__device__ __forceinline__ T shuffleXor(T x, int i) {
  return __shfl_xor_sync(0xffffffffu, x, i);
}
template <class T>
__device__ __forceinline__ T shuffle(T x, int i) {
  return cuda_tile::readLane(x, i);
}
}  // namespace device

__device__ __forceinline__ void shareLocalWrites() { __syncthreads(); }
__device__ __forceinline__ void shareGroupWrites() { __syncthreads(); }
__device__ __forceinline__ bf16x2 asPair(uint32_t bits) { return bits; }

// 下の 16 lane が行 lane % 16 の始めの 8 要素を、上の 16 lane が次の 8 要素を持つ時のフラグメント。
__device__ __forceinline__ Bf16Fragment joinHalves(const u32x4& own) {
  return cuda_tile::gatherFragment<Bf16Fragment>(own);
}
}  // namespace prism
