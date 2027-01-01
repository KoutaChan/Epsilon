// CUDA のランタイムの呼び出し。HIP の側の同じ名前のヘッダーと、同じ口を持つ。
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace prism::gpu {

using Stream = cudaStream_t;
using Event = cudaEvent_t;
using Status = cudaError_t;
inline constexpr auto outOfMemory = cudaErrorMemoryAllocation;
inline constexpr auto success = cudaSuccess;
inline constexpr auto getDevice = cudaGetDevice;
inline constexpr auto setDevice = cudaSetDevice;
inline constexpr auto streamDevice = cudaStreamGetDevice;
inline constexpr auto memoryInfo = cudaMemGetInfo;
inline constexpr auto synchronize = cudaStreamSynchronize;
inline constexpr auto release = cudaFree;
template <class T>
inline Status allocate(T** address, size_t bytes) {
  return cudaMalloc(address, bytes);
}
inline Status copy(void* destination, const void* source, size_t bytes, cudaMemcpyKind direction, Stream stream) {
  return cudaMemcpyAsync(destination, source, bytes, direction, stream);
}
inline constexpr auto clear = cudaMemsetAsync;
inline constexpr auto lastError = cudaGetLastError;
inline constexpr auto hostToDevice = cudaMemcpyHostToDevice;
inline constexpr auto deviceToHost = cudaMemcpyDeviceToHost;
inline constexpr auto deviceToDevice = cudaMemcpyDeviceToDevice;
using PointerAttributes = cudaPointerAttributes;
inline constexpr auto pointerAttributes = cudaPointerGetAttributes;
inline constexpr auto deviceMemory = cudaMemoryTypeDevice;
inline constexpr auto torchLibrary = "libtorch_cuda.so";

// ランタイムが既定で持つストリームなら true。
inline bool isDefault(Stream stream) {
  return stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread;
}

inline void check(Status status, const char* call) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(call) + " failed: " + cudaGetErrorString(status));
}

// ワークグループを割り振る、計算ユニット（SM）の数。
inline int computeUnits() {
  int device = 0, units = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  check(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
  return units;
}

// 計算ユニット 1 つの共有メモリ（128 KiB と見積もる）とレジスタに、同時に入る組の数。threads は組のスレッドの数、shared は組の共有メモリの
// バイト数。
template <class Kernel>
int heldGroups(Kernel kernel, int threads, size_t shared) {
  constexpr int kSharedBytes = 128 << 10, kRegisters = 64 << 10;
  cudaFuncAttributes attributes;
  check(cudaFuncGetAttributes(&attributes, kernel), "cudaFuncGetAttributes");
  const int registers = (attributes.numRegs + 7) / 8 * 8 * threads;
  const int byRegisters = kRegisters / registers;
  const int byShared = shared == 0 ? byRegisters : static_cast<int>(kSharedBytes / shared);
  return byShared < byRegisters ? byShared : byRegisters;
}

// 組の数を自由に選べるカーネルの、parts の倍数の組の数。組が全ての計算ユニットを 1 回で埋める。
template <class Kernel>
int filledGroups(Kernel kernel, int threads, size_t shared, int parts, int) {
  const int groups = computeUnits() * heldGroups(kernel, threads, shared) / parts;
  return groups > 1 ? groups * parts : parts;
}

// プロセスの GPU のランタイムが、カーネルを組んだ物と合うことを確かめる。
void requireRuntime();

// GPU の世代の名前。その世代のカーネルを組んでいなければ、例外を投げる。
std::string architecture(int device);

}  // namespace prism::gpu

#define PRISM_GPU(call) ::prism::gpu::check((call), #call)
