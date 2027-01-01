// HIP のランタイムの呼び出し。CUDA の側の同じ名前のヘッダーと、同じ口を持つ。
#pragma once

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace prism::gpu {

using Stream = hipStream_t;
using Event = hipEvent_t;
using Status = hipError_t;
inline constexpr auto outOfMemory = hipErrorOutOfMemory;
inline constexpr auto success = hipSuccess;
inline constexpr auto getDevice = hipGetDevice;
inline constexpr auto setDevice = hipSetDevice;
inline constexpr auto streamDevice = hipStreamGetDevice;
inline constexpr auto memoryInfo = hipMemGetInfo;
inline constexpr auto synchronize = hipStreamSynchronize;
inline constexpr auto release = hipFree;
template <class T>
inline Status allocate(T** address, size_t bytes) {
  return hipMalloc(address, bytes);
}
inline constexpr auto copy = hipMemcpyAsync;
inline constexpr auto clear = hipMemsetAsync;
inline constexpr auto lastError = hipGetLastError;
inline constexpr auto hostToDevice = hipMemcpyHostToDevice;
inline constexpr auto deviceToHost = hipMemcpyDeviceToHost;
inline constexpr auto deviceToDevice = hipMemcpyDeviceToDevice;
using PointerAttributes = hipPointerAttribute_t;
inline constexpr auto pointerAttributes = hipPointerGetAttributes;
inline constexpr auto deviceMemory = hipMemoryTypeDevice;
inline constexpr auto torchLibrary = "libtorch_hip.so";

// ランタイムが既定で持つストリームなら true。
inline bool isDefault(Stream stream) {
  return stream == nullptr || stream == hipStreamLegacy || stream == hipStreamPerThread;
}

inline void check(Status status, const char* call) {
  if (status != hipSuccess) throw std::runtime_error(std::string(call) + " failed: " + hipGetErrorString(status));
}

// ワークグループを割り振る、計算ユニットの対の数。
inline int computeUnits() { return 48; }

// 計算ユニットの対 1 つの共有メモリに、同時に入る組の数。threads は組のスレッドの数、shared は組の共有メモリのバイト数。
template <class Kernel>
int heldGroups(Kernel, int, size_t shared) {
  constexpr size_t kSharedBytes = 128 << 10;
  return static_cast<int>(kSharedBytes / shared);
}

// 組の数を自由に選べるカーネルの、組の数。usual を使う。
template <class Kernel>
int filledGroups(Kernel, int, size_t, int, int usual) {
  return usual;
}

// プロセスの GPU のランタイムが、カーネルを組んだ物と合うことを確かめる。
void requireRuntime();

// GPU の世代の名前。その世代のカーネルを組んでいなければ、例外を投げる。
std::string architecture(int device);

}  // namespace prism::gpu

#define PRISM_GPU(call) ::prism::gpu::check((call), #call)
