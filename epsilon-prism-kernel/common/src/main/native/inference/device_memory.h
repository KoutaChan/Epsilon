// デバイスに確保した配列。
#pragma once

#include <stdexcept>
#include <string>
#include <utility>

#include "backend/device.h"
#include "inference/tokens.h"

namespace prism {

// デバイスの確保の結果を確かめる。失敗なら、実行時のエラーの状態を消してから例外を投げる（後の起動の検査に持ち越さない）。空きが
// 足りなかった時は、要るバイト数と、その時の空きと総量を付ける。
inline void requireAllocated(gpu::Status status, size_t bytes, const char* what) {
  if (status == gpu::success) return;
  (void)gpu::lastError();
  if (status != gpu::outOfMemory) PRISM_GPU(status);
  size_t available = 0;
  size_t total = 0;
  const bool known = gpu::memoryInfo(&available, &total) == gpu::success;
  (void)gpu::lastError();
  throw std::runtime_error(
      std::string(what) + " needs " + std::to_string(bytes) + " bytes; " +
      (known ? std::to_string(available) + " of " + std::to_string(total) + " bytes of device memory are free"
             : "the free device memory is unknown"));
}

// 今のデバイスに確保し、壊れるときに解放する配列。末尾のタイルの読み込みのために、後ろに余白を持つ。
template <class T>
class DeviceArray {
 public:
  DeviceArray() = default;
  DeviceArray(size_t count, const char* what) : count_(count) {
    constexpr size_t kSlack = 256;
    const size_t bytes = count * sizeof(T) + kSlack;
    requireAllocated(gpu::allocate(&data_, bytes), bytes, what);
  }
  DeviceArray(DeviceArray&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)) {}
  DeviceArray& operator=(DeviceArray&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(count_, other.count_);
    return *this;
  }
  ~DeviceArray() {
    if (data_ != nullptr) (void)gpu::release(data_);
  }

  T* data() const { return data_; }
  size_t count() const { return count_; }
  Span<T> span() const { return {data_, count_}; }
  Span<T> from(size_t first) const { return span().from(first); }

 private:
  T* data_ = nullptr;
  size_t count_ = 0;
};

}  // namespace prism
