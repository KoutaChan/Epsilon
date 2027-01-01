// Java から届いた、仕事を積む GPU とストリーム。
#pragma once

#include <jni.h>

#include <stdexcept>
#include <string>

#include "backend/runtime.h"

namespace prism::gpu {

// 生きている間だけ、今のスレッドの GPU を替える。
class DeviceScope {
 public:
  explicit DeviceScope(int device) : device_(device) {
    PRISM_GPU(getDevice(&previous_));
    if (previous_ != device_) PRISM_GPU(setDevice(device_));
  }
  ~DeviceScope() {
    if (previous_ != device_) (void)setDevice(previous_);
  }

  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_ = 0;
  int device_;
};

// ストリームの番地を読む。device の、既定の物でないストリームでなければ、例外を投げる。
inline Stream streamOf(int device, jlong address) {
  const Stream stream = reinterpret_cast<Stream>(address);
  if (isDefault(stream)) throw std::invalid_argument("the kernels need an explicit GPU stream");
  int owner = 0;
  PRISM_GPU(streamDevice(stream, &owner));
  if (owner != device) {
    throw std::invalid_argument("the stream belongs to GPU " + std::to_string(owner) + ", not to GPU " +
                                std::to_string(device));
  }
  return stream;
}

}  // namespace prism::gpu
