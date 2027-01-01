#include "backend/runtime.h"

namespace prism::gpu {

// CUDA のランタイムは、カーネルのライブラリに組み込んである。
void requireRuntime() {}

std::string architecture(int device) {
  cudaDeviceProp properties;
  PRISM_GPU(cudaGetDeviceProperties(&properties, device));
  const std::string name = "sm_" + std::to_string(properties.major) + std::to_string(properties.minor);
  std::string built;
  for (const int target : {__CUDA_ARCH_LIST__}) {
    const std::string generation = "sm_" + std::to_string(target / 10);
    if (generation == name) return name;
    built += " " + generation;
  }
  throw std::invalid_argument("GPU " + std::to_string(device) + " is " + name + ", but the kernels were built for" +
                              built);
}

}  // namespace prism::gpu
