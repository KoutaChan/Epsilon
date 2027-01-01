#include "backend/runtime.h"

#include <link.h>

#include <cstring>
#include <vector>

namespace prism::gpu {
namespace {

// プロセスに読み込まれた HIP のランタイムのパス。
std::vector<std::string> loadedRuntimes() {
  std::vector<std::string> paths;
  dl_iterate_phdr(
      [](dl_phdr_info* object, size_t, void* found) {
        const std::string path = object->dlpi_name == nullptr ? "" : object->dlpi_name;
        const char* name = path.c_str() + (path.rfind('/') + 1);
        if (std::strncmp(name, "libamdhip64", 11) == 0) static_cast<std::vector<std::string>*>(found)->push_back(path);
        return 0;
      },
      &paths);
  return paths;
}

std::string versionName(int version) {
  return std::to_string(version / 10000000) + "." + std::to_string(version / 100000 % 100);
}

}  // namespace

// 配列とストリームは PyTorch のランタイムの物なので、カーネルも同じランタイムに繋がっていないと使えない。
void requireRuntime() {
  const std::vector<std::string> runtimes = loadedRuntimes();
  if (runtimes.size() != 1) {
    std::string paths;
    for (const std::string& path : runtimes) paths += " " + path;
    throw std::runtime_error("the kernels and PyTorch must share one HIP runtime, but the process has loaded" + paths);
  }
  int version = 0;
  PRISM_GPU(hipRuntimeGetVersion(&version));
  if (versionName(version) != versionName(HIP_VERSION)) {
    throw std::runtime_error("the kernels were built with HIP " + versionName(HIP_VERSION) + ", but PyTorch uses HIP " +
                             versionName(version));
  }
}

std::string architecture(int device) {
  hipDeviceProp_t properties;
  PRISM_GPU(hipGetDeviceProperties(&properties, device));
  const std::string target = properties.gcnArchName;
  const std::string name = target.substr(0, target.find(':'));
  const std::string built = PRISM_HIP_ARCHITECTURES;
  if ((" " + built + " ").find(" " + name + " ") == std::string::npos) {
    throw std::invalid_argument("GPU " + std::to_string(device) + " is " + name + ", but the kernels were built for " +
                                built);
  }
  return name;
}

}  // namespace prism::gpu
