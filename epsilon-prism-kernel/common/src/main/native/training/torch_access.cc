// DJL が読み込んだ libtorch の関数を、名前で引いて呼ぶ。
#include "training/torch_access.h"

#include <dlfcn.h>

#include <array>
#include <stdexcept>
#include <string>

namespace prism::training {
namespace {

// at::TensorBase::const_data_ptr<T>() const。ストレージの先頭に配列の開始位置を足したアドレスを返し、T が配列の型と違えば
// c10::Error（std::exception の子）を投げる。virtual でないメンバー関数なので、this を最初の引数に取る関数として呼べる。
using DataAccessor = const void* (*)(const void* tensor);

constexpr int kElements = 5;

// DataAccessor の名前。TensorElement の順。
constexpr std::array<const char*, kElements> kSymbols = {
    "_ZNK2at10TensorBase14const_data_ptrIsLi0EEEPKT_v",
    "_ZNK2at10TensorBase14const_data_ptrIiLi0EEEPKT_v",
    "_ZNK2at10TensorBase14const_data_ptrIN3c108BFloat16ELi0EEEPKT_v",
    "_ZNK2at10TensorBase14const_data_ptrIfLi0EEEPKT_v",
    "_ZNK2at10TensorBase14const_data_ptrIhLi0EEEPKT_v",
};

// 読み込み済みのライブラリ。
void* loaded(const char* library) {
  void* handle = dlopen(library, RTLD_LAZY | RTLD_NOLOAD);
  if (handle == nullptr) throw std::runtime_error(std::string(library) + " is not loaded");
  return handle;
}

void* find(const char* library, const char* symbol) {
  void* address = dlsym(loaded(library), symbol);
  if (address == nullptr) throw std::runtime_error(std::string(library) + " does not export " + symbol);
  return address;
}

const std::array<DataAccessor, kElements>& accessors() {
  static const auto found = [] {
    std::array<DataAccessor, kElements> functions{};
    for (int e = 0; e < kElements; ++e) {
      functions[e] = reinterpret_cast<DataAccessor>(find("libtorch_cpu.so", kSymbols[e]));
    }
    return functions;
  }();
  return found;
}

}  // namespace

void requireTorchStream(gpu::Stream stream) {
  using CurrentStream = int32_t (*)(int32_t device, void** stream);
  static const auto current =
      reinterpret_cast<CurrentStream>(find(gpu::torchLibrary, "aoti_torch_get_current_cuda_stream"));
  int device = 0;
  PRISM_GPU(gpu::getDevice(&device));
  void* active = nullptr;
  if (current(device, &active) != 0) throw std::runtime_error("cannot read the current stream of PyTorch");
  if (stream != active) throw std::invalid_argument("the training kernels need the current stream of PyTorch");
}

void* tensorData(int64_t handle, TensorElement element, bool onGpu) {
  const int index = static_cast<int>(element);
  if (handle == 0) throw std::invalid_argument("the array is closed");
  if (index < 0 || index >= kElements) {
    throw std::invalid_argument("unknown element type " + std::to_string(index));
  }
  const void* data = accessors()[index](reinterpret_cast<const void*>(handle));
  if (data == nullptr) throw std::invalid_argument("the array has no storage");
  gpu::PointerAttributes attributes{};
  PRISM_GPU(gpu::pointerAttributes(&attributes, data));
  if ((attributes.type == gpu::deviceMemory) != onGpu) {
    throw std::invalid_argument(onGpu ? "the array must be on a GPU" : "the array must be on the CPU");
  }
  return const_cast<void*>(data);
}

}  // namespace prism::training
