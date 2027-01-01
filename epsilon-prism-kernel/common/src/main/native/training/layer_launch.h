#pragma once

#include "training/linear_gradient.h"
#include "training/tensors.h"

namespace prism::PRISM_RULE::training {
namespace {

// 1 つの領域を、256 バイトの境界にそろえて順に切り分ける。領域が null なら、大きさだけを数える。
class Slices {
 public:
  explicit Slices(void* base) : base_(static_cast<char*>(base)) {}

  template <class T>
  T* take(size_t count) {
    const size_t first = used_;
    used_ += (sizeof(T) * count + 255) / 256 * 256;
    return base_ == nullptr ? nullptr : reinterpret_cast<T*>(base_ + first);
  }

  size_t used() const { return used_; }

 private:
  char* base_;
  size_t used_ = 0;
};

// 1 つが size 個を受け持つ時の、ワークグループの数。
inline int blocks(int64_t items, int size) { return static_cast<int>((items + size - 1) / size); }

// 線形層の重み・バイアスの勾配と、測るなら入力の平均。
inline void layerGradient(int rows, int outputs, int inputs, const uint16_t* gradient, const uint16_t* input,
                          const LinearLayer& layer, gpu::Stream stream) {
  linearGradient(rows, outputs, inputs, {gradient, input, layer.gradWeight, layer.gradBias, layer.center}, stream);
}

}  // namespace
}  // namespace prism::PRISM_RULE::training
