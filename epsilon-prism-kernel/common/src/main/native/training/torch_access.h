// 学習の演算が使う、PyTorch の配列とストリーム。
#pragma once

#include <cstdint>

#include "backend/runtime.h"

namespace prism::training {

// 配列の要素の型。番号は Java と共有する。
enum class TensorElement : int { kInt16 = 0, kInt32 = 1, kBfloat16 = 2, kFloat32 = 3, kUint8 = 4 };

// DJL の配列のデータの先頭。handle は PtNDArray.getHandle() の値（torch::Tensor*）。
//
// 型が違うか、onGpu がデータの置き場所と違えば、例外を投げる。
void* tensorData(int64_t handle, TensorElement element, bool onGpu);

// stream が、今のスレッドの GPU で PyTorch が使っているストリームでなければ、例外を投げる。
void requireTorchStream(gpu::Stream stream);

}  // namespace prism::training
