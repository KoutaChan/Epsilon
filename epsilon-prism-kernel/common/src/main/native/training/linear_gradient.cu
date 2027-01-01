#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "inference/feed_forward_tiles.h"
#include "training/gradient_tiles.h"

namespace prism::PRISM_RULE::training {
namespace {

struct NormedGradientArgs {
  NormedGradient gradients[kMaxNormedGradients];
};

// 射影 1 つの、重みとゲインの勾配を仕上げる。スレッドは、入力の成分 1 つを受け持つ。
__global__ __launch_bounds__(kGradientBlock) void normedGradientKernel(NormedGradientArgs args) {
  const NormedGradient& g = args.gradients[blockIdx.x];
  const int column = threadIdx.x;
  const float gain = g.gain[column];
  float sum = 0.0f;
#pragma unroll 8
  for (int output = g.first; output < g.outputs; ++output) {
    const float value = g.partial[output * kGradientBlock + column];
    const int fragment = output / kMatrixTile * (kGradientBlock / kMatrixTile) + column / kMatrixTile;
    const int element = column / 8 % 2 * 128 + output % kMatrixTile * 8 + column % 8;
    sum = fusedMultiplyAdd(value, bf16Float(g.weight[fragment * tile::kFragmentElements + element]), sum);
    addGlobal(g.gradWeight + (output - g.first) * kGradientBlock + column, value * gain);
  }
  addGlobal(g.gradGain + column, sum);
}

}  // namespace

void linearGradient(int rows, int outputs, int inputs, const LinearGradientArrays& arrays, gpu::Stream stream) {
  const int width = std::max(inputs, arrays.inputWidth), outputWidth = std::max(outputs, arrays.outputWidth);
  if (rows <= 0 || outputs <= 0 || inputs <= 0 ||
      static_cast<int64_t>(rows) * std::max(outputWidth, width) > INT32_MAX) {
    throw std::invalid_argument("invalid linear gradient shape " + std::to_string(rows) + " x " +
                                std::to_string(outputs) + " x " + std::to_string(inputs));
  }
  const size_t tokens = static_cast<size_t>(rows);
  LinearGradientArgs<DenseRows, DenseRows> args{};
  args.shape = {rows, outputs, inputs, 0, arrays.averaged};
  args.gradient = {{arrays.gradient, tokens * outputWidth}, outputWidth};
  args.input = {{arrays.input, tokens * width}, width};
  args.weight = {arrays.weight, static_cast<size_t>(outputs) * inputs};
  args.bias = {arrays.bias, static_cast<size_t>(outputs)};
  args.center = {arrays.center, static_cast<size_t>(inputs)};
  // 入力の側の 256 列の区画に空きが半分以上できる時だけ、128 列の区画で計算する。
  const bool wide = outputs <= 128 || (inputs - 1) / 128 % 2 == 1;
  const auto shaped = [&](auto bias, auto center) {
    if (wide) {
      launchLinearGradient<128, 256, decltype(bias)::value, decltype(center)::value>(args, stream);
    } else {
      launchLinearGradient<256, 128, decltype(bias)::value, decltype(center)::value>(args, stream);
    }
  };
  const auto launch = [&](auto bias) {
    if (arrays.center == nullptr) {
      shaped(bias, std::false_type{});
    } else {
      shaped(bias, std::true_type{});
    }
  };
  if (arrays.bias == nullptr && arrays.center == nullptr && inputs <= 64) {
    launchLinearGradient<256, 64, false>(args, stream);
  } else if (arrays.bias == nullptr) {
    launch(std::false_type{});
  } else {
    launch(std::true_type{});
  }
}

void normedGradients(const NormedGradient* gradients, int count, gpu::Stream stream) {
  if (count <= 0 || count > kMaxNormedGradients) throw std::invalid_argument("invalid number of normed gradients");
  NormedGradientArgs args{};
  std::copy_n(gradients, count, args.gradients);
  normedGradientKernel<<<dim3(count), dim3(kGradientBlock), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::training
