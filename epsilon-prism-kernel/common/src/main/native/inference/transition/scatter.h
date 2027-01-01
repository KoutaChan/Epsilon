// 使い回しの表で、中身の番号から置く場所を決める部品。
#pragma once

#include "backend/device.h"

namespace prism {

// 近い番号も離れた場所に分ける。
__device__ __forceinline__ unsigned long long scatter(unsigned long long number) {
  constexpr unsigned long long kFactor = 0xd6e8feb86659fd93ull;
  number = (number ^ (number >> 32)) * kFactor;
  number = (number ^ (number >> 32)) * kFactor;
  return number ^ (number >> 32);
}

}  // namespace prism
