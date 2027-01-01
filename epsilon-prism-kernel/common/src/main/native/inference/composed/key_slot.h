// 候補と 2 段目の Attention が使うキーの読み込みと積和。
#pragma once

#include "backend/device.h"
#include "inference/width.h"

namespace prism::composed {

// byte 番目のコードが引く FP32 表の行の範囲を確かめ、先頭のバイト位置を返す。
__device__ __forceinline__ uint32_t codeTableRow(const u32x4& codes, int byte, size_t limit, Bounds& bounds) {
  const uint32_t code = (codes[byte >> 2] >> (8 * (byte & 3))) & 0xffu;
  return static_cast<uint32_t>(bounds.index(static_cast<size_t>(code) * kAttention, kAttention, limit) * sizeof(float));
}

// 1 ヘッドの 16 次元。K か V の BF16 と、コードで引いた補正の FP32 を持つ。
struct KeySlot {
  u32x4 key[2];
  f32x4 code[4];

  // memoryByte はウェーブで共通の変位。memoryLane と codeRow はヘッドを含む lane ごとの位置。
  __device__ __forceinline__ void issue(device::Buffer memory, uint32_t memoryLane, int memoryByte,
                                        device::Buffer table, uint32_t codeRow) {
    key[0] = device::loadWords(memory, memoryLane, memoryByte);
    key[1] = device::loadWords(memory, memoryLane, memoryByte + 16);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      code[w] = device::bits<f32x4>(device::loadWords(table, codeRow, 16 * w));
    }
  }

  // q·K を返す。device::dotPair で、BF16 の対の積を FP32 の 1 つの累積に順に足す。
  __device__ __forceinline__ float keyDot(const u32x4 (&query)[2]) const {
    float dot = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        dot = device::dotPair(query[half][w], key[half][w], dot);
      }
    }
    return dot;
  }

  // q·E_k を返す。FMA で 1 つの累積に順に足す。
  __device__ __forceinline__ float codeDot(const float (&query)[2][8]) const {
    float dot = 0.0f;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      dot = fusedMultiplyAdd(query[d >> 3][d & 7], code[d >> 2][d & 3], dot);
    }
    return dot;
  }

  // value += p·(V + E_v)。16 次元で、次元ごとにキーの順に FMA で足す。
  __device__ __forceinline__ void accumulate(float p, float (&value)[2][8]) const {
    float v[2][8];
    unpack8(key[0], v[0]);
    unpack8(key[1], v[1]);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        value[half][d] = fusedMultiplyAdd(p, v[half][d] + code[2 * half + (d >> 2)][d & 3], value[half][d]);
      }
    }
  }
};

}  // namespace prism::composed
