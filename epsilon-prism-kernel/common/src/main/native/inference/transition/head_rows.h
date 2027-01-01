// 候補の Attention と読み直しが読む、キー・バリュー・補正の行の形。
//
// 行は FP16 の A 列で、ヘッドの 16 次元を前半と後半の 8 次元ずつに分け、全てのヘッドの前半、全てのヘッドの後半の順に置く。隣のヘッドを
// 受け持つ lane が 16 バイトずつ読むと、続きの場所を 1 回で読む。
#pragma once

#include "backend/device.h"
#include "inference/width.h"

namespace prism::heads {

inline constexpr int kPart = kHeadWidth / 2;  // 続けて置く次元

// 射影の列 column を置く、行の中の位置。
__host__ __device__ constexpr int placeOf(int column) {
  return column / kPart % 2 * (kAttention / 2) + column / kHeadWidth * kPart + column % kPart;
}

// 行の中の位置 place に置く、射影の列。
__host__ __device__ constexpr int columnAt(int place) {
  const int part = place / (kAttention / 2);
  const int head = place % (kAttention / 2) / kPart;
  return head * kHeadWidth + part * kPart + place % kPart;
}

// [K V] の行での、射影の列 column の位置。
__host__ __device__ constexpr int keyValuePlace(int column) {
  return column / kAttention * kAttention + placeOf(column % kAttention);
}

}  // namespace prism::heads
