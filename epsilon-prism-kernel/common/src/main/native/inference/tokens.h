// グローバルメモリの領域と、トークンの位置。
#pragma once

#include <type_traits>

#include "backend/device.h"

namespace prism {

inline constexpr int kMaxRowTokens = 160;  // 1 行のトークンの数の上限

// グローバルメモリの 1 つの領域。limit は、data から読み書きしてよい要素の数（境界検査つきのビルドが使う）。
template <class T>
struct Span {
  T* data;
  size_t limit;

  // 読むだけの領域として渡す。
  template <class U, std::enable_if_t<std::is_same_v<U, const T> && !std::is_const_v<T>, int> = 0>
  __host__ __device__ constexpr operator Span<U>() const {
    return {data, limit};
  }

  // first 番目の要素から後ろ。大きさだけを数える時は先頭を null のままにする。
  __host__ __device__ constexpr Span from(size_t first) const {
    return {data == nullptr ? nullptr : data + first, limit - first};
  }
};

// トークンの並び: 行 r の位置 p（局 0、席 1..S、牌 S+1..F−1、イベント F..）が、トークンの軸の何番目かを求める。軸は型ごとの領域を
// 続けたもの（局 R・席 S·R・牌 T·R・イベント N_E）で、入力のトークンの軸と同じ。
struct TokenLayout {
  int rows;
  int seats;
  int tiles;

  __host__ __device__ __forceinline__ int fixed() const { return 1 + seats + tiles; }

  __device__ __forceinline__ int index(int row, int firstEvent, int position) const {
    if (position == 0) {
      return row;
    }
    if (position <= seats) {
      return rows + seats * row + position - 1;
    }
    if (position < fixed()) {
      return (1 + seats) * rows + tiles * row + position - 1 - seats;
    }
    return fixed() * rows + firstEvent + position - fixed();
  }

  // 位置の型（0 局、1 席、2 牌、3 イベント）。
  __device__ __forceinline__ int type(int position) const {
    return position == 0 ? 0 : position <= seats ? 1 : position < fixed() ? 2 : 3;
  }

  // 局・席・牌のトークンの番号 t（< F·R）から、行と行の中の位置を求める。
  __device__ __forceinline__ void locate(int token, int& row, int& position) const {
    if (token < rows) {
      row = token;
      position = 0;
    } else if (token < (1 + seats) * rows) {
      const int u = token - rows;
      row = u / seats;
      position = 1 + u % seats;
    } else {
      const int u = token - (1 + seats) * rows;
      row = u / tiles;
      position = 1 + seats + u % tiles;
    }
  }

  // 局・席・牌のトークンの、行ごとに局・席・牌の順に並べた配列での番号。
  __device__ __forceinline__ int rowMajor(int token) const {
    int row, position;
    locate(token, row, position);
    return row * fixed() + position;
  }
};

}  // namespace prism
