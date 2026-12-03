// 牌のトークンを近傍の組ごとに足して混ぜる盤の段と、盤の後の固定トークンの射影。
#pragma once

#include <cstddef>
#include <cstdint>

#include "board_layout.h"
#include "inference_device.h"

namespace prism::board {
using Stream = gpu::Stream;

constexpr int kChunk = 4096;

struct Neighbors {
  const uint64_t* sets;     // 空の集合、牌 1 枚ずつの集合、2 枚以上の異なる集合の順
  const uint16_t* indices;  // [クエリの牌, 組] → 集合の番号
  int count;
};

struct BoardWeights {
  const float* gain;
  const uint16_t *down, *mix, *up;
};

size_t scratchElements(const Shape& shape, int hidden);
void mix(const Shape& shape, BoardWeights weights, bool entry, Neighbors neighbors, const uint8_t* categories,
         int stride, int rows, int seats, int tiles, int hidden, float epsilon, uint16_t* residual, uint16_t* scratch,
         Stream stream);
// 層の後の盤の段を通し、その牌に次の層の正規化を掛けて normalized に書く。
void mixNormalized(const Shape& shape, BoardWeights weights, Neighbors neighbors, int rows, int tiles, int hidden,
                   float epsilon, uint16_t* residual, const float* nextGain, uint16_t* normalized, uint16_t* scratch,
                   Stream stream);
void normalizedProjection(const uint16_t* residual, const float* gain, float epsilon, const uint16_t* weight,
                          const float* bias, int rows, int hidden, int outputs, uint16_t* dest, uint16_t* scratch,
                          Stream stream);
// 局・席・牌の全てのトークンに最後の正規化を掛けて state に書き、候補のキーとバリューを行の順に dest へ書く。
void candidateMemory(const uint16_t* residual, const float* gain, float epsilon, const uint16_t* weight,
                     const float* bias, int rows, int seats, int tiles, int hidden, uint16_t* state, uint16_t* dest,
                     uint16_t* scratch, Stream stream);
}  // namespace prism::board
