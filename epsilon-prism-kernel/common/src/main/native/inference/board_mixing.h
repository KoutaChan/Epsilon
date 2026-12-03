// 牌のトークンを近傍の組ごとに足して混ぜる盤の段と、盤の後の固定トークンの射影。
#pragma once

#include <cstddef>
#include <cstdint>

#include "inference_runtime.h"

namespace prism::board {
using Stream = gpu::Stream;

// 盤の段の数と幅、読む牌の入力の列。boards は全ての段の数、entries は埋め込みの直後に置く段の数。
struct Shape {
  int boards, entries, channels, groups;
  int hand, unseen, dora, red, meld, green, nuki, rawChannels, meldKinds;
};
// 牌の入力から作る生の値のうち、副露より前に置く数（手牌 4・見えていない枚数 4・ドラ・赤・緑）。
constexpr int kMeldChannel = 11;
enum Meld { kChi, kPon, kKan, kNuki, kMeldKinds };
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
void normalizedProjection(const uint16_t* residual, const float* gain, float epsilon, const uint16_t* weight,
                          const float* bias, int rows, int hidden, int outputs, uint16_t* dest, uint16_t* scratch,
                          Stream stream);
void normalize(const uint16_t* residual, const float* gain, float epsilon, int rows, int hidden, uint16_t* dest,
               Stream stream);
void candidateMemory(const uint16_t* state, const uint16_t* weight, const float* bias, int rows, int seats, int tiles,
                     int hidden, uint16_t* dest, uint16_t* scratch, Stream stream);
}  // namespace prism::board
