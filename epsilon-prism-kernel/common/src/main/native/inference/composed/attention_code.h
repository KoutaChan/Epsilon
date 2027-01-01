// 関係のコードのワードと、それが引くバイアスの表の並び。
//
// ワードは、区分 0・1、2・3、4・5 の組のフィールドを 3 つと、区分 6 のフィールドを持つ。どのフィールドの値も、表の項のバイトの位置になっている。
//
// 表は [ヘッドの対, kBiasEntries, 2] の FP32。組 τ（< 3）の項は ρ[32τ + a] + ρ[32τ + 16 + b]（a・b は区分 2τ・2τ + 1 のコード）で、その後に区分 6 の項が続く。
// どれも kLog2e を掛けてある。区分 6 のコードは 10 以下なので、15 を行の外のキーの印にして、その項を −∞ にする。
//
// ワードは、行の中の 16 トークンのタイルの対（クエリ、キー）ごとに kCodeWords 個ずつ並ぶ。ワード t は、lane = t / 8、v = t % 8 として、
// クエリのタイルの lane % 16 番目と、キーのタイルの 2v + lane / 16 番目の対を持つ。
#pragma once

#include "backend/device.h"
#include "inference/composed/limits.h"
#include "inference/relation_layout.h"

namespace prism::composed {

inline constexpr int kCodeWords = 256;

// 行 row の、タイルの対の先頭のワード。
__host__ __device__ __forceinline__ size_t codeIndex(int row, int queryTile, int keyTile) {
  return ((static_cast<size_t>(row) * kRowTiles + queryTile) * kRowTiles + keyTile) * kCodeWords;
}

inline constexpr int kPairTables = 3;
inline constexpr int kPairEntries = kRelationEntries * kRelationEntries;
inline constexpr int kBiasEntries = kPairTables * kPairEntries + kRelationEntries;
static_assert(2 * kPairTables + 1 == kRelationSegments, "three pairs and the last segment cover the segments");

// 組 τ のフィールドは bit 3 + 8τ から 8 bit、区分 6 のフィールドは bit 27 から 4 bit。
inline constexpr int kEntryShift = 3;
inline constexpr uint32_t kEntryBytes = 1u << kEntryShift;  // 表の項（2 ヘッドの FP32）のバイト数
inline constexpr int kLastShift = 8 * kPairTables + kEntryShift;
inline constexpr uint32_t kPaddedKeyCode = (kRelationEntries - 1u) << kLastShift;  // 行の外のキー

// ワード code が、組 table の表と区分 6 の表で引く項の、表の先頭からのバイトの位置。
__host__ __device__ constexpr uint32_t pairTableOffset(uint32_t code, int table) {
  return (code >> (8 * table)) & ((kPairEntries - 1u) << kEntryShift);
}
__host__ __device__ constexpr uint32_t lastTableOffset(uint32_t code) {
  return (code >> (8 * kPairTables)) & ((kRelationEntries - 1u) << kEntryShift);
}

// 組の表で、コードの対 (a, b) が引く項と、その逆。1 度に読む 16 lane は、a がほぼそろい、b がばらつく。下の 4 bit を a ^ b にして、違う b の読み込みを共有メモリの違うバンクに分ける。
__host__ __device__ constexpr int pairTableEntry(int a, int b) { return (a ^ b) | b << 4; }
__host__ __device__ constexpr int pairTableFirst(int entry) { return (entry ^ (entry >> 4)) & 15; }
__host__ __device__ constexpr int pairTableSecond(int entry) { return entry >> 4; }

// 区分のコードからワードを作る。
__host__ __device__ constexpr uint32_t attentionCode(const int (&segments)[kRelationSegments]) {
  uint32_t code = static_cast<uint32_t>(segments[kRelationSegments - 1]) << kLastShift;
  for (int table = 0; table < kPairTables; ++table) {
    code |= static_cast<uint32_t>(pairTableEntry(segments[2 * table], segments[2 * table + 1]))
            << (8 * table + kEntryShift);
  }
  return code;
}

}  // namespace prism::composed
