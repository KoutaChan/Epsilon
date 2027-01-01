// 打つ価値（Actor）の推論。式は actor_forward.h と同じで、係数を、行列積のタイルの並びに直した写しから読む。
//
// 層の入力と重みは FP16、足し込みは FP32。最後の層は出力との積だけが要るので、出力の重みを先に掛けておく:
//
//   v = x·w + y₂·o + y₃·q + c、q = ½·A₃ᵀ·o、c = ½·b₃·o
#pragma once

#include "inference/tokens.h"
#include "inference/transition/actor_layout.h"

namespace prism::PRISM_RULE::actor {

inline constexpr int kTiles = kHidden / kMatrixTile;      // 隠れ層のタイルの数
inline constexpr int kInputTiles = kInput / kMatrixTile;  // 入力のタイルの数
inline constexpr int kProducts = kLayers - 1;             // 行列積で計算する、残差ブロックの層の数

// 隠れ層の成分ごとの値。タイルの偶数番目の 8 つと、奇数番目の 8 つに分ける。
using UnitTable = float[kTiles][2][kMatrixTile / 2];

struct alignas(16) ActorTables {
  uint16_t projection[kInputTiles][kTiles][kMatrixTile][kMatrixTile];  // W [入力のタイル, 出力のタイル, 出力, 入力]
  uint16_t direct[kInputTiles][2][kMatrixTile];  // 直結の重み。丸めた値と、その残りを丸めた値の 2 枚
  // A₀〜A₂ [層, 出力のタイル, 入力のタイル, 出力, 入力]。タイルの中の入力は、偶数番目の 8 つ、奇数番目の 8 つの順。
  uint16_t blocks[kProducts][kTiles][kTiles][kMatrixTile][kMatrixTile];
  UnitTable bias[1 + kProducts];  // W と A₀〜A₂
  UnitTable readout[2];           // o と q
  float offset;                   // c
};

struct ActorArgs {
  Span<const uint16_t> input;  // 遷移の表現 [遷移, 256]（FP16）
  const ActorTables* tables;
  Span<float> value;  // [遷移]
  int transitions;
};

// actor_layout.h の並びの係数から、写しを作る。
void launchActorTables(const float* weights, ActorTables* tables, gpu::Stream stream);
void launchActor(const ActorArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::actor
