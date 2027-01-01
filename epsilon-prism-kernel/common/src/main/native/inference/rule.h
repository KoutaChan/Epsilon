// ルールごとに違う数。V4 の推論と学習のカーネルは、同じソースをルールごとに 1 回ずつコンパイルし、名前空間 prism::four と prism::three に置く。
// PRISM_RULE は、そのコンパイルのルールの名前。
#pragma once

namespace prism {

namespace four {
inline constexpr int kSeats = 4;
inline constexpr int kTiles = 34;  // 牌の種類
}  // namespace four

namespace three {
inline constexpr int kSeats = 3;
inline constexpr int kTiles = 27;
}  // namespace three

#ifdef PRISM_RULE
namespace PRISM_RULE {
inline constexpr int kFixed = 1 + kSeats + kTiles;  // 1 行の局・席・牌のトークンの数
inline constexpr int kOpponents = kSeats - 1;
inline constexpr float kOpponentScale = kOpponents == 3 ? 0.57735026918962576f : 0.70710678118654752f;  // 1/√kOpponents
}  // namespace PRISM_RULE
#endif

}  // namespace prism
