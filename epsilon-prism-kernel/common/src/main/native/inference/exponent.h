#pragma once

namespace prism {

// 指数は 2 の冪で計算する（e^x = 2^(x·kLog2e)）。冪に来る値を作る重みの写しには、この倍率を先に掛けておく。
inline constexpr float kLog2e = 1.4426950408889634f;

}  // namespace prism
