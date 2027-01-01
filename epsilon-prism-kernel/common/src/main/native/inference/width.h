// カーネルが組まれる幅。
#pragma once

namespace prism {

inline constexpr int kHidden = 256;             // 残差の幅 H
inline constexpr int kAttention = kHidden / 2;  // Q・K・V の幅 A
inline constexpr int kHeadWidth = 16;           // ヘッドの次元
inline constexpr int kHeads = kAttention / kHeadWidth;
inline constexpr float kLogitScale = 0.25f;  // 1/√kHeadWidth。q·k に掛ける

}  // namespace prism
