#pragma once
#include "inference/composed/attention_rows.h"
#include "inference/input_batch.h"

namespace prism::composed {

enum class Attention { kFolded, kProjectEvents, kCopyEvents };

struct AttentionArgs {
  TokenLayout layout;
  RowTable rows;
  Span<const int32_t> rowOrder;  // 組ごとに並べた行
  Span<const uint32_t> codes;
  Span<const float> bias;      // 関係のバイアスの表
  Span<const uint16_t> input;  // 層 0 は折り込んだ [トークン, 3A]、後の層は正規化した [トークン, H]
  Span<const uint16_t> qkv;    // ヘッドの対ごとの W_qkv の写し
  Span<const float> qkvBias;
  Span<const uint16_t> eventKeyValue;  // 層 2 の [イベント, 2A]
  Span<uint16_t> o;                    // [クエリ, A]
};

struct QkvFragmentArgs {
  Span<const uint16_t> qkv;  // [3A,H]
  Span<uint16_t> fragments;  // [ヘッドの対,H/16,2,3,2,16,8]
};

void launchAttention(Attention mode, const AttentionArgs& args, const int (&starts)[kAttentionGroups + 1],
                     gpu::Stream stream);
void launchQkvFragments(const QkvFragmentArgs& args, gpu::Stream stream);

}  // namespace prism::composed
