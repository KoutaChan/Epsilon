// 局・席・牌のトークンの残差から作る、各層の Attention の Q・K・V と、候補の層と読み直しが読むキーとバリュー。
#pragma once

#include "inference/rule.h"
#include "inference/tokens.h"

namespace prism::PRISM_RULE::transition {

// [Q K V] = ⌊r·(x·⌊W_qkv·g⌉ᵀ) + b_qkv⌉。x は残差、r = 1/rms(x)。
struct ProjectionArgs {
  Span<const uint16_t> x;       // [トークン, H]
  Span<const uint16_t> weight;  // W_qkv·g [3A, H] の写し
  Span<const float> bias;       // [3A]
  Span<uint16_t> query;         // [R, F, A]
  Span<uint16_t> keyValue;      // [R, F, 2A]
  TokenLayout layout;
  float epsilon;
};

// y = ⌊⌊x·⌊r⌉⌉·g⌉、[K V] = ⌊y·W_kvᵀ + b_kv⌉。最後の層の後の正規化と、候補の Attention のキーとバリュー。
struct MemoryArgs {
  Span<const uint16_t> x;       // [トークン, H]
  Span<const float> gain;       // g [H]
  Span<const uint16_t> weight;  // W_kv [2A, H] の写し
  Span<const float> bias;       // [2A]
  Span<uint16_t> state;         // y [トークン, H]
  Span<uint16_t> memory;        // [R, F, 2A]
  TokenLayout layout;
  float epsilon;
};

// [K V] = ⌊y·W_kvᵀ + b_kv⌉。読み直しのキーとバリュー。
struct RereadMemoryArgs {
  Span<const uint16_t> state;   // y [トークン, H]
  Span<const uint16_t> weight;  // W_kv [2A, H] の写し
  Span<const float> bias;       // [2A]
  Span<uint16_t> memory;        // [R, F, 2A]
  TokenLayout layout;
};

void launchProjection(const ProjectionArgs& args, gpu::Stream stream);
void launchMemory(const MemoryArgs& args, gpu::Stream stream);
void launchRereadMemory(const RereadMemoryArgs& args, gpu::Stream stream);

}  // namespace prism::PRISM_RULE::transition
