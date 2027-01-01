#pragma once

#include "inference/composed/discard_value.h"
#include "inference/composed/feed_forward.h"
#include "inference/input_batch.h"

namespace prism::composed {

struct CandidateWeights {
  Span<const uint16_t> tileEntry;  // [H, H]
  Span<const float> queryNorm;
  Span<const uint16_t> query;  // [A, H]
  Span<const float> queryBias;
  MlpWeights mlp;
  Span<const float> codeKey;  // [コード, A]
  Span<const float> codeValue;
};

struct CandidateArgs {
  Span<const uint16_t> statics;  // 静的な埋め込み [遷移, H]
  Span<const uint16_t> state;    // [F·R, H]
  Span<const uint16_t> memory;   // [R, F, 2A]
  Span<const uint8_t> code;      // [遷移, F]
  RowTable rows;
  TransitionTable category;
  CandidateWeights weights;
  DiscardArgs discard;
  Span<uint16_t> transition;  // [遷移, H]。V2 は z、V3 は z1
  TokenLayout layout;
  int transitions;
  int ffn;
  float epsilon;
};

void launchCandidate(const CandidateArgs& args, gpu::Stream stream);

}  // namespace prism::composed
