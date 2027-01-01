// V3 の 2 段目。候補の z1 から全トークンを読み直し、z と B を書く。
#pragma once

#include "inference/composed/discard_value.h"
#include "inference/input_batch.h"
#include "inference/relation_layout.h"

namespace prism::composed {

struct RereadWeights {
  Span<const float> queryNorm;
  Span<const uint16_t> query;  // [A, H]
  Span<const float> queryBias;
  Span<const uint16_t> output;  // [H, A] の写し
  Span<const float> outputBias;
  Span<const float> codeKey;
  Span<const float> codeValue;
};

struct RereadArgs {
  Span<uint16_t> transition;    // [遷移, H]、z1 を z で上書きする
  Span<const uint16_t> memory;  // [R, F, 2A] に [イベント, 2A] が続く
  TransitionTable category;
  RowTable rows;
  Span<const uint8_t> code;  // [遷移, F]
  Span<const uint8_t> relation;
  RelationColumns columns;
  Span<const uint8_t> tileRelation;
  RereadWeights weights;
  DiscardArgs discard;
  TokenLayout layout;
  int transitions;
  int keyCodes;  // 遷移のコードの数。イベントのコードはこの後ろに続く
  float epsilon;
};

void launchReread(const RereadArgs& args, gpu::Stream stream);
}  // namespace prism::composed
