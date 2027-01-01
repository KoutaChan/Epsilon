// 関係のコードと、バイアスの表。コードはバッチごとに 1 度、行のトークンの全ての対について作り、全ての層とヘッドが読む。表は、重みを公開する時に層ごとに作る。
#pragma once

#include "inference/input_batch.h"

namespace prism::composed {

struct RelationCodeArgs {
  Span<const uint8_t> relation;  // 関係の属性 [トークン, 幅]
  RelationColumns columns;
  RowTable rows;
  Span<const uint8_t> tileRelation;  // 牌の関係の種類 [牌, 牌]
  Span<uint32_t> codes;              // ワード（並びは attention_code.h）
  TokenLayout layout;
};

struct RelationBiasArgs {
  Span<const float> rho;  // [区分 × コード, ヘッド]
  Span<float> table;      // [ヘッドの対, kBiasEntries, 2]
};

void launchRelationCodes(const RelationCodeArgs& args, gpu::Stream stream);
void launchRelationBias(const RelationBiasArgs& args, gpu::Stream stream);

}  // namespace prism::composed
