// 入力の宣言の後ろから V2・V3 の形と容量を読み、今のデバイスに 1 本の推論の計画を作る。
#pragma once

#include <memory>

#include "inference/plan.h"

namespace prism::composed {

std::unique_ptr<InferencePlan> openPlan(const InputSchema& input, IntReader& declaration, gpu::Stream stream);

}  // namespace prism::composed
