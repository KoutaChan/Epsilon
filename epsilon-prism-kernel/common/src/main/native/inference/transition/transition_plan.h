// V4 のネットワークの推論の計画。
#pragma once

#include <memory>

#include "inference/plan.h"

namespace prism {

// 宣言の、入力の列より後を読み、今のデバイスに計画を作る。名前空間のルールは、入力のルールと同じこと。
namespace four::transition {
std::unique_ptr<InferencePlan> openPlan(const InputSchema& input, IntReader& declaration, gpu::Stream stream);
}
namespace three::transition {
std::unique_ptr<InferencePlan> openPlan(const InputSchema& input, IntReader& declaration, gpu::Stream stream);
}

}  // namespace prism
