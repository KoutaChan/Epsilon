// 並べたネットワークの推論の計画。
#pragma once

#include <cstddef>

#include "inference/input_batch.h"
#include "inference/width.h"

namespace prism {

inline constexpr int kProjected = 16;  // 縮めた表現の幅

// 1 回の提出で計算する、続きの番号のネットワーク。
struct NetworkRange {
  int first;
  int count;
};

// 1 回の提出の出力。
struct Output {
  float*
      values;  // 書く先（ホスト）。ネットワークごとに、手ごとの価値の後に、先頭から learnerActions 個の手の表現が続く
  int learnerActions;
  const float* projection;  // 表現を縮める射影 [H, kProjected]（ホスト）。無ければ null で、表現は H 個のまま

  // 1 本のネットワークの出力の数。
  size_t perNetwork(int actions) const {
    return actions + static_cast<size_t>(learnerActions) * (projection == nullptr ? kHidden : kProjected);
  }
};

// 宣言された形のネットワークの重みと、ネットワークが順に使う作業領域をデバイスに持ち、1 本のストリームへ仕事を積む。どの関数も、計画のデバイスを
// 選んだスレッドから呼ぶ。
class InferencePlan {
 public:
  virtual ~InferencePlan() = default;

  virtual int networks() const = 0;
  // 1 本のネットワークの、重みのバイト列の大きさ。
  virtual size_t weightBytes() const = 0;
  // 1 本のネットワークの重みを替える。写しを作り終えてから返る。
  virtual void publish(int network, const void* weights, size_t bytes) = 0;
  // 入力の写しと計算と出力の写しを、ストリームに積む。input と output の指す先は、積んだ仕事が終わるまで替えないこと。
  virtual void submit(const void* input, const Batch& batch, NetworkRange networks, const Output& output) = 0;
};

}  // namespace prism
