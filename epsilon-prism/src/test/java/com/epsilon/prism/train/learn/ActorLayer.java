package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.index.NDIndex;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.TransitionValue;

/** 偏りの項を持つ層。行は出力ごとに、入力の数だけの重みと、偏りの項。 */
record ActorLayer(int start, int inputs, int outputs) {
  int row(int output) {
    return start + output * (inputs + 1);
  }

  /** 候補表現を直結する形の、射影と、残差ブロック 2 個の 4 層。 */
  static ActorLayer[] layers() {
    int input = PrismShape.V4.HIDDEN;
    int width = TransitionValue.WIDTH;
    int first = input + width * (input + 1);
    int layer = width * (width + 1);
    return new ActorLayer[] {
      new ActorLayer(input, input, width),
      new ActorLayer(first, width, width),
      new ActorLayer(first + layer, width, width),
      new ActorLayer(first + 2 * layer, width, width),
      new ActorLayer(first + 3 * layer, width, width)
    };
  }

  /** カーネルが読む 1 列の重みから、遷移の価値を独立に計算する。 */
  static NDArray values(NDArray weights, NDArray z) {
    var square = z.square().mean(new int[] {1}, true);
    var x = z.div(square.add(1e-6f).sqrt());
    var layers = ActorLayer.layers();
    NDArray y = linear(weights, layers[0], x).tanh();
    for (int k = 1; k < layers.length; k += 2) {
      var inner = linear(weights, layers[k], y).tanh();
      y = y.add(linear(weights, layers[k + 1], inner).mul(.5f));
    }
    int width = (int) x.getShape().get(1);
    int hidden = (int) y.getShape().get(1);
    long size = weights.size();
    var direct = weights.get(new NDIndex("0:" + width)).reshape(width, 1);
    var output = weights.get(new NDIndex((size - hidden) + ":" + size)).reshape(hidden, 1);
    return x.matMul(direct).add(y.matMul(output)).reshape(-1);
  }

  private static NDArray linear(NDArray weights, ActorLayer layer, NDArray input) {
    int width = layer.inputs() + 1;
    var rows =
        weights
            .get(new NDIndex(layer.start() + ":" + (layer.start() + layer.outputs() * width)))
            .reshape(layer.outputs(), width);
    var matrix = rows.get(new NDIndex(":, :{}", layer.inputs()));
    return input.matMul(matrix.transpose()).add(rows.get(new NDIndex(":, {}", layer.inputs())));
  }
}
