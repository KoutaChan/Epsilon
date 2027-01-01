package com.epsilon.prism.train.learn;

import static com.epsilon.prism.model.TransitionValue.BLOCKS;
import static com.epsilon.prism.model.TransitionValue.WIDTH;

import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.TransitionValue;
import java.util.LinkedHashMap;
import java.util.Map;

/** {@link TransitionValue} の重みを、出力ごとに入力の重みとバイアスを並べた 1 列に写す。 */
final class ValueLayout {
  private static final int INPUT = PrismShape.V4.HIDDEN;
  static final int CENTERS = INPUT + 2 * BLOCKS * WIDTH;
  static final int SIZE = INPUT + WIDTH * (INPUT + 1) + 2 * BLOCKS * WIDTH * (WIDTH + 1) + WIDTH;

  /** 連続する配列の要素 i に対応する、1 列の中の位置。 */
  private record Span(int first, int columns, int stride) {
    int index(int i) {
      return first + i / columns * stride + i % columns;
    }
  }

  private final Map<String, Span> spans = new LinkedHashMap<>();

  ValueLayout() {
    spans.put("value.direct", new Span(0, INPUT, INPUT));
    int at = layer("projection", INPUT, INPUT);
    for (int i = 0; i < BLOCKS; i++) {
      at = layer("inner" + i, at, WIDTH);
      at = layer("outer" + i, at, WIDTH);
    }
    spans.put("value.output", new Span(at, WIDTH, WIDTH));
  }

  private int layer(String name, int at, int inputs) {
    spans.put("value." + name, new Span(at, inputs, inputs + 1));
    spans.put("value." + name + "Bias", new Span(at + inputs, 1, inputs + 1));
    return at + WIDTH * (inputs + 1);
  }

  void pack(String name, float[] source, float[] packed) {
    var span = spans.get(name);
    for (int i = 0; i < source.length; i++) packed[span.index(i)] = source[i];
  }

  void unpack(String name, float[] packed, float[] target) {
    var span = spans.get(name);
    for (int i = 0; i < target.length; i++) target[i] = packed[span.index(i)];
  }
}
