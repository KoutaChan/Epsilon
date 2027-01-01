package com.epsilon.prism.train.collect;

import com.epsilon.prism.train.compare.SpreadModel;
import com.epsilon.prism.train.compare.SpreadNet;
import java.util.Arrays;

/** 局が終わった後で、枝を打つ確率に掛ける倍率を決める。どのスレッドからも読める。 */
final class LateSelection {
  private static final double LOW = .2;
  private static final double HIGH = 6;

  static final class Work {
    private final SpreadNet.Work net;
    private final SpreadNet.Work noise;

    Work(int inputs) {
      net = new SpreadNet.Work(inputs + Ending.INPUTS);
      noise = new SpreadNet.Work(inputs);
    }
  }

  private final SpreadNet net;
  private final double[] weights;
  private final SpreadModel.Estimate noise;
  private final double balance;
  private final double row;
  private final double fixed;
  private final double slope;
  private final double level;

  LateSelection(
      SpreadNet net,
      SpreadModel.Estimate noise,
      double balance,
      double row,
      double[][] clues,
      double[] prices,
      double[] widths,
      double[] scales) {
    this.net = net;
    weights = net.weights();
    this.noise = noise;
    this.balance = balance;
    this.row = row;
    // 枝1本の費用を、打った手の後の判断の数の一次式で見積もる。
    int n = clues.length;
    double x = 0;
    double y = 0;
    double xx = 0;
    double xy = 0;
    for (int i = 0; i < n; i++) {
      double p = passed(clues[i]);
      x += p / n;
      y += prices[i] / n;
      xx += p * p / n;
      xy += p * prices[i] / n;
    }
    slope = Math.max(0, (xy - x * y) / Math.max(1e-9, xx - x * x));
    fixed = Math.max(1, y - slope * x);
    var heights = new double[n];
    var work = new Work(clues[0].length - Ending.INPUTS);
    for (int i = 0; i < n; i++) heights[i] = raw(clues[i], widths[i], work);
    // 選び直す前の局面の上で、倍率の平均が1になるようにする。
    double low = 0;
    double high = 1e9;
    double whole = Arrays.stream(scales).sum();
    for (int k = 0; k < 80; k++) {
      double middle = Math.sqrt(Math.max(low, 1e-12) * high);
      double sum = 0;
      for (int i = 0; i < n; i++) sum += scales[i] * Math.clamp(heights[i] / middle, LOW, HIGH);
      if (sum > whole) low = middle;
      else high = middle;
    }
    level = high;
  }

  private static double passed(double[] clues) {
    return clues[clues.length - Ending.INPUTS + Ending.PASSED] * Ending.LONG;
  }

  /** 重みを掛けた雑音の大きさを、費用の平方根で割った値。branches は枝の数。 */
  private double raw(double[] clues, double branches, Work work) {
    double weight =
        Math.pow(noise.spread(clues, work.noise) + SpreadModel.FLOOR, -2 * balance)
            * Math.pow((branches + 1) / 2, -2);
    double cost = row + branches * (fixed + slope * passed(clues));
    return Math.sqrt(net.predict(weights, clues, work.net) * weight * branches / cost);
  }

  /** 枝を打つ確率に掛ける倍率。平均は1。 */
  double height(double[] clues, int branches, Work work) {
    return Math.clamp(raw(clues, branches, work) / level, LOW, HIGH);
  }
}
