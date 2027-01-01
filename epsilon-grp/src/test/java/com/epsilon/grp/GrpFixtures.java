package com.epsilon.grp;

import com.epsilon.mahjong.rules.Variant;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.Random;
import java.util.Set;

/** テストで使うネットワークと卓。com.epsilon.grp と grp.train のテストが共有する。 */
public final class GrpFixtures {

  private GrpFixtures() {}

  /** 全てのフィールド。幅は四人打ちで 40、三人打ちで 26。 */
  public static Set<GrpField> plainFields() {
    return EnumSet.range(GrpField.ROUND, GrpField.GAP);
  }

  public static GrpShape shape(Variant variant, int hidden, boolean phaseHeads) {
    return new GrpShape(variant, plainFields(), hidden, phaseHeads);
  }

  /**
   * GrpNetwork を作る。重みは平均 0 の正規分布から引き、乱数の種で決まる。
   *
   * @param scale 重みの標準偏差
   */
  public static GrpNetwork network(GrpShape shape, long seed, double scale) {
    Random random = new Random(seed);
    float[] weights = new float[GrpTensor.starts(shape)[GrpTensor.values().length]];
    for (int index = 0; index < weights.length; index++) {
      weights[index] = (float) (random.nextGaussian() * scale);
    }
    return GrpNetwork.of(shape, weights);
  }

  /** 半荘が続く卓をランダムに作る。点は 100 点の倍数で、和は席の数 × 配給点 − 供託の点。4 回に 1 回は、2 席を同点か 100 点差にする。 */
  public static GrpState state(Variant variant, Random random) {
    int seats = variant.seats();
    int sticks = random.nextInt(4);
    int units = (seats * variant.startPoints() - Variant.DEPOSIT * sticks) / 100;
    int[] cuts = new int[seats + 1];
    for (int cut = 1; cut < seats; cut++) {
      cuts[cut] = random.nextInt(units + 1);
    }
    cuts[seats] = units;
    Arrays.sort(cuts, 1, seats);
    int[] scores = new int[seats];
    for (int seat = 0; seat < seats; seat++) {
      scores[seat] = (cuts[seat + 1] - cuts[seat]) * 100;
    }
    if (random.nextInt(4) == 0) {
      int a = random.nextInt(seats);
      int b = (a + 1 + random.nextInt(seats - 1)) % seats;
      int total = scores[a] + scores[b];
      scores[a] = total / 200 * 100;
      scores[b] = total - scores[a];
    }
    return new GrpState(
        variant, random.nextInt(variant.finalRound() + 1), random.nextInt(6), sticks, scores);
  }
}
