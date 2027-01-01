package com.epsilon.prism.train.learn;

import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.model.Module;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.TransitionNetwork;
import com.epsilon.prism.train.compare.Finish;
import java.util.Arrays;

/** 1 本のネットワークに、学習の時だけ使う順位と終わり方の頭を足す。 */
final class TrainingModel extends Module {
  private static final int WIDTH = PrismShape.V4.HIDDEN;
  private static final double OUTPUT = .004;
  private static final double RESIDUAL = .001;
  private static final int AXES = 3;

  final TransitionNetwork network;

  TrainingModel(PrismShape.V4 shape, InputFormat format) {
    network = addChildBlock("play", new TransitionNetwork(shape, format));
    addChildBlock("discardValue", new Discard(format));
    addChildBlock("gates", new Gates(format));
    addChildBlock("placement", new Placement(format.seats()));
    addChildBlock("finish", new Ending(format));
  }

  /** 打牌の表現と厳密な数値から、順位の 3 軸を読む。 */
  private static final class Discard extends Module {
    Discard(InputFormat format) {
      int exacts = format.width(Tensor.DISCARD_EXACT);
      int residuals = format.seats() - 1;
      gain("norm", WIDTH);
      weight("hidden", WIDTH, WIDTH);
      bias("hiddenBias", WIDTH);
      readout("output", WIDTH, OUTPUT);
      zeros("exact", exacts);
      // カーネルは入力ごとに残差を並べる。初期値の分母は入力の数の平方根。
      weight("residual", WIDTH, residuals, RESIDUAL * Math.sqrt((double) residuals / WIDTH));
      zeros("residualExact", exacts, residuals);
    }
  }

  /** 立直・応答・手番のゲート。手と基準の手と局をつないで読む。 */
  private static final class Gates extends Module {
    Gates(InputFormat format) {
      long kinds = format.roles().stream().filter(ActionRole::gate).count();
      int exacts = format.width(Tensor.ACTION_EXACT);
      int residuals = format.seats() - 1;
      gain("norm", WIDTH);
      weight("hidden", WIDTH, 3L * WIDTH);
      bias("hiddenBias", WIDTH);
      zeros("kindOffset", kinds, WIDTH);
      zeros("exactProjection", kinds, WIDTH, exacts);
      weight("output", kinds, WIDTH, OUTPUT);
      zeros("outputBias", kinds);
      zeros("exactOutput", kinds, exacts);
      weight("residual", kinds * residuals, WIDTH, RESIDUAL);
      zeros("residualBias", kinds, residuals);
      zeros("residualExact", kinds, residuals, exacts);
    }
  }

  /** 局と各席から、順位ごとの基準と 3 軸の係数を読む。 */
  private static final class Placement extends Module {
    Placement(int seats) {
      int outputs = (1 + AXES) * seats;
      weight("hidden", WIDTH, (1L + seats) * WIDTH);
      bias("bias", WIDTH);
      weight("projection", outputs, WIDTH, OUTPUT);
      zeros("offset", outputs);
    }
  }

  /** 手と局から、局の終わり方の問いごとのロジットを読む。 */
  private static final class Ending extends Module {
    Ending(InputFormat format) {
      int classes = Arrays.stream(Finish.of(format.variant()).classes()).sum();
      gain("norm", WIDTH);
      zeros("own", classes, 2L * WIDTH);
      bias("ownBias", classes);
    }
  }

  /**
   * 順位の基準と、平均順位の傾き、上位側と下位側の曲がりの初めの値。
   * 一様分布の softmax の微分を打ち消すため、和が 0 の各軸を席の数倍にする。
   */
  static float[] coefficients(int seats) {
    var start = new float[(1 + AXES) * seats];
    for (int rank = 0; rank < seats; rank++) {
      start[seats + rank] = (float) (seats * .18 * (seats - 1 - 2 * rank));
    }
    for (int axis = 0; axis < 2; axis++) {
      int first = (2 + axis) * seats + axis * (seats - 3);
      start[first] = seats;
      start[first + 1] = -2 * seats;
      start[first + 2] = seats;
    }
    return start;
  }
}
