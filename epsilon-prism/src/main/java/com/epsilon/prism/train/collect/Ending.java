package com.epsilon.prism.train.collect;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.rules.EndKind;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.WinScore;
import com.epsilon.mahjong.shape.HandShape;
import com.epsilon.mahjong.shape.ShapeAnalyzer;
import com.epsilon.mahjong.tile.Tiles;

/** 打った手の続きが局を終えた時に分かる事。枝を打つ前に、枝の結果の散らばりと費用を見積もる手がかりにする。 */
final class Ending {
  static final int INPUTS = 28;

  /** 局面の後の判断の数を置く列と、その単位。 */
  static final int PASSED = 13;

  static final double LONG = 60;

  /** 局の終わりの残り牌を置く列。 */
  private static final int LEFT = 12;

  private final Variant variant;
  private final ShapeAnalyzer analyzer;
  private final HandShape shape = new HandShape();
  private final WinScore score = new WinScore();

  Ending(Variant variant) {
    this.variant = variant;
    analyzer = new ShapeAnalyzer(variant);
  }

  /** 局を終えたエンジンから分かる、席 seat の手がかり。局面ごとに違う列は {@link #complete} で埋める。 */
  double[] read(Engine engine, int seat) {
    var input = new double[INPUTS];
    var over = engine.roundEnd();
    var result = over.outcome();
    int type = 7;
    if (result.winnerCount() > 0) {
      boolean won = false;
      boolean drawn = result.kind() == EndKind.TSUMO;
      for (int i = 0; i < result.winnerCount(); i++) won |= result.winner(i) == seat;
      type = won ? drawn ? 0 : 1 : drawn ? 3 : result.loser() == seat ? 2 : 4;
    } else if (result.kind() == EndKind.EXHAUSTIVE)
      type = (result.tenpaiMask() >> seat & 1) != 0 ? 5 : 6;
    input[4 + type] = 1;
    input[LEFT] = engine.view(seat).liveLeft() / (double) variant.liveWall();
    engine.full().copyHand(seat, shape);
    boolean whole = shape.size() == HandShape.MAX_SIZE - 1;
    int distance = whole ? analyzer.shanten(shape) : 0;
    input[15] = whole && distance == 0 ? 1 : 0;
    input[16] = distance / 3.;
    input[17] = whole ? 0 : 1;
    int riichi = result.riichiMask();
    int delta = over.delta(seat);
    int most = 0;
    for (int s = 0; s < variant.seats(); s++) most = Math.max(most, over.delta(s));
    input[18] = riichi >> seat & 1;
    input[19] = Integer.bitCount(riichi & ~(1 << seat)) / (variant.seats() - 1.);
    input[20] = delta / 8000.;
    input[21] = Math.abs(delta) / 8000.;
    input[22] = most / 8000.;
    return input;
  }

  /** 局面 before で席 seat が手 rival を打った時に、ロンできる他家の基本点の合計。打牌でなければ0。 */
  int exposed(Engine before, int seat, Action rival, RuleWorkspace workspace) {
    if (rival.type() != Action.Type.DAHAI && rival.type() != Action.Type.RIICHI_DAHAI) return 0;
    int copy = rival.selection().red() ? Tiles.RED_COPY : Tiles.RED_COPY + 1;
    int sum = 0;
    int tile = Tiles.physicalId(rival.tile(), copy);
    for (int s = 0; s < variant.seats(); s++)
      if (s != seat && before.full().ronScore(s, tile, seat, workspace, score)) sum += score.base();
    return sum;
  }

  /**
   * 手がかりを input の from 番目から並べる。
   *
   * @param ending {@link #read} の結果
   * @param surprise 局の結果の効用と、局の始めの見込みの差
   * @param passed 局面の後に、この経路で行った判断の数
   * @param before 局面での残り牌の数
   * @param exposed 比べる相手の手の {@link #exposed}
   */
  void complete(
      double[] ending,
      double surprise,
      int passed,
      int before,
      int exposed,
      double[] input,
      int from) {
    System.arraycopy(ending, 0, input, from, INPUTS);
    input[from] = surprise / .3;
    input[from + 1] = Math.abs(surprise) / .3;
    input[from + 2] = Math.min(Math.abs(surprise), .08) / .08;
    input[from + 3] = surprise > 0 ? 1 : 0;
    input[from + PASSED] = passed / LONG;
    input[from + 14] = before / (double) variant.liveWall() - ending[LEFT];
    // 打った手の後に自分の手番がほとんど無かった局面は、結果がほぼ決まっている。
    input[from + 23] = passed < variant.seats() ? 1 : 0;
    input[from + 24] = passed < 3 * variant.seats() ? 1 : 0;
    input[from + 25] = Math.sqrt(passed / LONG);
    input[from + 26] = exposed > 0 ? 1 : 0;
    input[from + 27] = Math.min(exposed, 8000) / 8000.;
  }
}
