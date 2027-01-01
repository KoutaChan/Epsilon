package com.epsilon.prism;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RandomGames;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.shape.HandShape;
import com.epsilon.mahjong.shape.ShapeAnalyzer;
import com.epsilon.mahjong.tile.Tiles;
import java.util.Random;

/** 指定した打ち方で半荘を進め、合法手が 1 つの判断も含む全ての判断と局末を渡す。 */
public final class TableWalk {

  /** 打ち方。 */
  public enum Policy {
    /** 鳴きと槓を選ぶ（公開のイベントが多い局と、槍槓を作る）。 */
    CALLS,
    /** 向聴数が下がる打牌と立直を選び、鳴かない。 */
    GREEDY,
    /** 中張牌から捨て、么九牌と字牌を残す（国士・混全帯・九種九牌の手を作る）。 */
    TERMINALS
  }

  /** 判断の時点と局末を受け取る。エンジンの状態を変えてはならない（写しは作ってよい）。 */
  public interface Visitor {
    /** 判断の時点で、判断する席を 1 つずつ受け取る。 */
    void decision(Engine engine, int slot);

    /** 局末（次の局を配る前）に呼ばれる。 */
    default void roundEnd(Engine engine) {}
  }

  /** この回数に 1 回は、合法手から一様に選ぶ（同じ形ばかりにならないように）。 */
  private static final int EXPLORE = 12;

  private static final int WIN = 1_000;
  private static final int KAN = 900;
  private static final int CALL = 800;
  private static final int RIICHI = 700;
  private static final int NINE_TERMINALS = 600;
  private static final int PASS = 500;
  private static final int DISCARD = 400;
  private static final int SIMPLE = 20;
  private static final int PER_SHANTEN = 10;

  private final Variant variant;
  private final Policy policy;
  private final ShapeAnalyzer shapes;
  private final HandShape hand = new HandShape();
  private final HandShape after = new HandShape();
  private long decisions;
  private long rounds;

  public TableWalk(Variant variant, Policy policy) {
    this.variant = variant;
    this.policy = policy;
    shapes = new ShapeAnalyzer(variant);
  }

  /** 渡した判断の数（作ってからの合計）。 */
  public long decisions() {
    return decisions;
  }

  /** 打ち終えた局の数（作ってからの合計）。 */
  public long rounds() {
    return rounds;
  }

  /**
   * 乱数の種から半荘を続けて打つ。
   *
   * @param seed 半荘と手の選択に使う乱数の種
   * @param games 打つ半荘の数
   * @param visitor 判断と局末を受け取る先
   */
  public void run(long seed, int games, Visitor visitor) {
    RandomGames play = RandomGames.start(variant, seed, this::choose);
    int finished = 0;
    while (finished < games) {
      switch (play.boundary()) {
        case DECISIONS -> {
          Decisions boundary = play.engine.decisions();
          for (int slot = 0; slot < boundary.size(); slot++) {
            visitor.decision(play.engine, slot);
            decisions++;
          }
        }
        case ROUND_END -> {
          visitor.roundEnd(play.engine);
          rounds++;
        }
        case GAME_END -> {}
      }
      if (play.step() == Boundary.GAME_END) {
        finished++;
      }
    }
  }

  /** 打ち方に従って、判断する席の手を選ぶ。値が同じ手からは乱数で選ぶ。 */
  private int choose(Engine engine, int slot, Random random) {
    Decisions boundary = engine.decisions();
    int legal = boundary.legalCount(slot);
    if (legal == 1) {
      return 0;
    }
    if (random.nextInt(EXPLORE) == 0) {
      return random.nextInt(legal);
    }
    engine.full().copyHand(boundary.seat(slot), hand);
    int best = 0;
    int bestValue = Integer.MIN_VALUE;
    for (int index = 0; index < legal; index++) {
      int value =
          value(Action.of(boundary.legal(slot, index))) * PER_SHANTEN + random.nextInt(PER_SHANTEN);
      if (value > bestValue) {
        best = index;
        bestValue = value;
      }
    }
    return best;
  }

  private int value(Action action) {
    return switch (action.type()) {
      case TSUMO_AGARI, RON_AGARI -> WIN;
      case ANKAN, KAKAN, DAIMINKAN -> policy == Policy.CALLS ? KAN : 0;
      case CHI, PON -> policy == Policy.CALLS ? CALL : 0;
      case PASS -> policy == Policy.CALLS ? 0 : PASS;
      case KYUSHU_KYUHAI -> policy == Policy.TERMINALS ? 0 : NINE_TERMINALS;
      case RIICHI_DAHAI -> policy == Policy.GREEDY ? RIICHI - shantenAfter(action.tile()) : 0;
      case DAHAI -> {
        boolean simple = (Tiles.bit(action.tile()) & Tiles.TERMINALS_AND_HONORS) == 0L;
        yield DISCARD
            - shantenAfter(action.tile())
            + (policy == Policy.TERMINALS && simple ? SIMPLE : 0);
      }
      case NUKI -> policy == Policy.TERMINALS ? 0 : CALL;
    };
  }

  private int shantenAfter(int kind) {
    after.copyFrom(hand);
    after.remove(kind);
    return shapes.shanten(after);
  }
}
