package com.epsilon.prism.train.compare;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.RiichiState;
import java.util.Arrays;

/** 打ち比べる前に決まっている局面の条件のうち、散らばりの見積もりに使う物。 */
public final class SpreadInputs {

  private static final int KINDS = Kind.values().length;

  /** 局の番号の区分。これより後の局は最後の区分にまとめる。 */
  private static final int ROUNDS = 9;

  private static final int MAX_HONBA = 5;

  private final Variant variant;
  private final int others;

  public SpreadInputs(Variant variant) {
    this.variant = variant;
    others = variant.seats() - 1;
  }

  /** 条件の数。 */
  public int size() {
    return KINDS + ROUNDS + 2 * others + 8;
  }

  /**
   * 条件を to の先頭から並べる。
   *
   * @param depth 本筋の局面なら 0。打ち比べの途中の局面なら正
   */
  public void read(Observation observation, Kind kind, int depth, double[] to) {
    Arrays.fill(to, 0, size(), 0);
    to[kind.ordinal()] = 1;
    to[KINDS + Math.min(observation.kyoku(), ROUNDS - 1)] = 1;
    int at = KINDS + ROUNDS;
    to[at++] = observation.remainingWall() / (double) variant.liveWall();
    to[at++] = depth > 0 ? 1 : 0;
    to[at++] = riichi(observation, 0) ? 1 : 0;
    int threats = 0;
    for (int seat = 1; seat <= others; seat++) {
      if (riichi(observation, seat)) threats++;
    }
    to[at + threats] = 1;
    at += others + 1;
    to[at++] = observation.dealer() == 0 ? 1 : 0;
    to[at++] = Math.min(observation.honba(), MAX_HONBA) / (double) MAX_HONBA;
    to[at++] = observation.absoluteSeat(0) / (double) others;
    double points = variant.startPoints();
    int own = observation.score(0);
    for (int seat = 1; seat <= others; seat++) {
      to[at + seat - 1] = (observation.score(seat) - own) / points;
    }
    Arrays.sort(to, at, at + others);
    to[at + others] = own / points - 1;
  }

  private static boolean riichi(Observation observation, int seat) {
    return observation.riichi(seat) != RiichiState.NONE;
  }
}
