package com.epsilon.prism.train.collect;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Finish;
import com.epsilon.prism.train.compare.Kind;

/** 結果を待っている比較。打った手と、枝で試す手の結果を、選んだ順にそろえる。 */
final class Site {
  private static final long OPEN = 0x6f70656eL;

  /** 最初に預かった局面からの手数と、候補を打つ直前の判断の番号と、全席の選択。 */
  record Fork(int at, int[] serial, int[] choices) {}

  final long key;
  final int seat;
  final int slot;
  final int from;
  final byte[] actions;
  Fork fork;
  private final long[] input;
  private final int legal;
  private final int events;
  private final int remaining;
  private final int depth;
  private final Kind kind;
  private final boolean ready;
  private final double base;
  private final double offered;
  private final float[] ranks;
  private final byte[] finishes;
  private double[] clues;
  private double kept;
  private int pending;
  private int cost;

  Site(
      Observation o,
      long[] input,
      Kind kind,
      Selection.Choice choice,
      int depth,
      double multiplier,
      int seat,
      int slot,
      int from,
      boolean ready) {
    this.input = input;
    this.kind = kind;
    this.depth = depth;
    this.seat = seat;
    this.slot = slot;
    this.from = from;
    this.ready = ready;
    key = choice.key();
    legal = o.legalActions();
    events = o.publicEvents();
    remaining = o.remainingWall();
    base = multiplier * choice.share();
    offered = choice.offered();
    pending = choice.picked().size();
    actions = new byte[pending];
    ranks = new float[o.variant().seats() * pending];
    finishes = new byte[Finish.QUESTIONS * pending];
    for (int i = 0; i < pending; i++) actions[i] = choice.picked().get(i).byteValue();
  }

  /** 元の経路を含め、結果を見て選んだ偏りを打ち消す。 */
  double multiplier() {
    return base / (offered * kept);
  }

  private double expected(double[] ranks, double[] utilities) {
    double sum = 0;
    for (int r = 0; r < utilities.length; r++)
      sum += utilities[r] * ranks[utilities.length * seat + r];
    return sum;
  }

  /** 局の結果を見て、預かった局面から実際に枝を打つか決める。 */
  boolean open(SelfPlay play, Engine engine, HandHistory past, double[] start) {
    double[] utilities = play.progress.utilities;
    double surprise = expected(past.ranks, utilities) - expected(start, utilities);
    var o = play.observation.bind(input, 0);
    play.inputs.read(o, kind, depth, play.hints);
    int exposed = 0;
    for (int c = 1; c < actions.length; c++) {
      exposed =
          Math.max(
              exposed, play.ending.exposed(engine, seat, o.action(actions[c]), play.workspace));
    }
    play.ending.complete(
        past.endings[seat],
        surprise,
        past.count - from,
        remaining,
        exposed,
        play.hints,
        play.inputs.size());
    var late = play.progress.late;
    double height = late == null ? 1 : late.height(play.hints, actions.length - 1, play.foresight);
    kept = Math.min(1, base * height / offered);
    if (Games.uniform(SeedMixer.derive(OPEN, key)) >= kept) return false;
    clues = play.hints.clone();
    return true;
  }

  /** 候補の結果を受け取る。after は、この候補を打った直後までの判断の数。 */
  void settle(SelfPlay play, int candidate, HandHistory past, int after, int asked) {
    cost += asked;
    int seats = play.variant.seats();
    for (int r = 0; r < seats; r++)
      ranks[seats * candidate + r] = (float) past.ranks[seats * seat + r];
    // 見送りの直後に自分がツモると、もう 13 枚の時の待ちを読めない。
    boolean carried =
        ready
            && play.observation.bind(input, 0).action(actions[candidate]).type()
                == Action.Type.PASS;
    Finish.of(play.variant)
        .write(
            past.kinds[seat],
            remaining,
            carried ? remaining : past.ready.first(seat, after),
            past.left,
            finishes,
            Finish.QUESTIONS * candidate);
    if (--pending > 0) return;
    var comparison =
        new Comparison(
            input, legal, events, kind, depth, (float) multiplier(), actions, ranks, finishes);
    play.progress.add(new Collected(comparison, clues, cost));
    play.counts[kind.ordinal()]++;
  }
}
