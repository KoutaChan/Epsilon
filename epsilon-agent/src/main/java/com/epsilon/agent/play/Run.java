package com.epsilon.agent.play;

import com.epsilon.agent.observe.EventRecords;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.Resolution;
import com.epsilon.mahjong.engine.RoundEnd;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.rules.Variant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * 卓で進める 1 半荘。合法手が 2 つ以上ある判断ごとに観測を取り込み、席の打ち手に問い合わせる。全席の答えがそろったら、
 * それぞれの分布から共通乱数で手を引いてエンジンを進める。
 *
 * <p>半荘を進めるワーカーと、答えを集めるドライバは、イベントの列を通じて半荘を受け渡す。答えを待っている間は
 * 局面も観測も書き換えない。
 */
public final class Run {
  final GameKey game;
  private final Table table;
  private final Engine engine;
  private final CrnKeys keys;
  private final List<TableSeat> seats;
  private final RunHooks hooks;
  private final GameObserver observer;
  private final ObservationBatch records;
  private final EventRecords events;
  private final Query[] queries;
  private final int[] chosen;
  private final List<Query> outstanding;
  private Boundary step;
  private int handOrdinal;
  private int pending;
  private long queried, forced;

  Run(Table table, GameKey game) {
    this.table = table;
    this.game = game;
    TablePlan plan = table.plan;
    Variant variant = plan.variant();
    engine = new Engine(variant);
    engine.startGame(TableSeeds.wall(plan.runSeed(), game.wall()), plan.drawOrder());
    seats = plan.seating().seats(game);
    observer = plan.observer();
    keys = new CrnKeys(variant.seats());
    records = new ObservationBatch(variant, 128);
    events = new EventRecords(variant);
    // 同時に判断する席が最も多いのは、打牌に他家が応答するとき。
    int slots = variant.seats() - 1;
    queries = new Query[slots];
    chosen = new int[slots];
    outstanding = new ArrayList<>(slots);
    hooks = table.hooks.forGame(game);
    startHand(table.tools().workspace);
  }

  private void startHand(RuleWorkspace workspace) {
    keys.startHand(TableSeeds.handKey(table.plan.iterationSeed(), game.wall(), handOrdinal));
    events.reset();
    step = engine.advance(workspace);
    if (observer != null) observer.advanced(game, engine.full());
  }

  /** 席から見た局面。次にエンジンを進めるまで有効。 */
  public SeatView view(int seat) {
    return engine.view(seat);
  }

  /** 直前の判断で選んだ手が実行されたか、選び替えが効いたか。次にエンジンを進めるまで有効。 */
  public Resolution resolution() {
    return engine.resolution();
  }

  /** {@link RunHooks#decided} で読む、判断ごとの問い合わせ。合法手が 1 つの判断は null。 */
  public Query query(int slot) {
    return queries[slot];
  }

  /** 非同期の問い合わせができるか、半荘が終わるまで進める。再開時には全ての答えがそろっている。 */
  void advance() {
    Table.Tools tools = table.tools();
    if (!outstanding.isEmpty()) {
      outstanding.clear();
      commit(tools.workspace);
    }
    while (true) {
      switch (step) {
        case DECISIONS -> {
          prepare(tools);
          if (!outstanding.isEmpty()) return;
          commit(tools.workspace);
        }
        case ROUND_END -> {
          endRound(false);
          handOrdinal++;
          startHand(tools.workspace);
        }
        case GAME_END -> {
          endRound(true);
          table.games.increment();
          table.queried.add(queried);
          table.forced.add(forced);
          return;
        }
      }
    }
  }

  /** その場で答えられる席にはすぐ答えさせ、残りをドライバへ渡す一覧に入れる。 */
  private void prepare(Table.Tools tools) {
    records.clear();
    Decisions decisions = engine.decisions();
    hooks.boundary(this);
    for (int slot = 0; slot < decisions.size(); slot++) {
      if (decisions.legalCount(slot) == 1) {
        forced++;
        continue;
      }
      int seat = decisions.seat(slot);
      TableSeat policy = seats.get(seat);
      int record =
          tools.writer.capture(engine.view(seat), decisions, slot, records, events, tools.reader);
      Query query = new Query(this, policy.admission(tools.reader), records, record, tools.reader);
      queried++;
      queries[slot] = query;
      if (policy.inline()) {
        policy.evaluateInline(query);
      } else {
        outstanding.add(query);
      }
    }
    pending = outstanding.size();
  }

  private void commit(RuleWorkspace workspace) {
    Decisions decisions = engine.decisions();
    for (int slot = 0; slot < decisions.size(); slot++) {
      chosen[slot] = keys.choose(decisions.seat(slot), decisions.kind(slot), queries[slot]);
    }
    if (observer != null) {
      for (int slot = 0; slot < decisions.size(); slot++) {
        observer.decided(game, engine.view(decisions.seat(slot)), decisions, slot, chosen[slot]);
      }
    }
    hooks.decided(this, decisions, chosen);
    step = engine.commit(chosen, workspace);
    if (observer != null) observer.advanced(game, engine.full());
    Arrays.fill(queries, null);
  }

  private void endRound(boolean gameEnded) {
    RoundEnd end = engine.roundEnd();
    hooks.roundEnded(this, end, gameEnded);
    table.rounds.increment();
    if (observer != null) {
      observer.roundEnded(game, engine.full(), end);
      if (gameEnded) observer.gameEnded(game, end.next());
    }
  }

  /** ワーカーが返した半荘の問い合わせ。空なら半荘が終わっている。 */
  List<Query> outstanding() {
    return outstanding;
  }

  TableSeat seat(int seat) {
    return seats.get(seat);
  }

  /** 答えを 1 つ受け取り、全席の答えがそろえば true。 */
  boolean requestCompleted() {
    return --pending == 0;
  }

  @Override
  public String toString() {
    return "wall=" + game.wall() + " placement=" + game.placement() + " hand=" + handOrdinal;
  }
}
