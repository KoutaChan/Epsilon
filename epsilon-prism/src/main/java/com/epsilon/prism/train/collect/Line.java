package com.epsilon.prism.train.collect;

import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.rules.TableState;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.prism.train.collect.Selection.Route;
import com.epsilon.prism.train.rank.FinalRanks;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** 本筋の 1 局か、そこから分かれた枝。局の途中では、方策・見込み・値打ちを替えない。 */
final class Line {
  final Policy policy;
  private final SelfPlay play;
  private final Game game;
  private final Engine engine;
  private final Route route;
  private final int round;
  private final FinalRanks outlook;
  private final Worth worth;
  private final double multiplier;
  private final Site origin;
  private final int candidate;
  private final int[] serial;
  private final int[] choices;
  private final HandHistory guide;
  private final HandHistory past;
  private final List<Site> sites = new ArrayList<>();
  private final List<int[]> played = new ArrayList<>();
  private Boundary boundary;
  private double[] start;
  private int count;
  private int asked;
  private int taken;

  /** 初めて局面を預かった時の卓。局が終わったら、ここから決めた手を並べ直す。 */
  private Engine first;

  Line(SelfPlay play, Game game) {
    this.play = play;
    this.game = game;
    engine = game.engine;
    route = new Route(game.wall, 0, 0, -1);
    round = game.round();
    count = game.decisions;
    policy = play.progress.enter();
    outlook = play.progress.outlook;
    worth = policy.worth;
    multiplier = 1;
    origin = null;
    candidate = 0;
    guide = null;
    serial = new int[play.variant.seats()];
    choices = new int[play.variant.seats()];
    past = play.begin();
    boundary = engine.advance(play.workspace);
  }

  /** ほかの席の判断はそのままにして、1 席だけ候補を替えた続き。 */
  private Line(Line other, Site origin, int candidate) {
    play = other.play;
    game = null;
    route = other.route.branch(origin.key, origin.actions[candidate], origin.seat);
    round = other.round;
    policy = other.policy.retain();
    outlook = other.outlook;
    worth = other.worth;
    multiplier = origin.multiplier();
    this.origin = origin;
    this.candidate = candidate;
    guide = other.past;
    guide.users++;
    past = play.begin();
    serial = origin.fork.serial().clone();
    choices = origin.fork.choices().clone();
    start = other.start;
    engine = play.snapshot(other.first);
    choices[origin.slot] = origin.actions[candidate];
    step();
  }

  private void step() {
    if (first != null) played.add(choices.clone());
    boundary = engine.commit(choices, play.workspace);
    past.ready.read(engine, count);
  }

  private double[] ranks(TableState table) {
    return table.gameOver() ? FinalRanks.standing(table) : outlook.ranks(table);
  }

  /** 推論が要る判断まで進める。局が終わるか合流したら、結果を渡して false を返す。 */
  boolean advance(Rows inputs) {
    while (boundary == Boundary.DECISIONS) {
      if (rejoined()) {
        finish();
        return false;
      }
      var d = engine.decisions();
      play.batch.clear();
      taken = 0;
      int before = inputs.size();
      for (int j = 0; j < d.size(); j++) {
        choices[j] = 0;
        if (d.legalCount(j) == 1 || copy(d, j)) continue;
        int seat = d.seat(j);
        var batch = play.batch;
        int row = play.writer.capture(engine.view(seat), d, j, batch);
        int at = batch.start(row);
        inputs.add(
            Arrays.copyOfRange(batch.words(), at, at + batch.longs(row)),
            policy.network,
            play.selection.weighs(route, seat, id(seat), worth) ? worth : null);
      }
      if (inputs.size() != before) return true;
      step();
    }
    if (!sites.isEmpty() || origin != null) {
      past.complete(engine, count, ranks(engine.roundEnd().next()), play.ending, !sites.isEmpty());
      if (!sites.isEmpty() && start == null) start = ranks(engine.handStart());
    }
    finish();
    return false;
  }

  /** 分かれた席が打牌して手牌がそろった後、次の自分のツモで合流を確かめる。 */
  private boolean rejoined() {
    var last = engine.view(0).last();
    if (last.kind() != TurnEvent.Kind.DRAW) return false;
    boolean mine = last.seat() == route.seat();
    if (!mine && sites.isEmpty()) return false;
    long print = play.prints.of(engine);
    if (mine) {
      int at = guide.prints.match(print, engine);
      if (at != LongIntMap.NONE) {
        past.rejoin(guide, at, count - at, !sites.isEmpty());
        return true;
      }
    }
    if (!sites.isEmpty()) past.prints.add(print, count);
    return false;
  }

  private long id(int seat) {
    return (long) round << 32 | serial[seat];
  }

  /** 推論を頼んだ順に読み、同じ打牌への応答がそろってから卓を進める。 */
  void commit(Rows inputs) {
    var d = engine.decisions();
    int before = sites.size();
    for (int j = 0; j < d.size(); j++) {
      if (d.legalCount(j) == 1 || (taken >> j & 1) != 0) continue;
      int seat = d.seat(j);
      long id = id(seat);
      serial[seat]++;
      int row = inputs.next();
      var words = inputs.get(row);
      var o = play.observation.bind(words, 0);
      var moves = guide == null || parted(seat) ? null : guide.moves;
      var decision =
          play.exploration.decide(
              o, inputs.answers, row, policy.version, engine, j, route.wall(), round, moves);
      choices[j] = decision.chosen();
      count++;
      asked++;
      if (!sites.isEmpty()) remember(d, j, choices[j]);
      if (origin == null) play.offer(words);
      var choice = play.selection.choose(route, seat, id, worth, o, decision, inputs.answers, row);
      if (choice != null) {
        sites.add(
            new Site(
                o,
                words,
                decision.kind(),
                choice,
                route.depth(),
                multiplier,
                seat,
                j,
                count,
                engine.view(seat).waits() != 0));
      }
    }
    if (sites.size() > before) {
      if (first == null) first = play.snapshot(engine);
      var fork = new Site.Fork(played.size(), serial.clone(), choices.clone());
      for (int i = before; i < sites.size(); i++) sites.get(i).fork = fork;
    }
    step();
  }

  /** 他家の判断が、分かれた席の河のほかは元の経路と同じ局面なら、推論せずに元の経路の手を打つ。 */
  private boolean copy(Decisions d, int j) {
    int s = d.seat(j);
    if (guide == null || s == route.seat() || parted(s)) return false;
    past.trail.read(engine.view(s).events());
    long key = past.trail.key(route.seat(), Trail.offer(d, j));
    int move = guide.known.get(key);
    if (move == LongIntMap.NONE) return false;
    choices[j] = Games.index(d, j, move);
    taken |= 1 << j;
    count++;
    if (!sites.isEmpty()) {
      past.known.add(key, move);
      past.moves.add(Exploration.step(s, Games.stage(engine, j)), move);
    }
    return true;
  }

  /**
   * 判断 j で打った手を、ここから分かれる続きの手本にする。
   *
   * <p>誰かが立直した後は、河のわずかな違いで安全な牌が変わるので、手本を残さず、使いもしない。
   */
  private void remember(Decisions d, int j, int action) {
    if (threatened()) return;
    int s = d.seat(j);
    int move = d.legal(j, action);
    past.moves.add(Exploration.step(s, Games.stage(engine, j)), move);
    past.trail.read(engine.view(s).events());
    long offer = Trail.offer(d, j);
    for (int hidden = 0; hidden < play.variant.seats(); hidden++)
      if (hidden != s && (origin == null || hidden == route.seat()))
        past.known.add(past.trail.key(hidden, offer), move);
  }

  /** 誰かが立直しているか。 */
  private boolean threatened() {
    var view = engine.view(0);
    for (int s = 0; s < play.variant.seats(); s++)
      if (view.riichi(s) != RiichiState.NONE) return true;
    return false;
  }

  /** 席 s が元の経路の手を写しも寄せもしない時か。誰かが立直した後と、分かれた席が聴牌している間の他家は、河のわずかな違いで安全な牌が変わる。 */
  private boolean parted(int s) {
    return threatened() || s != route.seat() && engine.view(route.seat()).waits() != 0;
  }

  private void finish() {
    int reached = 0;
    for (var site : sites) {
      while (reached < site.fork.at()) first.commit(played.get(reached++), play.workspace);
      if (site.open(play, first, past, start)) {
        for (int c = 1; c < site.actions.length; c++) play.branch(new Line(this, site, c));
        site.settle(play, 0, past, site.from, 0);
      }
      site.fork = null;
    }
    if (first != null) play.recycle(first);
    if (origin != null) {
      origin.settle(play, candidate, past, 0, asked);
      play.recycle(engine);
      play.release(guide);
    } else {
      play.finish(game, boundary, count);
    }
    play.release(past);
    policy.release();
  }
}
