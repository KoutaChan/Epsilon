package com.epsilon.prism.train.collect;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.train.compare.Kind;
import com.epsilon.prism.train.compare.SpreadInputs;
import java.util.ArrayDeque;
import java.util.PrimitiveIterator;
import java.util.concurrent.locks.LockSupport;

/** 1 スレッド分の自己対戦。同時に進める本筋と枝の判断を、方策ごとにまとめる。 */
final class SelfPlay {
  private static final int OFFER = 16;

  final Variant variant;
  final Progress progress;
  final RuleWorkspace workspace;
  final ObservationWriter writer;
  final ObservationBatch batch;
  final Observation observation;
  final Exploration exploration;
  final Selection selection;
  final Ending ending;
  final TablePrint prints;
  final SpreadInputs inputs;
  final LateSelection.Work foresight;
  final double[] hints;
  final long[] counts = new long[Kind.values().length];
  long decisions;
  int finished;

  private final CollectSettings settings;
  private final PrimitiveIterator.OfLong walls;
  private final ArrayDeque<Line> branches = new ArrayDeque<>();
  private final ArrayDeque<Game> games = new ArrayDeque<>();
  private final ArrayDeque<Engine> spare = new ArrayDeque<>();
  private final ArrayDeque<HandHistory> blank = new ArrayDeque<>();
  private int running;
  private int offered;

  SelfPlay(
      Variant variant,
      CollectSettings settings,
      PrimitiveIterator.OfLong walls,
      Progress progress) {
    this.variant = variant;
    this.settings = settings;
    this.walls = walls;
    this.progress = progress;
    workspace = new RuleWorkspace(variant);
    writer = new ObservationWriter(variant);
    batch = new ObservationBatch(variant, 4096);
    observation = new Observation(variant);
    exploration = new Exploration(variant, settings);
    selection = new Selection(settings);
    ending = new Ending(variant);
    prints = new TablePrint(variant);
    inputs = new SpreadInputs(variant);
    foresight = new LateSelection.Work(inputs.size());
    hints = new double[inputs.size() + Ending.INPUTS];
  }

  void offer(long[] words) {
    if (offered++ % OFFER == 0) progress.sampler.offer(words);
  }

  Engine snapshot(Engine engine) {
    var copy = spare.isEmpty() ? new Engine(variant) : spare.removeLast();
    copy.copyFrom(engine);
    return copy;
  }

  void recycle(Engine engine) {
    spare.addLast(engine);
  }

  HandHistory begin() {
    var past = blank.isEmpty() ? new HandHistory(variant) : blank.removeLast();
    past.users = 1;
    return past;
  }

  void release(HandHistory past) {
    if (--past.users > 0) return;
    past.clear();
    blank.addLast(past);
  }

  void branch(Line line) {
    branches.addLast(line);
  }

  void finish(Game game, Boundary boundary, int count) {
    var record = game.finish(boundary, count);
    if (record == null) {
      games.addLast(game);
    } else {
      running--;
      finished++;
      progress.add(record);
    }
  }

  /** 枝を先に進め、空きがあれば途中の半荘、次の半荘の順に始める。 */
  private Line next() {
    var branch = branches.pollLast();
    if (branch != null) return branch;
    var game = games.pollFirst();
    if (game == null && running < settings.games() && walls.hasNext()) {
      game = new Game(variant, walls.nextLong());
      running++;
    }
    return game == null ? null : new Line(this, game);
  }

  private boolean running() {
    while (progress.paused && !progress.stopped) LockSupport.parkNanos(1_000_000);
    return !progress.stopped;
  }

  /** 終わる合図が来るか、全ての牌山を打ち終えるまで進める。 */
  void play() throws Exception {
    var active = new Line[settings.tables()];
    var asked = new Rows[2];
    var inputs = new Rows[2];
    for (int slot = 0; slot < asked.length; slot++) {
      var answers = new Answers();
      asked[slot] = new Rows(answers);
      inputs[slot] = new Rows(answers);
    }
    while (running()) {
      // 答えを読んだ経路は、すぐ次の判断まで進めておく。
      for (int i = 0; i < active.length; i++) {
        var line = active[i];
        if (line != null) line.commit(asked[line.policy.slot]);
        while (active[i] != null || (active[i] = next()) != null) {
          line = active[i];
          if (line.advance(inputs[line.policy.slot])) break;
          active[i] = null;
        }
      }
      boolean empty = true;
      for (int slot = 0; slot < asked.length; slot++) {
        decisions += asked[slot].size();
        asked[slot].clear();
        if (inputs[slot].size() > 0) {
          if (!running()) return;
          empty = false;
          inputs[slot].infer();
        }
      }
      if (empty) return;
      var answered = asked;
      asked = inputs;
      inputs = answered;
    }
  }
}
