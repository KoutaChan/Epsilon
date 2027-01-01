package com.epsilon.prism.train.collect;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.DrawOrder;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Finish;
import com.epsilon.prism.train.rank.FinalRanks;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import org.testng.annotations.Test;

/** 他家の河や出来事の順で選択が変わらない方策で、全候補を合流も手の写しも使わずに打ち直す。 */
public class BranchTest {
  private static float value(Observation o, int action) {
    long key = SeedMixer.derive(o.remainingWall(), o.action(action).code());
    return (float) ((int) key * 0x1p-36);
  }

  private static void score(Observation o, Answers answers, int row) {
    var scores = FloatBuffer.allocate(o.legalActions());
    for (int a = 0; a < scores.capacity(); a++) scores.put(a, value(o, a));
    answers.put(row, scores.capacity(), scores, 0, 0, 0);
  }

  private static Inference network(Variant variant) {
    var view = new Observation(variant);
    return (words, learners, map, answers) -> {
      answers.clear(words.length);
      for (int i = 0; i < words.length; i++) score(view.bind(words[i], 0), answers, i);
    };
  }

  @Test
  public void playingEveryBranchToTheEndGivesTheRecordedRanksAndFinishes() throws Exception {
    for (var variant : Variant.values()) {
      var settings =
          Tables.settings(
              1,
              24,
              6,
              """
              prior = [0.0]
              follow = 0.0
              sampling.depth = 1
              """);
      var progress = Tables.progress(variant, settings);
      progress.publish(new Policy(0, 1, network(variant), null));
      progress.outlook = Tables::ranks;
      int games = 10;
      Tables.play(variant, settings, progress, games);
      var replay = new Replay(variant, settings);
      for (var result : progress.drain())
        replay.forks.put(LongBuffer.wrap(result.comparison().observation()), result);
      for (long wall : Tables.walls(games).toArray()) replay.play(wall);
      assertTrue(replay.forks.isEmpty());
      assertTrue(replay.copied, "No saved inference before the next own draw in " + variant);
      assertTrue(replay.rejoined, "No saved own decisions in " + variant);
    }
  }

  private static final class Replay {
    private final Variant variant;
    private final RuleWorkspace workspace;
    private final ObservationWriter writer;
    private final ObservationBatch batch;
    private final Observation view;
    private final Exploration exploration;
    private final Answers answers = new Answers();
    private final Map<LongBuffer, Collected> forks = new HashMap<>();
    private boolean copied;
    private boolean rejoined;
    private long wall;
    private int round;

    Replay(Variant variant, CollectSettings settings) {
      this.variant = variant;
      workspace = new RuleWorkspace(variant);
      writer = new ObservationWriter(variant);
      batch = new ObservationBatch(variant, 256);
      view = new Observation(variant);
      exploration = new Exploration(variant, settings);
    }

    void play(long wall) {
      this.wall = wall;
      var engine = new Engine(variant);
      engine.startGame(wall, DrawOrder.SEAT_STREAMS);
      for (round = 0; ; round++) {
        Boundary boundary = engine.advance(workspace);
        while (boundary == Boundary.DECISIONS) {
          var decisions = engine.decisions();
          int[] moves = choose(engine);
          for (int j = 0; j < decisions.size(); j++) {
            if (decisions.legalCount(j) == 1) continue;
            batch.clear();
            int row = writer.capture(engine.view(decisions.seat(j)), decisions, j, batch);
            var fork =
                forks.remove(LongBuffer.wrap(batch.words(), batch.start(row), batch.longs(row)));
            if (fork != null) check(engine, j, moves, fork);
          }
          boundary = engine.commit(moves, workspace);
        }
        if (boundary == Boundary.GAME_END) break;
      }
    }

    private int[] choose(Engine engine) {
      var d = engine.decisions();
      var choices = new int[variant.seats()];
      for (int j = 0; j < d.size(); j++) {
        if (d.legalCount(j) == 1) continue;
        batch.clear();
        view.bind(batch, writer.capture(engine.view(d.seat(j)), d, j, batch));
        answers.clear(1);
        score(view, answers, 0);
        choices[j] = exploration.decide(view, answers, 0, 1, engine, j, wall, round, null).chosen();
      }
      return choices;
    }

    private void check(Engine before, int slot, int[] moves, Collected result) {
      Comparison x = result.comparison();
      int seat = before.decisions().seat(slot);
      assertEquals(moves[slot], (int) x.actions()[0]);
      int remaining = before.view(seat).liveLeft();
      int total = 0;
      int own = 0;
      boolean drew = false;
      for (int i = 0; i < x.actions().length; i++) {
        var engine = before.copy();
        var choices = moves.clone();
        choices[slot] = x.actions()[i];
        boolean passed =
            Action.of(engine.decisions().legal(slot, choices[slot])).type() == Action.Type.PASS;
        int ready = passed && engine.view(seat).waits() != 0 ? remaining : Finish.NEVER;
        while (true) {
          Boundary boundary = engine.commit(choices, workspace);
          var table = engine.view(seat);
          if (ready == Finish.NEVER && table.waits() != 0) ready = table.liveLeft();
          if (boundary != Boundary.DECISIONS) break;
          if (i > 0) {
            drew |= table.last().kind() == TurnEvent.Kind.DRAW && table.last().seat() == seat;
            var d = engine.decisions();
            for (int j = 0; j < d.size(); j++) {
              if (d.legalCount(j) == 1) continue;
              total++;
              if (d.seat(j) == seat) own++;
            }
          }
          choices = choose(engine);
        }
        var end = engine.roundEnd().next();
        var ranks = end.gameOver() ? FinalRanks.standing(end) : Tables.ranks(end);
        for (int rank = 0; rank < variant.seats(); rank++) {
          assertEquals(
              x.ranks()[i * variant.seats() + rank], (float) ranks[seat * variant.seats() + rank]);
        }
        var finish = Finish.of(variant);
        var answers = new byte[Finish.QUESTIONS];
        finish.write(
            finish.kind(engine, seat), remaining, ready, engine.view(seat).liveLeft(), answers, 0);
        assertEquals(
            Arrays.copyOfRange(x.finishes(), i * Finish.QUESTIONS, (i + 1) * Finish.QUESTIONS),
            answers);
      }
      assertTrue(result.cost() <= total);
      copied |= !drew && result.cost() < total;
      rejoined |= result.cost() < own;
    }
  }
}
