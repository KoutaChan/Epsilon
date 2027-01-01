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
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.train.compare.Kind;
import java.nio.FloatBuffer;
import java.util.Arrays;
import org.testng.annotations.Test;

/** どの手にも同じ価値を付ける方策で、学び始めの打ち方を足す局面を確かめる。 */
public class ExplorationTest {

  /** 番号 0 の方策には全ての局面で、次の方策からは打牌だけを選ぶ局面と北を抜ける局面で足す。 */
  @Test
  public void afterTheFirstPolicyThePriorGuidesOnlyTheChoiceOfATile() {
    for (var variant : Variant.values()) {
      var settings = Tables.settings(1, 1, 1, "prior = [0.18, 0.18]");
      var exploration = new Exploration(variant, settings);
      var workspace = new RuleWorkspace(variant);
      var writer = new ObservationWriter(variant);
      var batch = new ObservationBatch(variant, 1);
      var view = new Observation(variant);
      var answers = new Answers();
      boolean norths = false;
      for (long wall : Tables.walls(4).toArray()) {
        var engine = new Engine(variant);
        engine.startGame(wall, DrawOrder.SEAT_STREAMS);
        var boundary = Boundary.ROUND_END;
        for (int round = 0; boundary != Boundary.GAME_END; round++) {
          boundary = engine.advance(workspace);
          while (boundary == Boundary.DECISIONS) {
            var decisions = engine.decisions();
            var moves = new int[variant.seats()];
            for (int i = 0; i < decisions.size(); i++) {
              int count = decisions.legalCount(i);
              if (count == 1) continue;
              batch.clear();
              view.bind(batch, writer.capture(engine.view(decisions.seat(i)), decisions, i, batch));
              answers.clear(1);
              answers.put(0, count, FloatBuffer.allocate(count), 0, 0, 0);
              assertTrue(
                  guided(exploration.decide(view, answers, 0, 0, engine, i, wall, round, null)));
              var next = exploration.decide(view, answers, 0, 1, engine, i, wall, round, null);
              boolean north =
                  next.kind() == Kind.OTHER
                      && Arrays.asList(next.types()).contains(Action.Type.NUKI);
              assertEquals(guided(next), north || next.kind() == Kind.DISCARD);
              norths |= north;
              moves[i] = next.chosen();
            }
            boundary = engine.commit(moves, workspace);
          }
        }
      }
      assertEquals(norths, variant == Variant.TENHOU_3P);
    }
  }

  private static boolean guided(Exploration.Decision decision) {
    return !Arrays.equals(decision.total(), decision.values());
  }
}
