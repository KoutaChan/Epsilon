package com.epsilon.prism.inference;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.Scenes;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.SmallModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.annotations.Test;

public class MoveChooserTest {

  private static final List<PrismShape> SHAPES =
      List.of(SmallModel.V2, SmallModel.V3, SmallModel.v4(1));

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void onlyV4CanChooseTheMoreValuableDiscardFromTheHand(Variant variant) {
    var scene = Scenes.first(variant).hand(0, "123p456p789s11z56s").draws("6s");
    var observation = turn(scene, 1);
    int hand = find(observation, Action.discard(Tiles.S6, false, false, false));
    int draw = find(observation, Action.discard(Tiles.S6, false, true, false));
    for (var shape : SHAPES) {
      var chooser = new MoveChooser(shape.format(variant));
      float[] values = new float[observation.legalActions()];
      values[hand] = 1;
      int expected = shape instanceof PrismShape.V4 ? hand : draw;
      assertEquals(chooser.choose(observation, values, AgariMode.CERTIFIED), expected);
      values[draw] = 2;
      assertEquals(chooser.choose(observation, values, AgariMode.CERTIFIED), draw);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void certifiedPoliciesCorrectTsumoValuesThatContradictASettledRank(Variant variant) {
    for (boolean first : new boolean[] {true, false}) {
      var observation = finalTsumo(variant, first);
      int win = find(observation, Action.code(Action.Type.TSUMO_AGARI));
      int discard = find(observation, Action.discard(Tiles.S4, false, true, false));
      for (var shape : SHAPES) {
        var chooser = new MoveChooser(shape.format(variant));
        float[] values = new float[observation.legalActions()];
        values[discard] = 1;
        values[win] = first ? -1 : 2;
        if (shape instanceof PrismShape.Composed) {
          assertEquals(
              chooser.choose(observation, values, AgariMode.LEGACY), first ? discard : win);
          assertEquals(values[win], first ? -1f : 2f);
        }
        int chosen = chooser.choose(observation, values, AgariMode.CERTIFIED);
        assertEquals(chosen, first ? win : discard);
        assertEquals(values[win], first ? Math.nextUp(1f) : Math.nextDown(0f));
      }
    }
  }

  private static Observation finalTsumo(Variant variant, boolean first) {
    int[] points =
        switch (variant) {
          case TENHOU_4P ->
              first
                  ? new int[] {40_000, 20_000, 20_000, 20_000}
                  : new int[] {1_000, 39_000, 30_000, 30_000};
          case TENHOU_3P ->
              first ? new int[] {55_000, 25_000, 25_000} : new int[] {1_000, 60_000, 44_000};
        };
    var scene =
        Scenes.at(variant, variant.lastRound(), 0, 0, points)
            .hand(0, "123p456p789s11z56s")
            .indicator("9s")
            .draws(variant.seats() == 4 ? "2z3z4z5z6z4s" : "2z3z5z6z4s");
    // 地和にならないよう、席 0 の第 2 ツモで和了する。
    return turn(scene, 2);
  }

  @Test(groups = "native")
  public void openingTheSameWeightsWithCertifiedOrderChangesEvaluationAndBatchChoice()
      throws IOException {
    Variant variant = Variant.TENHOU_4P;
    var observation = finalTsumo(variant, true);
    int win = find(observation, Action.code(Action.Type.TSUMO_AGARI));
    var rows = new ObservationBatch(variant, observation.longs());
    rows.add(observation);
    Path root = Files.createTempDirectory("prism-certified");
    try (var manager = Torch.cpu()) {
      var checkpoint = new PolicyCheckpoint(root);
      var network = PrismNetwork.of(new SmallModel(variant, SmallModel.V2).header());
      network.freezeParameters(true);
      network.initialize(manager, 17);
      network.save(checkpoint.model());
      checkpoint.seal(1);
      try (var policy = PrismPolicy.open(root, variant, SmallModel.CPU, null)) {
        assertEquals(policy.evaluate(observation).values()[win], 0f);
      }
      Files.writeString(
          root.resolve(PolicyCheckpoint.POLICY), "{\"version\":1,\"agariOrder\":\"CERTIFIED\"}");
      try (var policy = PrismPolicy.open(root, variant, SmallModel.CPU, null)) {
        Files.delete(root.resolve(PolicyCheckpoint.POLICY));
        var evaluation = policy.evaluate(observation);
        assertEquals(evaluation.values()[win], Math.nextUp(0f));
        assertEquals(evaluation.greedy(), win);
        int[] chosen = {-1};
        policy.choose(rows, chosen, policy.tryAcquire(0).ingress()).join();
        assertEquals(chosen[0], win);
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void nonFiniteValuesAreRejectedEvenWhenTheyWouldLose() {
    var variant = Variant.TENHOU_4P;
    var scene = Scenes.first(variant).hand(0, "123p456p789s11z56s").draws("6s");
    var observation = turn(scene, 1);
    int draw = find(observation, Action.discard(Tiles.S6, false, true, false));
    float[] invalidValues = {Float.NaN, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY};
    for (var shape : SHAPES) {
      var chooser = new MoveChooser(shape.format(variant));
      float[] values = new float[observation.legalActions()];
      for (float invalid : invalidValues) {
        values[draw] = invalid;
        var failure =
            expectThrows(
                IllegalStateException.class,
                () -> chooser.choose(observation, values, AgariMode.CERTIFIED));
        assertTrue(failure.getMessage().contains(Float.toString(invalid)), failure.getMessage());
      }
      values[draw] = 1;
      assertEquals(chooser.choose(observation, values, AgariMode.CERTIFIED), draw);
    }
  }

  /** 鳴かずにツモ切りで進め、席 0 の指定した手番を返す。 */
  private static Observation turn(Scenes scene, int turn) {
    Variant variant = scene.variant();
    var engine = new Engine(variant);
    var workspace = new RuleWorkspace(variant);
    assertEquals(scene.start(engine, workspace), Boundary.DECISIONS);
    Decisions decisions = engine.decisions();
    int turns = 0;
    while (true) {
      if (decisions.seat(0) == 0 && decisions.kind(0) == EngineDecisionKind.TURN) {
        if (++turns == turn) break;
      }
      int[] choices = new int[decisions.size()];
      for (int slot = 0; slot < decisions.size(); slot++) {
        choices[slot] = passOrDiscard(decisions, slot);
      }
      assertEquals(engine.commit(choices, workspace), Boundary.DECISIONS);
      decisions = engine.decisions();
    }
    var batch = new ObservationBatch(variant, 128);
    new ObservationWriter(variant).capture(engine.view(0), decisions, 0, batch);
    return new Observation(variant).bind(batch, 0);
  }

  private static int passOrDiscard(Decisions decisions, int slot) {
    for (int i = 0; i < decisions.legalCount(slot); i++) {
      var action = Action.of(decisions.legal(slot, i));
      if (action.type() == Action.Type.PASS
          || action.type() == Action.Type.DAHAI && action.selection().tsumogiri()) return i;
    }
    throw new AssertionError("No pass or drawn discard");
  }

  private static int find(Observation observation, int code) {
    for (int i = 0; i < observation.legalActions(); i++) {
      if (observation.action(i).code() == code) return i;
    }
    throw new AssertionError("Missing legal action " + Action.of(code));
  }
}
