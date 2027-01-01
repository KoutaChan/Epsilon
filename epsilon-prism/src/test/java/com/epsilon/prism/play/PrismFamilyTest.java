package com.epsilon.prism.play;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.agent.play.PolicySeat;
import com.epsilon.agent.play.Query;
import com.epsilon.agent.policy.ClientSeat;
import com.epsilon.agent.policy.ModelFamily;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.Scenes;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.core.Greedy;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.SmallModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import org.testng.annotations.Test;

public class PrismFamilyTest {

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void evaluationAndBothSeatsAgreeOnATileThatCanBeDiscardedEitherWay(Variant variant)
      throws IOException {
    var family = ModelFamily.of(Series.PRISM);
    assertTrue(family instanceof PrismFamily);
    var engine = new Engine(variant);
    Scenes.first(variant)
        .hand(0, "123p456p789s11z56s")
        .draws("6s")
        .start(engine, new RuleWorkspace(variant));
    var decisions = engine.decisions();
    var rows = new ObservationBatch(variant, 128);
    new ObservationWriter(variant).capture(engine.view(0), decisions, 0, rows);
    var observation = new Observation(variant).bind(rows, 0);
    Path root = Files.createTempDirectory("prism-family");
    try {
      for (var shape : List.of(SmallModel.V2, SmallModel.V3, SmallModel.v4(2))) {
        var model = new SmallModel(variant, shape);
        Path directory = root.resolve(shape.getClass().getSimpleName());
        model.save(directory);
        assertEquals(family.reward(directory), Optional.of(model.header().reward()));
        try (var policy = family.open(directory, variant, SmallModel.CPU)) {
          assertEquals(policy.variant(), variant);
          assertEquals(policy.label(), "prism:" + directory.getFileName());
          var evaluation = policy.evaluate(observation);
          float[] values = evaluation.values();
          int best = Greedy.argmax(values);
          boolean separate = shape instanceof PrismShape.V4;
          assertEquals(evaluation.greedy(), separate ? best : Greedy.tsumogiri(observation, best));
          boolean pair = false;
          for (int i = 0; i < values.length; i++) {
            int other = observation.representative(i);
            if (other == i) continue;
            pair = true;
            assertEquals(values[i] != values[other], separate);
          }
          assertTrue(pair);
          var client = new ClientSeat(policy);
          assertEquals(client.decide(engine.view(0), decisions, 0), evaluation.greedy());
          var table = new PolicySeat(policy);
          var query = new Query(null, 0, rows, 0, observation);
          table.submit(List.of(query), table.tryAcquireIngress(0).ingress()).join();
          float[] expected = new float[values.length];
          expected[evaluation.greedy()] = 1;
          assertEquals(query.sigma, expected);
        }
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void theFamilyReportsAnAbsentRewardWithoutOpeningTheWeights() throws IOException {
    var shape = SmallModel.V2;
    var header = new ModelHeader(shape.format(Variant.TENHOU_4P), shape, null);
    Path root = Files.createTempDirectory("prism-unscored");
    try (var manager = Torch.cpu()) {
      var network = PrismNetwork.of(header);
      network.initialize(manager, 7);
      network.save(root.resolve("m0"));
      Files.delete(root.resolve("m0/weights.bin"));
      assertTrue(ModelFamily.of(Series.PRISM).reward(root).isEmpty());
    } finally {
      DurableFiles.delete(root);
    }
  }
}
