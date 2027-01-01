package com.epsilon.reviewer.review;

import ai.djl.ndarray.NDManager;
import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RankUtility;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.reviewer.TestFolder;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.document.ReadDocument;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.model.ModelCatalog;
import com.epsilon.reviewer.model.ModelKey;
import com.epsilon.reviewer.model.ModelLease;
import com.epsilon.reviewer.model.ModelRegistry;
import com.epsilon.reviewer.record.LoadedRecord;
import java.io.IOException;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.testng.Assert;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 乱数の重みで作った PRISM のチェックポイントを CPU で開き、解析ともしもに使う。 */
public class PrismReviewTest {
  private static final ModelKey FOUR = new ModelKey("TENHOU_4P", "r1");
  private static final ModelKey THREE = new ModelKey("TENHOU_3P", "r1");

  /** ネットワークを並べて平均する、V4 のモデル。 */
  private static final ModelKey PARALLEL = new ModelKey("parallel", "r1");

  /** 三人打ちのチェックポイントを、四人打ちと書いたモデル。 */
  private static final ModelKey WRONG = new ModelKey("wrong", "r1");

  private static final PrismShape V2 = new PrismShape.V2(32, 128, 64, 2);
  private static final PrismShape V4 = new PrismShape.V4(2, 2, 128, 128, 128, 16);

  private static final RankReward POINTS =
      new RankReward(RewardUnit.POINTS, 48, List.of(45., 5., -15., -35.));

  private TestFolder folder;
  private ModelRegistry models;

  @BeforeClass(groups = "native")
  public void create() throws IOException {
    folder = TestFolder.create();
    for (Variant variant : List.of(Variant.TENHOU_4P, Variant.TENHOU_3P)) {
      save(
          variant.name(),
          new ModelHeader(V2.format(variant), V2, RankUtility.TENHOU.reward(variant)));
    }
    save("parallel", new ModelHeader(V4.format(Variant.TENHOU_4P), V4, POINTS));
    String catalog =
        Stream.of(
                model(FOUR, Variant.TENHOU_4P, "TENHOU_4P"),
                model(THREE, Variant.TENHOU_3P, "TENHOU_3P"),
                model(PARALLEL, Variant.TENHOU_4P, "parallel"),
                model(WRONG, Variant.TENHOU_4P, "TENHOU_3P"))
            .collect(Collectors.joining(",", "{\"models\":[", "]}"));
    models =
        new ModelRegistry(
            ModelCatalog.load(folder.write("models.json", catalog), ModelFamilies.load()), 2);
  }

  @AfterClass(groups = "native", alwaysRun = true)
  public void delete() {
    models.close();
    folder.close();
  }

  /** 乱数の重みのモデルを、1 つのチェックポイントに書く。 */
  private void save(String name, ModelHeader header) throws IOException {
    var checkpoint = new PolicyCheckpoint(folder.path().resolve(name));
    try (NDManager manager = Torch.cpu()) {
      PrismNetwork network = PrismNetwork.of(header);
      network.initialize(manager, 1);
      network.save(checkpoint.model());
    }
    checkpoint.seal(1);
  }

  private static String model(ModelKey key, Variant variant, String checkpoint) {
    return """
    {"modelId":"%s","revision":"%s","displayName":"Prism","version":"1",
     "series":"epsilon-prism","variant":"%s","checkpoint":"%s"}
    """
        .formatted(key.modelId(), key.revision(), variant, checkpoint);
  }

  @DataProvider
  public Object[][] keys() {
    return new Object[][] {{FOUR}, {THREE}, {PARALLEL}};
  }

  /** 候補は損失 0 の手から、損失の小さい順に並ぶ。評価するスレッドの数は、文書を変えない。 */
  @Test(groups = "native", dataProvider = "keys")
  public void aCheckpointReviewsEveryDecision(ModelKey key) {
    try (ModelLease model = models.acquire(key)) {
      LoadedRecord record = TestRecords.load(model.variant(), 0);
      ReadDocument document = ReadDocument.analyze(record, model);
      Assert.assertEquals(document.json().get("temperature").getAsDouble(), model.temperature());
      for (ReadDocument.Step decision : document.decisions()) {
        List<Float> losses = decision.values();
        Assert.assertEquals(losses.getFirst(), 0f);
        Assert.assertEquals(losses, losses.stream().sorted().toList());
      }
      try (var threads = Executors.newFixedThreadPool(4)) {
        Assert.assertEquals(
            ReadDocument.analyze(record, model, threads, percent -> {}).json(), document.json());
      }
    }
  }

  @Test(groups = "native")
  public void aCheckpointTellsTheRewardItsNetworksLearned() {
    try (ModelLease model = models.acquire(PARALLEL)) {
      Assert.assertEquals(model.reward(), POINTS);
    }
  }

  @Test(groups = "native")
  public void aCheckpointOfOtherRulesIsNotOpened() {
    TestReviewer.refused(ErrorCode.MODEL_UNAVAILABLE, () -> models.acquire(WRONG));
  }
}
