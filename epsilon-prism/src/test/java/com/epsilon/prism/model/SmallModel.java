package com.epsilon.prism.model;

import ai.djl.ndarray.NDManager;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.settings.Settings;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.inference.PolicyCheckpoint;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;
import org.testng.annotations.DataProvider;

/** 保存と推論を実際の卓の判断で試すための、乱数の重みのモデル。 */
public record SmallModel(Variant variant, PrismShape shape) {

  public static final PolicyOptions CPU =
      Settings.section(PolicyOptions.class, "policy", List.of()).value();

  public static final PrismShape.V2 V2 = new PrismShape.V2(32, 128, 64, 2);
  public static final PrismShape.V3 V3 = new PrismShape.V3(32, 128, 64, 128, 256, 128);

  public static PrismShape.V4 v4(int networks) {
    return new PrismShape.V4(networks, 2, 128, 128, 128, 16);
  }

  /** 専用のカーネルが計算できる幅の、V4 のモデル。 */
  public static PrismShape.V4 published(int networks) {
    return new PrismShape.V4(networks, 2, 512, 1536, 256, 48);
  }

  @DataProvider
  public static Object[] models() {
    var models = new ArrayList<SmallModel>();
    for (Variant variant : Variant.values()) {
      for (PrismShape shape : List.of(V2, V3, v4(1), v4(2), v4(3))) {
        models.add(new SmallModel(variant, shape));
      }
    }
    return models.toArray();
  }

  @DataProvider
  public static Object[] variants() {
    return Variant.values();
  }

  public ModelHeader header() {
    List<Double> points =
        switch (variant) {
          case TENHOU_4P -> List.of(90., 45., 0., -135.);
          case TENHOU_3P -> List.of(90., 0., -135.);
        };
    var reward = new RankReward(RewardUnit.TENHOU_PT, 135, points);
    return new ModelHeader(shape.format(variant), shape, reward);
  }

  public PrismNetwork create(NDManager manager) {
    var network = PrismNetwork.of(header());
    network.freezeParameters(true);
    network.initialize(manager, 17);
    // 0 で始まる重みに値を入れて、どの段の出力も価値に届く状態にする。
    var random = new SplittableRandom(23);
    for (var parameter : network.getParameters().values()) {
      var array = parameter.getArray();
      float[] weights = array.toFloatArray();
      if (array.getShape().dimension() < 2 || !allZero(weights)) continue;
      for (int i = 0; i < weights.length; i++) weights[i] = random.nextFloat(-.01f, .01f);
      array.set(weights);
    }
    return network;
  }

  private static boolean allZero(float[] values) {
    for (float value : values) if (value != 0) return false;
    return true;
  }

  /** 指定されたモデルの重みを、FP16 に丸めずに保存する。 */
  public static void saveFp32(PrismNetwork network, Path directory) throws IOException {
    var parameters = network.getParameters();
    try (var scope = parameters.valueAt(0).getArray().getManager().newSubManager()) {
      PrismNetwork.write(
          directory, network.header(), scope, name -> parameters.get(name).getArray());
    }
  }

  public void save(Path directory) throws IOException {
    try (var manager = Torch.cpu()) {
      create(manager).save(new PolicyCheckpoint(directory).model());
    }
    Files.writeString(directory.resolve(PolicyCheckpoint.POLICY), "{\"version\": 1}");
  }

  /** 河の長さが違う手番と応答を、出てきた順に取る。 */
  public ObservationBatch decisions() {
    var rows = new ObservationBatch(variant, 1024);
    var writer = new ObservationWriter(variant);
    new TableWalk(variant, TableWalk.Policy.CALLS)
        .run(
            72,
            1,
            (engine, slot) -> {
              var decisions = engine.decisions();
              if (rows.size() < 8 && decisions.legalCount(slot) > 1) {
                writer.capture(engine.view(decisions.seat(slot)), decisions, slot, rows);
              }
            });
    if (rows.size() != 8) throw new AssertionError("Too few decisions: " + rows.size());
    return rows;
  }
}
