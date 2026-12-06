package com.epsilon.prism.model;

import static com.epsilon.prism.input.InputSchema.FOUR_PLAYER;

import ai.djl.Device;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.training.GradientCollector;
import ai.djl.training.ParameterStore;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.prism.auxiliary.TargetSchema;
import com.epsilon.prism.backend.HipFixtures;
import com.epsilon.prism.backend.HipParity;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.model.Batches.Batch;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import java.util.stream.IntStream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/**
 * {@link AttentionTape} のつなぎ込みを確かめる（CPU）。バックボーンの Attention と正規化を自動微分の外の参照の実装（{@link ReferenceAttention}）
 * に替え、そこで区切って逆伝播したときの損失・s・全てのパラメーターの勾配が、eager の経路（全て自動微分の中）と、和の順の違いを除いて同じ。
 * 形は v2 の深さ 2 と 3、型ごとの FFN の小さな形（候補層の 2 段目の有無）、V3 で、イベントの数の違う行を混ぜる。盤を持つ V4 は、対局から
 * 取った行で、盤の段をまたいで区切る。どちらの経路でも全てのパラメーターに勾配が届く。順伝播の区切り（{@link Context#scoped}）で途中の
 * 配列を閉じても、閉じないときと損失・s・勾配がビットで同じ。
 * 記録しない使い方（{@link AttentionTape#forwardOnly}、アンカーの推論）では、s が推論の経路と同じ。
 */
public class AttentionTapeTest {
  private static final Logger log = LoggerFactory.getLogger(AttentionTapeTest.class);

  private static final int[] EVENTS = {0, 3, 9, 17};

  /** 盤を持つ V4 で比べる対局の行の数。 */
  private static final int BOARD_ROWS = 12;

  /** 盤を持つ V4 の対局の行を取る、最初の半荘の乱数の種。 */
  private static final int BOARD_SEED = 800;

  /** 盤を持つ V4 の BF16 の比べで、勾配をつなぐバッチの数。 */
  private static final int BOARD_BATCHES = 8;

  /** 型ごとの FFN の小さな形（CPU で速く回す）。 */
  private static final PrismShape TYPED = new PrismShape.V3(64, 128, 64, 128, 256, 128, true);

  /** 型ごとの FFN の小さな形で、候補層の 2 段目のない形。 */
  private static final PrismShape TYPED_ONE_STAGE =
      new PrismShape.V3(64, 128, 64, 128, 256, 128, false);

  @DataProvider
  public Object[][] shapes() {
    return new Object[][] {
      {Batches.small(PrismShape.MIN_DEPTH)},
      {Batches.small(PrismShape.MAX_DEPTH)},
      {TYPED},
      {TYPED_ONE_STAGE},
      {ShapeArm.V3.shape(ShapeArm.V3_DEPTH)}
    };
  }

  @Test(timeOut = 600_000, dataProvider = "shapes")
  public void tapeKeepsTheGradients(PrismShape shape) {
    compare(shape, Precision.FLOAT32);
  }

  /**
   * 盤を持つ V4 でも、つなぎ込みが勾配を落とさない（FP32 と BF16）。埋め込みの直後の盤の段と各層の後の盤の段は、葉と葉の間の自動微分の
   * 木に入り、最後の正規化の葉は候補層と 2 段目の両方が読む。BF16 の丸めのずれはバッチの勾配の大きさに
   * 依らないので、1 つのバッチでは、勾配が打ち消し合って小さくなったテンソルで差の比が大きく出る。そこで BF16 では、行の違う
   * {@link #BOARD_BATCHES} 個のバッチの勾配をつないで比べる。
   */
  @Test(timeOut = 600_000, dataProvider = "boardArms", dataProviderClass = ModelShapes.class)
  public void boardTapeKeepsTheGradients(PrismShape shape) {
    compare(shape, List.of(board(shape, BOARD_SEED)), Precision.FLOAT32);
    compare(
        shape,
        IntStream.range(0, BOARD_BATCHES).mapToObj(i -> board(shape, BOARD_SEED + i)).toList(),
        Precision.BFLOAT16);
  }

  /**
   * BF16（GPU の学習と同じ丸め）でも、つなぎ込みが勾配を落とさない。2 つの経路の差は和の順と、そこから来る BF16 の丸めの違い（正規化の
   * 出力にまれに出る 1 ulp がネットワークで広がる）だけで、どちらの経路も FP32 から丸めの分だけずれる（型ごとの小さな形で s が約 2.5%）。
   * そこで、記録する経路の s の FP32 からのずれが djl の経路の 1.25 倍以内で、テンソルごとの勾配の差が 5e-2 未満であることを見る
   * （つなぎ込みで勾配の経路が抜ければ 1 の桁になる）。
   */
  @Test(timeOut = 600_000)
  public void tapeKeepsTheGradientsInBfloat16() {
    compare(Batches.small(PrismShape.MIN_DEPTH), Precision.BFLOAT16);
    compare(Batches.small(PrismShape.MAX_DEPTH), Precision.BFLOAT16);
    compare(TYPED, Precision.BFLOAT16);
  }

  /** 記録しない使い方: 推論の s が、djl-rocm の演算での推論と、和の順の違いを除いて同じ。 */
  @Test(timeOut = 600_000, dataProvider = "shapes")
  public void forwardOnlyKeepsTheInferenceScores(PrismShape shape) {
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      PrismNetwork network = network(manager, shape);
      Sample sample = sample(shape);
      float[] reference = infer(network, manager, sample, null);
      float[] kernels =
          infer(network, manager, sample, AttentionTape.forwardOnly(new ReferenceAttention()));
      double error = relative(reference, kernels);
      log.info("PRISM-TAPE-INFERENCE shape={} scores rel={}", shape, String.format("%.3g", error));
      Assert.assertTrue(Batches.maxAbs(reference) > 1e-3f, "scores must be non-trivial");
      Assert.assertTrue(error < 1e-5, shape + " scores rel " + error);
    }
  }

  /** 盤を持つ V4 の記録しない使い方: 推論の s が、djl-rocm の演算での推論と、和の順の違いを除いて同じ。 */
  @Test(timeOut = 600_000, dataProvider = "boardArms", dataProviderClass = ModelShapes.class)
  public void forwardOnlyKeepsTheBoardInferenceScores(PrismShape shape) {
    forwardOnlyKeepsTheInferenceScores(shape);
  }

  /** 記録する使い方は推論では拒み、1 つの記録は 1 回の順伝播だけを記録する。 */
  @Test
  public void aRecordingTapeTrainsOneForwardPass() {
    Assert.assertThrows(
        IllegalArgumentException.class,
        () -> Pass.inference(Precision.FLOAT32, new AttentionTape(new ReferenceAttention())));
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      AttentionTape tape = new AttentionTape(new ReferenceAttention());
      tape.open(manager);
      Assert.assertThrows(IllegalStateException.class, () -> tape.open(manager));
    }
  }

  /**
   * 区切りで途中の配列を閉じる順伝播と、区切りを作らない順伝播（{@link Context.Intermediates#KEEP}）で、損失・s・全ての勾配がビットで
   * 同じ（記録の有無、v2 の深さ 2・型ごとの FFN の小さな形・盤を持つ V4、FP32 と BF16）。どちらも作ったばかりの同じネットワークで 1 回だけ回す
   * （勾配のバッファの有無で 0 の符号が変わらないように）。
   */
  @Test(timeOut = 600_000)
  public void closingIntermediatesKeepsEveryBit() {
    for (Precision precision : Precision.values()) {
      for (PrismShape shape :
          List.of(Batches.small(PrismShape.MIN_DEPTH), TYPED, new PrismShape.V4())) {
        for (boolean recorded : new boolean[] {false, true}) {
          try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
            Sample sample = sample(shape);
            Outcome closed =
                run(
                    network(manager, shape),
                    manager,
                    sample,
                    recorded,
                    precision,
                    Context.Intermediates.CLOSE);
            Outcome kept =
                run(
                    network(manager, shape),
                    manager,
                    sample,
                    recorded,
                    precision,
                    Context.Intermediates.KEEP);
            String label = shape + " " + precision + (recorded ? " tape" : " djl");
            log.info(
                "PRISM-TAPE-SCOPES {} loss {} vs {}",
                label,
                String.format("%.7f", closed.loss()),
                String.format("%.7f", kept.loss()));
            Assert.assertEquals(
                Float.floatToRawIntBits(closed.loss()),
                Float.floatToRawIntBits(kept.loss()),
                label + " loss");
            Assert.assertTrue(Arrays.equals(closed.scores(), kept.scores()), label + " scores");
            for (Map.Entry<String, float[]> entry : kept.gradients().entrySet()) {
              Assert.assertTrue(
                  Arrays.equals(entry.getValue(), closed.gradients().get(entry.getKey())),
                  label + " gradient " + entry.getKey());
            }
          }
        }
      }
    }
  }

  private record Outcome(float loss, float[] scores, Map<String, float[]> gradients) {}

  /** 乱したネットワーク（種は形に依らず同じ）。 */
  private static PrismNetwork network(NDManager manager, PrismShape shape) {
    manager.getEngine().setRandomSeed(3);
    PrismNetwork network = new PrismNetwork(FOUR_PLAYER, shape);
    network.initialize(manager);
    Batches.perturb(network, 0.05f, 7);
    return network;
  }

  /** 手番・応答・鳴いた後の行を、イベントの数を変えて 12 行作る。 */
  private static List<Batches.Row> rows() {
    List<Batches.Row> rows = new ArrayList<>();
    for (int r = 0; r < 12; r++) {
      int events = EVENTS[r % EVENTS.length];
      rows.add(
          switch (r % 4) {
            case 0, 1 -> Batches.turn(events);
            case 2 -> Batches.response(events);
            default -> Batches.postCall(events);
          });
    }
    return rows;
  }

  /**
   * 1 回の順伝播と逆伝播に使う入力と教師。
   *
   * @param inputs マネージャーに入力を作る
   * @param labels 行ごとの値の教師
   * @param auxiliary 補助のヘッドの教師
   */
  private record Sample(
      Function<NDManager, NetworkInputs> inputs,
      List<ValueLabel> labels,
      AuxiliaryLabels auxiliary) {}

  /** 形に合う入力と教師。盤を持つ V4 は対局から取った行、ほかは合成した行。 */
  private static Sample sample(PrismShape shape) {
    return shape instanceof PrismShape.V4 ? board(shape, BOARD_SEED) : synthetic();
  }

  /** 合成した行（{@link #rows}）と、全ての手を測った乱数の教師。 */
  private static Sample synthetic() {
    Batch batch = Batches.build(rows(), 5);
    return new Sample(batch::inputs, Batches.values(batch, 11), Batches.auxiliary(batch, 13));
  }

  /** 形の入力の形式で符号化した対局の行（種 seed の半荘から）と、全ての手を測った乱数の教師。読みのヘッドは持たない。 */
  private static Sample board(PrismShape shape, int seed) {
    HostBatch host = HipFixtures.encode(HipFixtures.mixedRows(BOARD_ROWS, seed), shape);
    HipParity.Actions actions = HipParity.Actions.of(host);
    Random random = new Random(11);
    List<ValueLabel> labels = new ArrayList<>();
    for (int count : actions.rowCount()) {
      float[] values = new float[count];
      for (int i = 0; i < count; i++) {
        values[i] = random.nextFloat() - 0.5f;
      }
      labels.add(new ValueLabel(values, 0.1f, 1f));
    }
    AuxiliaryLabels auxiliary =
        Batches.auxiliary(
            0,
            actions.roles().length,
            a -> TargetSchema.hasCandidateTargets(actions.roles()[a]),
            13);
    return new Sample(scope -> EagerStages.inputs(scope, host), labels, auxiliary);
  }

  private static float[] infer(
      PrismNetwork network, NDManager manager, Sample sample, AttentionTape attention) {
    try (NDManager step = manager.newSubManager()) {
      return network
          .forward(
              new ParameterStore(manager, false),
              sample.inputs().apply(step),
              Pass.inference(Precision.FLOAT32, attention))
          .scores()
          .toFloatArray();
    }
  }

  private static void compare(PrismShape shape, Precision precision) {
    compare(shape, List.of(synthetic()), precision);
  }

  private static void compare(PrismShape shape, List<Sample> batches, Precision precision) {
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      PrismNetwork network = network(manager, shape);
      Outcome reference = run(network, manager, batches, false, precision);
      Outcome tape = run(network, manager, batches, true, precision);
      boolean exact = precision == Precision.FLOAT32;
      Assert.assertEquals(
          tape.loss(), reference.loss(), (exact ? 1e-5f : 1e-2f) * Math.abs(reference.loss()));
      double scoreError = relative(reference.scores(), tape.scores());
      List<Map.Entry<String, Double>> ratios = new ArrayList<>();
      for (Map.Entry<String, float[]> entry : reference.gradients().entrySet()) {
        float[] expected = entry.getValue();
        double norm = Math.sqrt(squared(expected));
        double error = Math.sqrt(difference(expected, tape.gradients().get(entry.getKey())));
        ratios.add(Map.entry(entry.getKey(), norm > 1e-12 ? error / norm : error));
      }
      ratios.sort(Map.Entry.<String, Double>comparingByValue().reversed());
      String worstName = ratios.getFirst().getKey();
      double worst = ratios.getFirst().getValue();
      // BF16 では 2 つの経路がそれぞれ FP32 から丸めの分だけずれるので、FP32 の s からのずれも比べる
      double djlRounding = 0;
      double tapeRounding = 0;
      if (!exact) {
        Outcome fp32 = run(network, manager, batches, false, Precision.FLOAT32);
        djlRounding = relative(fp32.scores(), reference.scores());
        tapeRounding = relative(fp32.scores(), tape.scores());
      }
      log.info(
          "PRISM-TAPE-CPU shape={} {} loss {} vs {} scores rel={} from FP32 djl={} tape={} worst"
              + " gradients {}",
          shape,
          precision,
          String.format("%.7f", reference.loss()),
          String.format("%.7f", tape.loss()),
          String.format("%.3g", scoreError),
          String.format("%.3g", djlRounding),
          String.format("%.3g", tapeRounding),
          ratios.subList(0, Math.min(8, ratios.size())).stream()
              .map(entry -> entry.getKey() + "=" + String.format("%.3g", entry.getValue()))
              .toList());
      Assert.assertTrue(Batches.maxAbs(reference.scores()) > 1e-3f, "scores must be non-trivial");
      Assert.assertTrue(scoreError < (exact ? 1e-5 : 1e-2), "scores rel " + scoreError);
      Assert.assertTrue(worst < (exact ? 1e-4 : 5e-2), "gradient " + worstName + " rel " + worst);
      Assert.assertTrue(
          tapeRounding <= 1.25 * djlRounding,
          "the tape's scores are further from FP32 ("
              + tapeRounding
              + ") than djl's ("
              + djlRounding
              + ")");
      Assert.assertEquals(
          silent(reference.gradients()), List.of(), shape + " djl gradients that are all zero");
      Assert.assertEquals(
          silent(tape.gradients()), List.of(), shape + " tape gradients that are all zero");
    }
  }

  /** 勾配が全て 0 のパラメーター。 */
  private static List<String> silent(Map<String, float[]> gradients) {
    List<String> names = new ArrayList<>();
    for (Map.Entry<String, float[]> entry : gradients.entrySet()) {
      if (Batches.maxAbs(entry.getValue()) == 0) {
        names.add(entry.getKey());
      }
    }
    return names;
  }

  /** バッチごとに順伝播と逆伝播を 1 回ずつ実行し、損失を足して、s と勾配をバッチの順につなぐ。 */
  private static Outcome run(
      PrismNetwork network,
      NDManager manager,
      List<Sample> batches,
      boolean recorded,
      Precision precision) {
    float loss = 0;
    float[] scores = new float[0];
    Map<String, float[]> gradients = new LinkedHashMap<>();
    for (Sample batch : batches) {
      Outcome outcome =
          run(network, manager, batch, recorded, precision, Context.Intermediates.CLOSE);
      loss += outcome.loss();
      scores = join(scores, outcome.scores());
      outcome
          .gradients()
          .forEach((name, values) -> gradients.merge(name, values, AttentionTapeTest::join));
    }
    return new Outcome(loss, scores, gradients);
  }

  private static float[] join(float[] head, float[] tail) {
    float[] joined = Arrays.copyOf(head, head.length + tail.length);
    System.arraycopy(tail, 0, joined, head.length, tail.length);
    return joined;
  }

  private static Outcome run(
      PrismNetwork network,
      NDManager manager,
      Sample sample,
      boolean recorded,
      Precision precision,
      Context.Intermediates intermediates) {
    List<ValueLabel> labels = sample.labels();
    AuxiliaryLabels auxiliary = sample.auxiliary();
    boolean[] measured = ValueLabel.measured(labels);
    PrismLoss loss = new PrismLoss(AuxiliaryLoss.standard());
    float value;
    float[] scores;
    try (NDManager step = manager.newSubManager();
        GradientCollector collector = manager.getEngine().newGradientCollector()) {
      AttentionTape tape = recorded ? new AttentionTape(new ReferenceAttention()) : null;
      Outputs outputs =
          network.forward(
              new ParameterStore(manager, false),
              sample.inputs().apply(step),
              Pass.training(precision, measured, auxiliary, tape),
              intermediates);
      NDArray total = loss.total(step, outputs, labels, auxiliary, 1f, labels.size(), 1f);
      if (tape == null) {
        collector.backward(total);
      } else {
        tape.backward(collector, total);
      }
      value = total.getFloat();
      scores = outputs.scores().toFloatArray();
    }
    return new Outcome(value, scores, Batches.takeGradients(network));
  }

  private static double relative(float[] expected, float[] actual) {
    return Math.sqrt(difference(expected, actual) / Math.max(squared(expected), 1e-30));
  }

  private static double squared(float[] values) {
    double sum = 0;
    for (float value : values) {
      sum += (double) value * value;
    }
    return sum;
  }

  private static double difference(float[] expected, float[] actual) {
    double sum = 0;
    for (int i = 0; i < expected.length; i++) {
      double d = (double) expected[i] - actual[i];
      sum += d * d;
    }
    return sum;
  }
}
