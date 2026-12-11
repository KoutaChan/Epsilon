package com.epsilon.prism.settings;

import com.epsilon.agent.eval.SeatingSettings;
import com.epsilon.agent.learn.GrpTraining;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.KeyInfo;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Settings;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.agent.settings.Toml;
import com.epsilon.mahjong.engine.DrawOrder;
import com.epsilon.mahjong.rules.RankUtility;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.TestSettings;
import com.epsilon.prism.app.PrismApp;
import com.epsilon.prism.collect.Sampling;
import com.epsilon.prism.core.ClassTables;
import com.epsilon.prism.core.DecisionClass;
import com.epsilon.prism.core.TwinDiscard;
import com.epsilon.prism.grp.PhiSettings;
import com.epsilon.prism.learn.FitSettings;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.ShapeArm;
import com.epsilon.prism.noise.AllocationSettings;
import com.epsilon.prism.noise.LedgerCalibration;
import com.epsilon.prism.noise.LedgerSettings;
import com.epsilon.prism.noise.TempoLrMode;
import com.epsilon.prism.noise.TempoSettings;
import com.epsilon.prism.rows.Row;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import org.testng.Assert;
import org.testng.annotations.Test;

/** 四人打ちの設定の往復と、ルールや他の節と食い違う設定の拒否。 */
public class PrismSettingsTest {

  @Test
  public void presetSectionsRoundTrip() {
    var original =
        TestSettings.bind(
            List.of("production", "smoke"),
            "run.variant=TENHOU_4P",
            "noise.ledger.mode=APPLY",
            "noise.ledger.calibration.mode=SHADOW",
            "noise.ledger.calibration.gapGrid=5");
    Assert.assertEquals(original.value().inference().kernels(), Kernels.NATIVE);
    Assert.assertEquals(original.value().schedule().iterations(), 2);
    Assert.assertEquals(original.value().evaluation().tables().keySet(), Set.of("smoke"));

    String written = Toml.write(original.tree());
    var saved = Layer.parse("saved settings", Layer.Source.RECORD, written);
    var read = Settings.bind(PrismSettings.class, PrismApp.application().stack(List.of(saved)));
    Assert.assertEquals(Toml.write(read.tree()), written);
    var ledger = (LedgerSettings.Apply) read.value().noise().ledger();
    var calibration = (LedgerCalibration.Shadow) ledger.calibration();
    Assert.assertEquals(calibration.gapGrid(), 5);
  }

  /** 三人打ちの系譜のプリセットは四人打ちの jar にも入るが、四人打ちの run では席の分け方（3 席ぶん）を英語の理由で拒む。 */
  @Test
  public void theThreePlayerLineagePresetIsRefusedOnFourPlayerRuns() {
    for (List<String> presets :
        List.of(
            List.of("three-player-lineage"),
            List.of("production", "three-player-lineage"),
            List.of("three-player-lineage", "production"))) {
      SettingsException refused =
          Assert.expectThrows(SettingsException.class, () -> TestSettings.bind(presets));
      List<String> splits =
          refused.problems().stream()
              .filter(
                  problem ->
                      problem.contains("seating.splits") && problem.contains("TENHOU_4P has 4"))
              .toList();
      Assert.assertTrue(
          splits.stream()
              .anyMatch(problem -> problem.contains("evaluation.tables.champion.seating.splits")),
          presets + " -> " + refused.problems());
      for (String problem : splits) {
        Assert.assertTrue(problem.contains("preset three-player-lineage"), problem);
        Assert.assertTrue(problem.chars().allMatch(c -> c < 0x80), "not English: " + problem);
      }
    }
  }

  /**
   * まとめ直しは既定で切。入れると、閉じた反復の数が周期の倍数で、たどり直すコホートの数以上になった境目で行う。たどり直すコホートの
   * 数は残すコホートの数以下で、TEMPO を使う設定でだけ受け付ける。学習率のピークの倍率は FULL で 1、GAIN で TEMPO の倍率。ピークと下限の倍率を分けた学習の設定は、同じ倍率なら 1 つの
   * 倍率の設定と同じ。
   */
  @Test
  public void theRunUtilityIsTenhouByDefaultAndReachesPhi() {
    PrismSettings defaults = TestSettings.of();
    Assert.assertEquals(defaults.utility(), RankUtility.TENHOU);
    Assert.assertEquals(defaults.phiSetup().utility(), RankUtility.TENHOU);
    PrismSettings average = TestSettings.of("run.utility=AVERAGE_RANK_TENHOU_SPAN");
    Assert.assertEquals(average.utility(), RankUtility.AVERAGE_RANK_TENHOU_SPAN);
    Assert.assertEquals(average.phiSetup().utility(), RankUtility.AVERAGE_RANK_TENHOU_SPAN);
    // 平均順位に比例し、1 位と最下位の差は TENHOU と同じ
    for (Variant variant : Variant.values()) {
      int last = variant.seats() - 1;
      double scale =
          (RankUtility.TENHOU.value(variant, 0) - RankUtility.TENHOU.value(variant, last)) / 2;
      for (int rank = 0; rank <= last; rank++) {
        Assert.assertEquals(
            RankUtility.AVERAGE_RANK_TENHOU_SPAN.value(variant, rank),
            scale * RankUtility.AVERAGE_RANK.value(variant, rank),
            1e-12,
            variant + " rank " + rank);
      }
    }
  }

  @Test
  public void consolidationIsOffByDefaultAndDueEveryPeriodOnceTheWindowIsKept() {
    FittingSettings defaults = TestSettings.of().fit();
    Assert.assertTrue(defaults.consolidate() instanceof ConsolidateSettings.Off);
    for (int version = 1; version <= 64; version++) {
      Assert.assertFalse(defaults.consolidate().due(version));
    }
    ConsolidateSettings.On on =
        (ConsolidateSettings.On)
            TestSettings.of("fit.consolidate.enabled=true").fit().consolidate();
    Assert.assertEquals(on, new ConsolidateSettings.On(16, 16, TempoLrMode.FULL, 1.0));
    for (int version = 1; version <= 64; version++) {
      Assert.assertEquals(on.due(version), version == 17 || version == 33 || version == 49);
    }
    ConsolidateSettings wide =
        TestSettings.of(
                "fit.consolidate.enabled=true",
                "fit.consolidate.period=4",
                "fit.consolidate.window=8",
                "fit.consolidate.lrMode=GAIN")
            .fit()
            .consolidate();
    for (int version = 1; version <= 20; version++) {
      Assert.assertEquals(wide.due(version), version == 9 || version == 13 || version == 17);
    }
    Assert.assertEquals(on.peakScale(0.15), 1.0);
    Assert.assertEquals(((ConsolidateSettings.On) wide).peakScale(0.15), 0.15);
    // 既定の倍率 1 では、たどり直しの学習率の計画は倍率を足す前とビットまで同じ。0.5 ならピークも下限も半分になる
    FittingSettings fit = TestSettings.of("fit.consolidate.enabled=true").fit();
    Assert.assertEquals(fit.fit(8, on.peakScale(0.15), on.peakScale(0.15)), fit.fit(8, 1, 1));
    Assert.assertEquals(
        fit.fit(8, ((ConsolidateSettings.On) wide).peakScale(0.15), 0.15), fit.fit(8, 0.15, 0.15));
    ConsolidateSettings.On half =
        (ConsolidateSettings.On)
            TestSettings.of("fit.consolidate.enabled=true", "fit.consolidate.lrScale=0.5")
                .fit()
                .consolidate();
    Assert.assertEquals(half, new ConsolidateSettings.On(16, 16, TempoLrMode.FULL, 0.5));
    Assert.assertEquals(half.peakScale(0.15), 0.5);
    Assert.assertEquals(
        fit.fit(8, half.peakScale(0.15), half.peakScale(0.15)).lrPeak(), 0.5 * fit.lrPeak());
    Assert.assertEquals(
        fit.fit(8, half.peakScale(0.15), half.peakScale(0.15)).lrFloor(), 0.5 * fit.lrFloor());
    Assert.assertEquals(
        new ConsolidateSettings.On(4, 8, TempoLrMode.GAIN, 0.5).peakScale(0.15), 0.5 * 0.15);
    rejects(
        "fit.consolidate.lrScale", "", "fit.consolidate.enabled=true", "fit.consolidate.lrScale=0");
    rejects(
        "fit.consolidate.lrScale",
        "",
        "fit.consolidate.enabled=true",
        "fit.consolidate.lrScale=1.5");
    rejects(
        "fit.consolidate.window",
        "are kept",
        "fit.consolidate.enabled=true",
        "fit.consolidate.window=17");
    rejects(
        "fit.consolidate.enabled",
        "enable noise.tempo",
        "fit.consolidate.enabled=true",
        "noise.tempo.enabled=false");
    Assert.assertEquals(defaults.fit(7, 0.3, 0.3), defaults.fit(7, 0.3));
    Assert.assertEquals(defaults.fit(7, 1, 0.15).lrPeak(), defaults.lrPeak());
    Assert.assertEquals(defaults.fit(7, 1, 0.15).lrFloor(), defaults.lrFloor() * 0.15);
  }

  @Test
  public void wholeConfigChecksNameTheKey() throws IOException {
    String table = "evaluation.tables.t.";
    String[] heuristic = TestSettings.table("t", "heuristic", 8, 1, 1);
    // 1 つずつ確かめる: 拒まれる上書きと、エラーメッセージに入るキーのパスと理由
    // 補正の R² でゲインを上げる TEMPO には、補正する帳簿のモードが要る
    rejects("noise.tempo.noiseGain", "needs ledger mode APPLY", "noise.ledger.mode=RECORD");
    rejects(
        "noise.ledger.calibration.gapGrid",
        "expected an integer",
        "noise.ledger.mode=APPLY",
        "noise.ledger.calibration.mode=SHADOW",
        "noise.ledger.calibration.gapGrid=1");
    rejects(
        "inference.precision",
        "native kernels compute in BFLOAT16",
        "inference.devices=[\"gpu0\"]",
        "inference.kernels=NATIVE",
        "inference.precision=FLOAT32");
    rejects(table + "walls", "multiple of 4", TestSettings.concat(heuristic, table + "walls=6"));
    // 全ての席の割り当てを打つ卓は、分け方（1v3 など）の席の数の和が卓の席の数と同じときだけ通る。1 半荘ずつの卓は、計画した牌山を全て打つときだけ通る
    String[] placements =
        TestSettings.concat(
            heuristic, table + "seating={kind = \"EVERY_PLACEMENT\", splits = [\"1v3\", \"3v1\"]}");
    Assert.assertEquals(
        TestSettings.of(placements).evaluation().tables().get("t").seating(),
        new SeatingSettings.EveryPlacement(List.of("1v3", "3v1")));
    rejects(
        table + "seating.splits",
        "seats 3",
        TestSettings.concat(
            heuristic, table + "seating={kind = \"EVERY_PLACEMENT\", splits = [\"1v2\"]}"));
    rejects(
        table + "stop",
        "stops FIXED",
        TestSettings.concat(
            heuristic,
            table + "walls=1024",
            table + "stop={kind = \"PRECISION\", error = 0.01, alpha = 0.01, checkEvery = 512}"));
    rejects("evaluation.anchor", "anchor", TestSettings.concat(heuristic, "evaluation.anchor=t"));
    // Φ の組み合わせ: 自前の GRP の運用のキーは自前の GRP の設定でしか使えず、固定の GRP には GRP が要る
    rejects("phi.grp", "", "phi.source=SCORE_RANK", "phi.grp.monitor=SCORE");
    rejects("phi.grp", "", "phi.source=FIXED_GRP");
    // 正しい卓は通る
    Assert.assertEquals(TestSettings.of(heuristic).evaluation().tables().get("t").walls(), 8);

    // クラスの表は、ルールのクラスをちょうど 1 回ずつ持つ（ルールの層から 1 行を抜くと、足りないクラスを名前で拒む）
    String layer = variantLayer();
    String dropped = layer.replaceFirst("(?m)^CALL = 0\\.03\\r?\\n", "");
    Assert.assertNotEquals(dropped, layer);
    List<Layer> layers = new ArrayList<>();
    layers.add(Layer.parse("variant without CALL", Layer.Source.BUNDLED, dropped));
    layers.add(Layer.assignments("test run", List.of("run.variant=TENHOU_4P", "run.seed=1")));
    SettingsException missing =
        Assert.expectThrows(
            SettingsException.class, () -> Settings.bind(PrismSettings.class, layers));
    String problems = missing.problems().toString();
    Assert.assertTrue(
        problems.contains("labels.rollin") && problems.contains("missing [CALL]"), problems);
    // 全ての手を測るクラスは、ルールのクラスから選ぶ
    Assert.assertEquals(
        TestSettings.of("noise.rates.allActions=[CALL]").noise().rates().allActions(),
        Set.of(DecisionClass.CALL));
  }

  /**
   * 分岐の配り方は既定で OFF で、表は空。表だけを書いても、モードが OFF なら収集はどのクラスにも配り方を掛けない。APPLY では、書いた
   * クラスに上位の数と確率が入る。確率 1 の配り方は、全ての手を測るのと同じ。全ての合法手を測らないクラスの配り方、範囲の外の値、片方の
   * キーだけの配り方は拒む。主経路のラベル行の重みは既定でどのクラスも 1 で、書いたクラスだけが
   * 替わる。写しの中のラベル行と根の記録の重みは、いつも 1。
   */
  @Test
  public void allocationIsOffByDefaultAndThinsOnlyClassesThatMeasureEveryAction() {
    PrismSettings defaults = TestSettings.of();
    Assert.assertEquals(defaults.noise().allocation().mode(), AllocationSettings.Mode.OFF);
    Assert.assertTrue(defaults.noise().allocation().table().isEmpty());
    String[] table = {
      "noise.allocation.table.DISCARD_EARLY={top = 3, rest = 0.25}",
      "noise.allocation.table.DISCARD_MID.top=2",
      "noise.allocation.table.DISCARD_MID.rest=0.5",
      "noise.allocation.table.DISCARD_LATE={top = 3, rest = 1.0}"
    };
    for (PrismSettings off : List.of(defaults, TestSettings.of(table))) {
      Sampling sampling = Sampling.of(off);
      for (DecisionClass c : DecisionClass.values()) Assert.assertNull(sampling.allocation(c));
    }
    PrismSettings settings =
        TestSettings.of(TestSettings.concat(table, "noise.allocation.mode=APPLY"));
    Assert.assertEquals(settings.noise().allocation().mode(), AllocationSettings.Mode.APPLY);
    Assert.assertEquals(
        settings.noise().allocation().table().get(DecisionClass.DISCARD_LATE),
        new AllocationSettings.Rule(3, 1.0));
    Sampling sampling = Sampling.of(settings);
    Assert.assertEquals(
        sampling.allocation(DecisionClass.DISCARD_EARLY), new AllocationSettings.Rule(3, 0.25));
    Assert.assertEquals(
        sampling.allocation(DecisionClass.DISCARD_MID), new AllocationSettings.Rule(2, 0.5));
    Assert.assertNull(sampling.allocation(DecisionClass.DISCARD_LATE));
    Assert.assertNull(sampling.allocation(DecisionClass.THREAT));
    rejects(
        "noise.allocation.table",
        "rates.allActions",
        "noise.allocation.table.THREAT={top = 3, rest = 0.25}");
    rejects(
        "noise.allocation.table",
        "",
        "noise.allocation.table.DISCARD_EARLY={top = 0, rest = 0.25}");
    rejects(
        "noise.allocation.table", "", "noise.allocation.table.DISCARD_EARLY={top = 3, rest = 0}");
    rejects(
        "noise.allocation.table", "", "noise.allocation.table.DISCARD_EARLY={top = 3, rest = 1.5}");
    rejects("noise.allocation.table", "", "noise.allocation.table.DISCARD_EARLY.top=3");
    rejects("noise.allocation", "", "noise.allocation.mode=ALWAYS");

    for (DecisionClass c : DecisionClass.values())
      for (Row.Source source : Row.Source.values())
        Assert.assertEquals(defaults.fit().fit(10, 1).rowWeight(source, c), 1f);
    FitSettings weighted =
        TestSettings.of("fit.mainRowWeight.DISCARD_EARLY=0.5", "fit.mainRowWeight.DISCARD_MID=0.25")
            .fit()
            .fit(10, 1);
    Assert.assertEquals(weighted.rowWeight(Row.Source.MAIN, DecisionClass.DISCARD_EARLY), 0.5f);
    Assert.assertEquals(weighted.rowWeight(Row.Source.MAIN, DecisionClass.DISCARD_MID), 0.25f);
    Assert.assertEquals(weighted.rowWeight(Row.Source.MAIN, DecisionClass.DISCARD_LATE), 1f);
    Assert.assertEquals(weighted.rowWeight(Row.Source.MAIN, DecisionClass.THREAT), 1f);
    Assert.assertEquals(weighted.rowWeight(Row.Source.ROLLIN, DecisionClass.DISCARD_EARLY), 1f);
    Assert.assertEquals(weighted.rowWeight(Row.Source.ROOT, DecisionClass.DISCARD_EARLY), 1f);
    rejects("fit.mainRowWeight", "", "fit.mainRowWeight.DISCARD_EARLY=0");
  }

  /** PRISM の王者の決闘は良いだけで昇格させ、確かめの卓を打たないので、確かめの卓を書いた設定は拒む。 */
  @Test
  public void aConfirmTableIsRefusedBecauseThePrismDuelPlaysNone() {
    String champion = "evaluation.tables.champion.";
    String outside = "evaluation.tables.outside.";
    String[] duel = {
      champion + "opponent=champion",
      champion + "seating={kind = \"EVERY_PLACEMENT\", splits = [\"1v3\", \"3v1\"]}",
      champion + "draws=SEAT_STREAMS",
      champion + "wallSet=FRESH",
      champion + "walls=1024",
      champion
          + "stop={kind = \"TEST\", evenMargin = 0.05, alpha = 0.05, spending = 1.0, checkEvery ="
          + " 512, promote = true}",
      champion + "score=RANK",
      champion + "every=1",
      champion + "from=2"
    };
    Assert.assertEquals(TestSettings.of(duel).evaluation().promoting().orElseThrow(), "champion");
    rejects(
        champion + "confirm",
        "plays no confirm table",
        TestSettings.concat(
            duel,
            champion + "confirm=outside",
            outside + "opponent=prism:/tmp/x",
            outside + "seating={kind = \"EVERY_PLACEMENT\", splits = [\"1v3\"]}",
            outside + "draws=SEAT_STREAMS",
            outside + "wallSet=FIXED",
            outside + "walls=8",
            outside + "stop=FIXED",
            outside + "score=RANK",
            outside + "confirmMargin=0.01",
            outside + "every=0",
            outside + "from=0"));
  }

  @Test
  public void theFourPlayerLayerUsesOnlyItsDecisionClasses() {
    Set<DecisionClass> classes = ClassTables.classes(Variant.TENHOU_4P);
    PrismSettings settings = TestSettings.of();
    Assert.assertEquals(settings.labels().rollin().keySet(), classes);
    Assert.assertEquals(settings.fit().temperature().keySet(), classes);
    Assert.assertEquals(settings.noise().rates().table().keySet(), classes);
    rejects("labels.rollin", "not of the variant [NUKI]", "labels.rollin.NUKI=0.02");
    rejects("noise.rates.allActions", "classes of TENHOU_4P", "noise.rates.allActions=[NUKI]");
  }

  @Test
  public void eachNoiseMeasureSwitchedOffTakesTheRawPath() {
    PrismSettings defaults = TestSettings.of();
    Assert.assertTrue(defaults.noise().tempo() instanceof TempoSettings.On);
    Assert.assertTrue(defaults.noise().ledger().corrects());
    Assert.assertEquals(defaults.noise().crn().draws(), DrawOrder.SEAT_STREAMS);

    // TEMPO を切ると、教師は補正した Y のままで、アンカーなし・ゲイン 1・学習率の倍率 1 になる（R² にも反復にも依らない）
    TempoSettings tempo = TestSettings.of("noise.tempo.enabled=false").noise().tempo();
    Assert.assertTrue(tempo instanceof TempoSettings.Off, tempo.toString());
    for (int t : new int[] {1, 2, 40}) {
      for (double r2 : new double[] {0, 0.3}) {
        Assert.assertEquals(tempo.gain(t, r2), 1.0);
        Assert.assertEquals(tempo.learningRateScale(t, r2), 1.0);
      }
    }
    Assert.assertFalse(tempo.anchored());
    Assert.assertFalse(tempo.resetsOnPhiKind());
    Assert.assertTrue(
        TestSettings.of("noise.tempo.enabled=false").noise().ledger().corrects(),
        "TEMPO off keeps Ỹ");

    // 帳簿を OFF にすると、書かず、当てはめず、補正もしない。RECORD は書くが、当てはめも補正もしない（教師は生の Y）。AUDIT は当てはめるが
    // 補正しない。TEMPO のゲインは、補正の R² を使わない設定にしておく
    String noGain = "noise.tempo.noiseGain=NONE";
    LedgerSettings off = TestSettings.of("noise.ledger.mode=OFF", noGain).noise().ledger();
    Assert.assertEquals(
        List.of(off.records(), off.fits(), off.corrects()), List.of(false, false, false));
    LedgerSettings record = TestSettings.of("noise.ledger.mode=RECORD", noGain).noise().ledger();
    Assert.assertEquals(
        List.of(record.records(), record.fits(), record.corrects()), List.of(true, false, false));
    LedgerSettings audit = TestSettings.of("noise.ledger.mode=AUDIT", noGain).noise().ledger();
    Assert.assertEquals(
        List.of(audit.records(), audit.fits(), audit.corrects()), List.of(true, true, false));
    // 切った機能でしか使わないキーを書くと拒む（RECORD の帳簿の ridge、切った TEMPO の gain）
    Assert.assertThrows(
        SettingsException.class,
        () -> TestSettings.of("noise.ledger.mode=RECORD", noGain, "noise.ledger.ridge=0.01"));
    Assert.assertThrows(
        SettingsException.class,
        () -> TestSettings.of("noise.tempo.enabled=false", "noise.tempo.gain=0.5"));

    // 席ごとのツモの列を切ると、半荘を始める呼び出しに牌山の順のツモが渡る
    Assert.assertEquals(
        TestSettings.of("noise.crn.seatStreams=false").noise().crn().draws(), DrawOrder.WALL_ORDER);
  }

  /**
   * 自前の GRP を学習し直すときの設定は、Φ の自前の GRP の設定の中の grp.training に書く。classic の GRP の学習と同じ record で、既定値も
   * 同じ。ほかの Φ の出どころでは書けない。
   */
  @Test
  public void theSelfGrpRefitsLearnByTheGrpTrainingKeys() {
    String[] self = {"phi.source=SELF_GRP", "phi.start.kind=SCORE_RANK"};
    GrpTraining defaults = ((PhiSettings.SelfGrp) TestSettings.of(self).phi()).grp().training();
    Assert.assertEquals(
        defaults, Settings.section(GrpTraining.class, "grp.training", List.of()).value());
    Assert.assertEquals(defaults, new GrpTraining(4096, 10.0, 2, 4, 1e-3, 16, 3e-4, 1));
    PhiSettings.SelfGrp written =
        (PhiSettings.SelfGrp)
            TestSettings.of(TestSettings.concat(self, "phi.grp.training.warmEpochs=3")).phi();
    Assert.assertEquals(written.grp().training().warmEpochs(), 3);
    rejects(
        "phi.grp.training.stopPatience",
        "below halvingPatience",
        TestSettings.concat(self, "phi.grp.training.stopPatience=1"));
    rejects("phi.grp", "", "phi.source=SCORE_RANK", "phi.grp.training.warmEpochs=3");
  }

  @Test
  public void networkReadsASelectedShapeAndRejectsAnInapplicableDepth() {
    Assert.assertEquals(TestSettings.of().network().shape(), PrismShape.standard(2));
    Assert.assertEquals(
        TestSettings.of("network.depth=3").network().shape(), PrismShape.standard(3));
    for (ShapeArm arm : ShapeArm.values()) {
      PrismShape expected = arm.shape();
      Assert.assertEquals(
          TestSettings.of("network.shape=" + arm.name()).network().shape(), expected, arm.name());
      if (arm.selectableDepth()) {
        Assert.assertEquals(
            TestSettings.of("network.shape=" + arm, "network.depth=3").network().shape(),
            arm.shape(3));
      }
    }
    rejects("network.depth", "does not apply", "network.shape=V3", "network.depth=3");
    rejects("network.depth", "does not apply", "network.shape=V4", "network.depth=2");
    rejects("network.shape", "one of", "network.shape=v3");
  }

  /**
   * 同値な打牌の切り方は行動方策セクションのキーで、既定はツモ切り。収集から効く（COLLECT）。手出しに替えられ、ほかの値はキーのパスを添えて拒む。
   * 系列の既定設定でもツモ切りを選ぶ。
   */
  @Test
  public void twinDiscardsAreTsumogiriByDefault() {
    Assert.assertEquals(TestSettings.of().behaviour().twinDiscard(), TwinDiscard.TSUMOGIRI);
    Assert.assertEquals(BehaviourSettings.defaults().twinDiscard(), TwinDiscard.TSUMOGIRI);
    Assert.assertEquals(
        TestSettings.of("behaviour.twinDiscard=TEDASHI").behaviour().twinDiscard(),
        TwinDiscard.TEDASHI);
    KeyInfo key =
        Settings.describe(PrismSettings.class).stream()
            .filter(info -> info.path().equals("behaviour.twinDiscard"))
            .findFirst()
            .orElseThrow();
    Assert.assertEquals(key.value(), "TSUMOGIRI");
    Assert.assertEquals(key.change(), Change.COLLECT);
    rejects("behaviour.twinDiscard", "", "behaviour.twinDiscard=SIDEWAYS");
  }

  /** 上書きを重ねた設定が拒まれ、どれかのエラーメッセージがキーのパスと理由を含むことを確かめる。 */
  private static void rejects(String path, String because, String... assignments) {
    SettingsException failure =
        Assert.expectThrows(SettingsException.class, () -> TestSettings.of(assignments));
    boolean named =
        failure.problems().stream()
            .anyMatch(problem -> problem.contains(path) && problem.contains(because));
    Assert.assertTrue(named, String.join(" ", assignments) + " -> " + failure.problems());
  }

  /** 四人打ちのルールの層の TOML を返す。 */
  private static String variantLayer() throws IOException {
    try (InputStream in =
        PrismApp.class.getClassLoader().getResourceAsStream("prism/variants/TENHOU_4P.toml")) {
      Assert.assertNotNull(in);
      return new String(in.readAllBytes(), StandardCharsets.UTF_8);
    }
  }
}
