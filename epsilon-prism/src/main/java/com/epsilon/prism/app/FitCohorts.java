package com.epsilon.prism.app;

import ai.djl.Model;
import ai.djl.ndarray.NDManager;
import com.epsilon.agent.app.Context;
import com.epsilon.agent.app.Named;
import com.epsilon.agent.app.Outcome;
import com.epsilon.agent.app.Span;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.RunDirectory;
import com.epsilon.agent.run.SettingsRow;
import com.epsilon.agent.run.SettingsRows;
import com.epsilon.agent.runtime.NetworkDevices;
import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.Difference;
import com.epsilon.agent.settings.InvalidSetting;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.agent.settings.RecordFile;
import com.epsilon.agent.settings.Settings;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.core.CrnSeeds;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.learn.AnchorScores;
import com.epsilon.prism.learn.CohortStore;
import com.epsilon.prism.learn.Fit;
import com.epsilon.prism.learn.FitPlan;
import com.epsilon.prism.learn.FitResult;
import com.epsilon.prism.learn.Selection;
import com.epsilon.prism.learn.Teacher;
import com.epsilon.prism.luck.LedgerCalibrator;
import com.epsilon.prism.luck.LedgerCorrection;
import com.epsilon.prism.luck.LedgerMeaning;
import com.epsilon.prism.luck.LedgerOutcome;
import com.epsilon.prism.luck.LedgerRecording;
import com.epsilon.prism.luck.LuckSettlement;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.ShapeArm;
import com.epsilon.prism.noise.NoiseSettings;
import com.epsilon.prism.noise.TempoSettings;
import com.epsilon.prism.policy.PolicyParams;
import com.epsilon.prism.rows.CohortWriter;
import com.epsilon.prism.run.LearnReport;
import com.epsilon.prism.run.Snapshot;
import com.epsilon.prism.settings.FittingSettings;
import com.epsilon.prism.settings.PrismSettings;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * run に保存したコホート（rows/&lt;t&gt;）でネットワークを学習し直し、バージョンの形で out/snapshot に書く。バージョン番号は最後の
 * コホートの番号 + 1 にする。学習の値は run の最新の設定の行から読む。{@code --set} で変えられるのは、学習から効くキー（FIT）だけ。run は
 * 読むだけで書かない。
 *
 * <p>教師は 3 つある。{@link Teacher#RAW RAW} は、範囲の全てのコホートから TRAIN のラベル行と根の記録（{@link Selection#LABELS_AND_ROOTS}）を
 * 選び、生の Y でアンカーなしに {@code fit.epochs} エポック学ぶ。{@link Mode#DISTILL DISTILL} は、固定のネットワーク
 * （{@code --teacher-network} のバージョンの m0）の s を、範囲の全ての行の全ての手に教える（{@link Teacher#distill}）。教師の s は学習の
 * 前に全ての行の分を 1 度だけ求める。測った手には、そのコホートを学んだ反復が教師に掛けた帳簿の補正と K′ でラベルを混ぜる。補正と K′ は、
 * まとめ直しと同じく run の報告から作り直し（{@link Consolidate#correction}）、行はその反復の設定の {@code fit.rows} で選ぶ。全ての
 * コホートの行を混ぜて {@code fit.epochs} エポック学ぶ。{@link Mode#LINEAGE LINEAGE} は、系譜の更新をコホートごとに順にたどる。
 * まず生徒の行（{@code fit.rows}）で運の精算を当てはめる（noise.ledger）。当てはめは学習の段と同じ {@link LuckSettlement#learn} で行い、
 * 報告の全部をコホートごとに out/{@value #LEDGER}/&lt;t&gt;.json に書く。帳簿の補正率を求める設定では、補正率も系譜と同じにコホートの順に
 * 渡す。最初のコホートには、run の系譜がその前のコホートで当てはめた補正率（{@link #calibrator}）を渡し、無ければ補正率を 1 にして理由を
 * 報告に書く。次に今のネットワークをアンカーにし（noise.tempo）、K′ と学習率の倍率を前のコホートの R² から決める。ステップ数は
 * {@code fit.steps} で決める。
 *
 * <p>始めのネットワークは、{@code --start} があれば、そのバージョンの重みにする（バージョンの形は学ぶ形と同じであること）。無ければゼロから
 * 学ぶ。{@code --shape} で深さを選べるアームを指定する場合は、{@code --depth} で深さも指定する。形を省くと run の network の形を使う。
 *
 * <p>{@code --checkpoints} の点ごとに、学習の途中のネットワークも out/{@value #CHECKPOINTS}/&lt;点&gt; にバージョンの形で書く。点は、
 * RAW と DISTILL では学んだエポック数（{@code fit.epochs} 以下）、LINEAGE では学んだコホートの数。最後まで学んだ点も書く（中身は
 * out/snapshot と同じ）。
 *
 * @param run 行を読む run のディレクトリ
 * @param cohorts 学ぶコホートの範囲（a..b）
 * @param out 書き出すディレクトリ
 * @param teacher 教師の作り方
 * @param teacherNetwork DISTILL が教える固定のネットワークのバージョンのディレクトリ（DISTILL だけが使い、DISTILL では必須）
 * @param shape 形のアーム（無ければ run の network の形）
 * @param depth バックボーンの層の数。深さを選べるアームでは必須。深さが固定のアームでは省略するか、その深さを指定する
 * @param start 始めのネットワークのバージョンのディレクトリ（無ければゼロから学ぶ）
 * @param maxRows 学ぶ行の数の上限（試しに学ぶときに使い、選んだ行の先頭から取る。無ければ全ての行）
 * @param appliedR2 前のコホートで教師に掛けた補正の R²。LINEAGE の最初のコホートの K′ を決めるのに使う（無ければ持ち越さない）
 * @param replicate アームの複製の番号（ネットワークの初期値と、行の並べ替えの乱数の種を変える）
 * @param checkpoints 途中のネットワークを書く点（昇順に並べ直す）
 */
@Named(value = "fit-cohorts", doc = "Refit a network on saved cohorts")
public record FitCohorts(
    @Key(doc = "Run directory to read the rows from", presence = Presence.REQUIRED) Path run,
    @Key(doc = "Range of cohorts to learn from (a..b)", presence = Presence.REQUIRED)
        String cohorts,
    @Key(doc = "Output directory", presence = Presence.REQUIRED) Path out,
    @Key(
            doc =
                "How to build the teacher (RAW: learn the raw Y for fit.epochs epochs; DISTILL:"
                    + " learn a fixed network's scores on every legal action for fit.epochs"
                    + " epochs; LINEAGE: replay the lineage updates cohort by cohort)",
            value = "RAW")
        Mode teacher,
    @Key(
            doc =
                "Version directory of the fixed network that DISTILL learns from (its m0 scores"
                    + " every legal action; required by DISTILL only)",
            presence = Presence.ABSENT)
        Path teacherNetwork,
    @Key(doc = "Shape arm (default: the run's network shape)", presence = Presence.ABSENT)
        ShapeArm shape,
    @Key(
            doc =
                "Backbone layer count of the shape arm (required for arms with selectable depth;"
                    + " optional for fixed-depth arms)",
            presence = Presence.ABSENT)
        @Range(min = PrismShape.MIN_DEPTH, max = PrismShape.MAX_DEPTH)
        Integer depth,
    @Key(
            doc = "Version directory of the starting network (default: learn from scratch)",
            presence = Presence.ABSENT)
        Path start,
    @Key(
            doc = "Cap on the rows to learn (for trial fits; takes the first selected rows)",
            presence = Presence.ABSENT)
        @Range(min = 1)
        Integer maxRows,
    @Key(
            doc =
                "R² of the teacher correction on the previous cohort; sets K′ of LINEAGE's first"
                    + " cohort (default: no carry-over)",
            presence = Presence.ABSENT)
        @Range(min = 0, max = 1)
        Double appliedR2,
    @Key(
            doc = "Replica number of the arm (changes the network init and the row shuffle seed)",
            value = "0")
        @Range(min = 0)
        int replicate,
    @Key(
            doc =
                "Point at which to also write the network part way (epochs for RAW and DISTILL,"
                    + " learned cohorts for LINEAGE; repeat for more points)",
            value = "[]")
        List<Double> checkpoints)
    implements PrismCommand {

  /** 教師の作り方。 */
  public enum Mode {
    /** 範囲の全ての行を、生の Y でアンカーなしに {@code fit.epochs} エポック学ぶ。 */
    RAW,
    /** 固定のネットワークの s を、範囲の全ての行の全ての手に {@code fit.epochs} エポック教える。 */
    DISTILL,
    /** 系譜の更新（運の精算、TEMPO のアンカー、K′、学習率の倍率）をコホートごとに順にたどる。 */
    LINEAGE
  }

  /** バージョンを書くディレクトリの名前。 */
  public static final String SNAPSHOT = "snapshot";

  /** 途中のネットワークを、点の値の名前（0.25・1・4 など）のディレクトリにバージョンの形で書くディレクトリの名前。 */
  public static final String CHECKPOINTS = "checkpoints";

  /** LINEAGE のアンカー（コホートを学ぶ前のネットワーク）を置くディレクトリの名前。終わったら消す。 */
  static final String ANCHOR = "anchor";

  /** LINEAGE が当てはめた帳簿の報告の全部を、コホートごとに書くディレクトリの名前。形は学習の段の ledger.json と同じ。 */
  public static final String LEDGER = "ledger";

  private static final Logger LOG = LoggerFactory.getLogger(FitCohorts.class);

  /** アームの乱数の種を導くときの座標（"v2ar"）。 */
  private static final long ARM = 0x76326172L;

  public FitCohorts {
    Span.of("cohorts", cohorts);
    if (shape == null && depth != null) {
      throw new InvalidSetting("shape", "--depth shapes an arm: give --shape too");
    }
    if (shape != null && shape.selectableDepth() && depth == null) {
      throw new InvalidSetting("depth", "the " + shape + " arm needs --depth");
    }
    if (depth != null) {
      try {
        shape.shape(depth);
      } catch (IllegalArgumentException e) {
        throw new InvalidSetting("depth", e.getMessage());
      }
    }
    if (teacher != Mode.LINEAGE && appliedR2 != null) {
      throw new InvalidSetting("appliedR2", "--applied-r2 applies to the LINEAGE teacher only");
    }
    if ((teacher == Mode.DISTILL) != (teacherNetwork != null)) {
      throw new InvalidSetting(
          "teacherNetwork", "--teacher-network is required by the DISTILL teacher and only by it");
    }
    checkpoints = checkpoints.stream().sorted().toList();
    int cohortCount = Span.of("cohorts", cohorts).size();
    for (int point = 0; point < checkpoints.size(); point++) {
      double value = checkpoints.get(point);
      if (!(value > 0) || point > 0 && value == checkpoints.get(point - 1)) {
        throw new InvalidSetting(
            "checkpoints", "points must be positive and distinct: " + checkpoints);
      }
      if (teacher == Mode.LINEAGE && (value != Math.rint(value) || value > cohortCount)) {
        throw new InvalidSetting(
            "checkpoints",
            "LINEAGE points count learned cohorts from 1 to " + cohortCount + ": " + value);
      }
    }
  }

  /** 学ぶコホートの範囲。 */
  public Span span() {
    return Span.of("cohorts", cohorts);
  }

  @Override
  public Outcome run(Context<PrismSettings> context) throws Exception {
    Span span = span();
    PrismSettings settings = settings(run, context.layers()).value();
    settings.runtime().apply();
    settings.diagnostics().apply();
    if (teacher != Mode.LINEAGE
        && !checkpoints.isEmpty()
        && checkpoints.getLast() > settings.fit().epochs()) {
      throw new InvalidSetting(
          "checkpoints",
          "point " + checkpoints.getLast() + " is past fit.epochs " + settings.fit().epochs());
    }
    PrismShape network = network(settings);
    NetworkDevices devices = settings.learner().networkDevices();
    try (CohortStore store = new CohortStore()) {
      for (int cohort = span.first(); cohort <= span.last(); cohort++) {
        store.addCohort(CohortWriter.directory(run, cohort));
      }
      try (Model model =
          Fit.blank(
              InputFormat.of(store.variant()),
              network,
              devices.primary(),
              seed(settings, span.last()))) {
        PrismNetwork fitted = (PrismNetwork) model.getBlock();
        if (start != null) {
          try (NDManager manager = NDManager.newBaseManager(devices.primary())) {
            PrismNetwork first = PrismNetwork.load(Snapshot.model(start), manager);
            if (first.shape().equals(network)) {
              LOG.info("fit-cohorts starts from {} ({})", start, network);
              fitted.mixIn(first, 1);
            } else {
              throw new IllegalArgumentException(
                  "--start "
                      + start
                      + " has the shape "
                      + first.shape()
                      + ", the fit learns "
                      + network);
            }
          }
        }
        Fitted result =
            switch (teacher) {
              case RAW -> raw(settings, store, span, model, network, devices);
              case DISTILL -> distill(settings, store, span, model, devices);
              case LINEAGE -> lineage(settings, store, span, model, devices);
            };
        Path snapshot = out.resolve(SNAPSHOT);
        write(
            snapshot, fitted, span.first(), span.last(), settings, result.plan(), result.result());
        LOG.info(
            "fit-cohorts {} teacher={} steps={} loss {} -> {} clipped={} {}s -> {}",
            span,
            teacher,
            result.result().steps(),
            result.result().firstLoss(),
            result.result().lastLoss(),
            result.result().clippedSteps(),
            String.format(Locale.ROOT, "%.1f", result.result().seconds()),
            snapshot);
        return Outcome.ok("fit-cohorts " + span + " -> " + snapshot);
      }
    }
  }

  /** 学習の計画と結果（LINEAGE では最後のコホートのもの）。 */
  private record Fitted(FitPlan plan, FitResult result) {}

  /** 範囲の全ての行を、生の Y でアンカーなしに {@code fit.epochs} エポック学ぶ。ステップ数は fit.maxSteps に依らない。 */
  private Fitted raw(
      PrismSettings settings,
      CohortStore store,
      Span span,
      Model model,
      PrismShape network,
      NetworkDevices devices) {
    FittingSettings fitting = settings.fit();
    int[] rows = limit(store.select(span.first(), span.last(), Selection.LABELS_AND_ROOTS));
    if (rows.length == 0) {
      throw new IllegalStateException("No training rows in cohorts " + span + " of " + run);
    }
    int steps = epochSteps(fitting.epochs(), rows.length, fitting.batch());
    FitPlan plan =
        new FitPlan(
            fitting.fit(steps, 1),
            network,
            fitting.auxiliary(),
            FitPlan.TOKEN_BUDGET,
            seed(settings, span.last()));
    LOG.info(
        "fit-cohorts {} raw rows={} steps={} shape={} auxiliary={} devices={}",
        span,
        rows.length,
        steps,
        network,
        plan.auxiliary(),
        devices.devices());
    FitResult result =
        Fit.run(
            store,
            rows,
            model,
            plan,
            Teacher.RAW.withAgariOrder(fitting.agariOrder()),
            devices,
            settings.learner().decodeThreads(),
            epochCheckpoints((PrismNetwork) model.getBlock(), span, settings, plan, rows.length));
    return new Fitted(plan, result);
  }

  /**
   * 固定のネットワークの s を、範囲の全ての行の全ての手に {@code fit.epochs} エポック教える。コホートごとの帳簿の補正と K′ は、
   * そのコホートを学んだ反復が教師に掛けたものを run の報告から作り直し、行はその反復の設定の {@code fit.rows} で選ぶ。教師の s は、
   * 選んだ全ての行について学習の前に 1 度だけ求める。
   *
   * @throws IOException 報告か行か教師のネットワークを読めないとき、またはコホートを学んだ反復の教師を作り直せないとき
   */
  private Fitted distill(
      PrismSettings settings, CohortStore store, Span span, Model model, NetworkDevices devices)
      throws IOException {
    FittingSettings fitting = settings.fit();
    int threads = settings.learner().decodeThreads();
    RunDirectory directory = new RunDirectory(run);
    var iterations =
        Consolidate.lines(directory.report(RunDirectory.ITERATIONS), span.first(), span.last());
    var ledgers =
        Consolidate.lines(directory.report(LearnReport.LEDGER_LINES), span.first(), span.last());
    List<SettingsRow> settingsRows = new SettingsRows(directory).read();
    Teacher.Cohort[] taught = new Teacher.Cohort[span.size()];
    int[][] selected = new int[span.size()][];
    for (int t = span.first(); t <= span.last(); t++) {
      Consolidate.Pass pass = Consolidate.Pass.of(t, iterations.get(t), settingsRows);
      LedgerCorrection correction = Consolidate.correction(pass, ledgers.get(t), settings);
      taught[t - span.first()] = new Teacher.Cohort(correction, 1 - pass.gain());
      selected[t - span.first()] = store.select(t, t, pass.learned().fit().rows());
      LOG.info(
          String.format(
              Locale.ROOT,
              "fit-cohorts t=%d distill rows=%d gain=%.6f correction=%s",
              t,
              selected[t - span.first()].length,
              pass.gain(),
              correction == null ? "RAW" : correction.getClass().getSimpleName()));
    }
    int[] all = new int[Arrays.stream(selected).mapToInt(part -> part.length).sum()];
    int at = 0;
    for (int[] part : selected) {
      System.arraycopy(part, 0, all, at, part.length);
      at += part.length;
    }
    int[] rows = limit(all);
    if (rows.length == 0) {
      throw new IllegalStateException("No training rows in cohorts " + span + " of " + run);
    }
    AnchorScores scores =
        AnchorScores.compute(
            store,
            rows,
            Snapshot.model(teacherNetwork),
            span.last() + 1,
            settings.inference().kernels(),
            devices,
            threads);
    int steps = epochSteps(fitting.epochs(), rows.length, fitting.batch());
    PrismNetwork network = (PrismNetwork) model.getBlock();
    FitPlan plan =
        new FitPlan(
            fitting.fit(steps, 1),
            network.shape(),
            fitting.auxiliary(),
            FitPlan.TOKEN_BUDGET,
            seed(settings, span.last()));
    LOG.info(
        "fit-cohorts {} distill rows={} steps={} teacher={} shape={} devices={}",
        span,
        rows.length,
        steps,
        teacherNetwork,
        network.shape(),
        devices.devices());
    FitResult result =
        Fit.run(
            store,
            rows,
            model,
            plan,
            Teacher.distill(
                scores, id -> taught[store.cohort(id) - span.first()], fitting.agariOrder()),
            devices,
            threads,
            epochCheckpoints(network, span, settings, plan, rows.length));
    return new Fitted(plan, result);
  }

  /** 行を {@code epochs} エポック学ぶステップ数（1 以上）。 */
  private static int epochSteps(double epochs, int rows, int batch) {
    return (int) Math.max(1, (long) Math.ceil(epochs * rows / batch));
  }

  /** 途中のネットワークを書く点（エポック数）を、ステップ数にする。ステップ数は全体のステップ数と同じ式で決める。 */
  private Fit.Checkpoints epochCheckpoints(
      PrismNetwork network, Span span, PrismSettings settings, FitPlan plan, int rows) {
    int[] steps =
        checkpoints.stream()
            .mapToInt(epochs -> epochSteps(epochs, rows, settings.fit().batch()))
            .toArray();
    return new Fit.Checkpoints(
        steps,
        (point, result) ->
            write(checkpoint(point), network, span.first(), span.last(), settings, plan, result));
  }

  /** 点 {@code point}（{@link #checkpoints} の添字）のネットワークを書くディレクトリ。 */
  private Path checkpoint(int point) {
    return out.resolve(CHECKPOINTS)
        .resolve(BigDecimal.valueOf(checkpoints.get(point)).stripTrailingZeros().toPlainString());
  }

  /** 学んだネットワークをバージョンの形で書く。バージョン番号は学んだ最後のコホートの番号 + 1。 */
  private void write(
      Path directory,
      PrismNetwork network,
      int first,
      int last,
      PrismSettings settings,
      FitPlan plan,
      FitResult result)
      throws IOException {
    Snapshot.write(
        directory,
        network,
        settings.reward(),
        PolicyParams.of(last + 1, settings.fit().agariOrder()),
        new Snapshot.FitRecord(run.toString(), first, last, replicate, plan, result));
  }

  /** 系譜の更新をコホートごとに順にたどる。アンカーは各コホートを学ぶ前のネットワークで、out/{@value #ANCHOR} に置き、終わったら消す。 */
  private Fitted lineage(
      PrismSettings settings, CohortStore store, Span span, Model model, NetworkDevices devices)
      throws IOException {
    PrismNetwork network = (PrismNetwork) model.getBlock();
    FittingSettings fitting = settings.fit();
    LuckSettlement luck = LuckSettlement.of(settings.noise(), settings.run().variant());
    TempoSettings tempo = settings.noise().tempo();
    int threads = settings.learner().decodeThreads();
    var sourceSettings = new SettingsRows(new RunDirectory(run)).read().reversed();
    Path anchorDirectory = out.resolve(ANCHOR);
    double r2 = appliedR2 == null ? 0 : appliedR2;
    var history = history(run, span.first() - 1, settings.run().variant());
    Fitted last = null;
    try {
      for (int t = span.first(); t <= span.last(); t++) {
        int[] rows = limit(store.select(t, t, fitting.rows()));
        LedgerOutcome ledger = LedgerOutcome.NONE;
        if (rows.length > 0) {
          try (ExecutorService readers = Executors.newFixedThreadPool(threads)) {
            ledger =
                luck.settleWithHistory(
                        t,
                        null,
                        store.iterate(rows, fitting.batch(), readers, threads),
                        rows.length,
                        history)
                    .calibrate(threads);
          }
        }
        double gain = tempo.gain(t, r2);
        double lrScale = tempo.learningRateScale(t, r2);
        AnchorScores anchor = null;
        if (tempo.anchored() && rows.length > 0) {
          DurableFiles.delete(anchorDirectory);
          network.save(anchorDirectory, settings.reward());
          anchor =
              AnchorScores.compute(
                  store,
                  rows,
                  anchorDirectory,
                  t,
                  settings.inference().kernels(),
                  devices,
                  threads);
          anchor.requireVersion(t);
        }
        ledger = Teacher.auditWins(luck, ledger, store, rows, anchor);
        history = new LuckSettlement.History(ledger.next(), luck.meaning(), ledger.rootNext());
        if (history.roots() != null) history.roots().write(out.resolve(LEDGER));
        if (ledger.report() != null) {
          int cohort = t;
          var source =
              sourceSettings.stream()
                  .filter(row -> row.from() <= cohort)
                  .findFirst()
                  .orElseThrow(() -> new IOException("Missing settings for cohort " + cohort));
          var recording =
              LedgerRecording.of(
                  Settings.section(NoiseSettings.class, "noise", List.of(source.layer()))
                      .value()
                      .ledger());
          DurableFiles.write(
              out.resolve(LEDGER).resolve(String.format(Locale.ROOT, "%05d.json", t)),
              ledger.full(recording));
        }
        FitPlan plan =
            new FitPlan(
                fitting.fit(fitting.steps(rows.length), lrScale),
                network.shape(),
                fitting.auxiliary(),
                FitPlan.TOKEN_BUDGET,
                CrnSeeds.derive(settings.run().seed(), CrnSeeds.Domain.LEARN, t, ARM, replicate));
        FitResult result =
            plan.learner().steps() == 0
                ? FitResult.empty(rows.length)
                : Fit.run(
                    store,
                    rows,
                    model,
                    plan,
                    new Teacher(
                        ledger.correction(),
                        anchor,
                        anchor == null ? 0 : 1 - gain,
                        (float) gain,
                        null,
                        fitting.agariOrder()),
                    devices,
                    threads);
        LOG.info(
            String.format(
                Locale.ROOT,
                "fit-cohorts t=%d lineage rows=%d steps=%d gain=%.4f lrScale=%.4f r2=%.4f loss %s"
                    + " -> %s %.1fs",
                t,
                rows.length,
                result.steps(),
                gain,
                lrScale,
                r2,
                result.firstLoss(),
                result.lastLoss(),
                result.seconds()));
        r2 = ledger.appliedR2();
        last = new Fitted(plan, result);
        int point = checkpoints.indexOf((double) (t - span.first() + 1));
        if (point >= 0) {
          write(checkpoint(point), network, span.first(), t, settings, plan, result);
        }
      }
    } finally {
      if (Files.exists(anchorDirectory)) {
        Snapshot.deleteTree(anchorDirectory);
      }
    }
    return last;
  }

  /** 直前のコホートの報告から、再学習の最初の教師に必要な係数と補正率を読む。 */
  static LuckSettlement.History history(Path run, int cohort, Variant variant) throws IOException {
    var directory = new RunDirectory(run);

    Path file = directory.report(LearnReport.LEDGER_LINES);
    if (cohort > 0 && Files.exists(file)) {
      try (var lines = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
        for (String line; (line = lines.readLine()) != null; ) {
          if (line.isBlank()) continue;
          JsonObject report = JsonParser.parseString(line).getAsJsonObject();
          if (report.get("iteration").getAsInt() != cohort) continue;
          JsonObject calibration = report.getAsJsonObject("calibration");
          JsonObject next = calibration == null ? null : calibration.getAsJsonObject("next");
          LedgerCalibrator scale =
              next == null || !next.has("calibrator")
                  ? null
                  : RecordFile.read(
                          LedgerCalibrator.class,
                          next.get("calibrator").toString(),
                          file + " t" + cohort)
                      .value();
          return LuckSettlement.History.read(
              scale,
              scale == null ? null : meaning(run, cohort, variant),
              directory.reports(),
              cohort,
              report.has("roots") ? cohort : null);
        }
      }
    }

    return new LuckSettlement.History(null, null, null);
  }

  /**
   * run の系譜がコホート {@code cohort} を学んだ設定の行（そのコホートから効く最後の行）の、帳簿の意味（{@link
   * LuckSettlement#meaning}）。
   *
   * @throws IOException 設定の行を読めないか、そのコホートから効く行が無いとき
   */
  private static LedgerMeaning meaning(Path run, int cohort, Variant variant) throws IOException {
    SettingsRow row =
        new SettingsRows(new RunDirectory(run))
            .read().reversed().stream()
                .filter(candidate -> candidate.from() <= cohort)
                .findFirst()
                .orElseThrow(() -> new IOException("Missing settings for cohort " + cohort));
    NoiseSettings noise =
        Settings.section(NoiseSettings.class, "noise", List.of(row.layer())).value();
    return LuckSettlement.of(noise, variant).meaning();
  }

  /** 始めのネットワークの形。アームがあればアームの形、無ければ run の network の形。 */
  private PrismShape network(PrismSettings settings) {
    return shape == null
        ? settings.network().shape()
        : depth == null ? shape.shape() : shape.shape(depth);
  }

  /** 行を上限の数で切ったもの（上限が無ければそのまま）。 */
  private int[] limit(int[] rows) {
    return maxRows != null && rows.length > maxRows ? Arrays.copyOf(rows, maxRows) : rows;
  }

  /** ネットワークの初期値と、RAW の行の並べ替えに使う乱数の種。 */
  private long seed(PrismSettings settings, int lastCohort) {
    return CrnSeeds.derive(
        settings.run().seed(), CrnSeeds.Domain.LEARN, lastCohort, ARM, replicate);
  }

  /**
   * run の最新の設定の行に、呼び出しの層（{@code --set} など）を重ねた設定を返す。
   *
   * @throws SettingsException 層が、学習から効くキーのほかを変えているとき
   */
  static Settings<PrismSettings> settings(Path run, List<Layer> layers) throws IOException {
    SettingsRow last = new SettingsRows(new RunDirectory(run)).latest();
    Settings<PrismSettings> recorded = last.bind(PrismSettings.class);
    if (layers.isEmpty()) {
      return recorded;
    }
    List<Layer> stacked = new ArrayList<>();
    stacked.add(last.layer());
    stacked.addAll(layers);
    Settings<PrismSettings> settings = Settings.bind(PrismSettings.class, stacked);
    List<String> refused = new ArrayList<>();
    for (Difference difference : settings.since(recorded)) {
      if (difference.change() != Change.FIT) {
        refused.add(
            "Setting "
                + difference.key()
                + " cannot change in fit-cohorts: it is a "
                + difference.change()
                + " key");
      }
    }
    if (!refused.isEmpty()) {
      throw new SettingsException(refused);
    }
    return settings;
  }
}
