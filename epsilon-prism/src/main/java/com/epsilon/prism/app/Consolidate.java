package com.epsilon.prism.app;

import ai.djl.Model;
import com.epsilon.agent.app.Context;
import com.epsilon.agent.app.Exit;
import com.epsilon.agent.app.Named;
import com.epsilon.agent.app.Outcome;
import com.epsilon.agent.app.Reads;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.IterationFile;
import com.epsilon.agent.run.RunDirectory;
import com.epsilon.agent.run.SettingsRow;
import com.epsilon.agent.run.SettingsRows;
import com.epsilon.agent.run.TrainLock;
import com.epsilon.agent.runtime.NetworkDevices;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.agent.settings.RecordFile;
import com.epsilon.prism.core.CrnSeeds;
import com.epsilon.prism.learn.AnchorScores;
import com.epsilon.prism.learn.CohortStore;
import com.epsilon.prism.learn.Fit;
import com.epsilon.prism.learn.FitPlan;
import com.epsilon.prism.learn.FitResult;
import com.epsilon.prism.learn.Teacher;
import com.epsilon.prism.luck.LedgerCorrection;
import com.epsilon.prism.luck.LedgerReport;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.noise.LedgerSettings;
import com.epsilon.prism.noise.TempoLrMode;
import com.epsilon.prism.run.Consolidated;
import com.epsilon.prism.run.LearnReport;
import com.epsilon.prism.run.PrismState;
import com.epsilon.prism.run.PrismStep;
import com.epsilon.prism.run.Snapshot;
import com.epsilon.prism.settings.ConsolidateSettings;
import com.epsilon.prism.settings.FittingSettings;
import com.epsilon.prism.settings.PrismSettings;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.BooleanSupplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 反復の境目のまとめ直し（{@link ConsolidateSettings}）。run の次の反復がまとめ直したネットワークから始める決まりのとき（{@link
 * Consolidated#due}）、そのバージョンの学習中のネットワークから始めて、直近の {@code window} 個のコホートを古い順に 1 つずつたどり直し、
 * 結果を {@link Consolidated#directory} に置く。決まりでないときと、もう置いてあるときは何もしない。
 *
 * <p>コホート 1 つのたどり方は、そのコホートを学んだ反復と同じにする。
 *
 * <ul>
 *   <li>生徒の行は、その反復の設定の {@code fit.rows} で選ぶ。
 *   <li>帳簿の補正は、その反復が教師に掛けたものを、reports の {@value LearnReport#LEDGER_LINES} の報告から作り直す（判断のクラスの係数、
 *       共通の補正率、根の係数）。報告が無いか、掛けた補正を作り直せないときは、生の Y やほかの補正に替えずに止まる。
 *   <li>K′ は、その反復の学習の段の報告にある値。教師は (1 − K′)·s + K′·Ỹ で、s はそのコホートを学ぶ直前のネットワークの出力。
 *   <li>学習器は次に始まる反復の設定の {@code fit} で、コホートごとに作り直し、1 周する。
 * </ul>
 *
 * <p>違うのは学習率の倍率だけ。ピークには {@link ConsolidateSettings.On#peakScale} の倍率を掛ける。下限にも同じ倍率を掛けるが、最後の
 * コホートの下限だけは、そのコホートを学んだ反復の倍率まで下げる（ピークの倍率のほうが小さければ、ピークの倍率のまま）。行を並べ替える
 * 乱数の種は derive(seed, LEARN, コホート, {@value #SALT}, バージョン)。
 *
 * <p>コホートを 1 つ終えるたびに、ネットワークと進み具合を書きかけのディレクトリに残す。{@code --max-seconds} を過ぎるか、次のコホートが
 * 収まらないか、停止の要求を受けると、コホートの境目で {@link Exit#STOPPED} で終わり、もう一度呼ぶと続きから回る。どこで区切っても結果は
 * 同じになる。回っている間は学習のロックを持つ。
 *
 * @param run run のディレクトリ
 * @param maxSeconds この呼び出しで使う秒数の上限（無ければ最後まで回す。コホートは 1 つは必ず回す）
 * @param check 待っているまとめ直しがあるかだけを答える
 */
@Named(
    value = "consolidate",
    doc = "Retrace the kept cohorts before the next iteration when a consolidation is due",
    reads = Reads.RUN)
public record Consolidate(
    @Key(doc = "Run directory", presence = Presence.REQUIRED) Path run,
    @Key(
            doc =
                "Seconds this call may use; it stops at a cohort boundary (exit 3) when the next"
                    + " cohort would not fit, and the next call continues",
            presence = Presence.ABSENT)
        @Range(min = 1)
        Integer maxSeconds,
    @Key(
            doc = "Only report whether a consolidation is pending (exit 4 when one is)",
            value = "false")
        boolean check)
    implements PrismCommand {

  /** 書きかけのディレクトリに置く、進み具合のファイル（{@link Report}）。 */
  static final String PROGRESS = "progress.json";

  /** 書きかけのディレクトリに置く、コホートを終えた後のネットワークを並べるディレクトリ。 */
  static final String NETWORKS = "networks";

  /** 書きかけのディレクトリに置く、アンカー（コホートを学ぶ直前のネットワーク）のディレクトリ。 */
  static final String ANCHOR = "anchor";

  /** 行を並べ替える乱数の種を導くときの座標（"cons"）。 */
  static final long SALT = 0x636f6e73L;

  private static final Logger LOG = LoggerFactory.getLogger(Consolidate.class);

  /**
   * 待っているまとめ直し。
   *
   * @param version まとめ直すバージョン（次に回す反復の番号）
   * @param plan まとめ直しの設定
   * @param settings そのバージョンから始める反復の設定
   * @param machine 最新の設定の行の設定（デバイス・スレッド・推論のバックエンドに使う）
   */
  record Pending(
      int version, ConsolidateSettings.On plan, PrismSettings settings, PrismSettings machine) {

    /** たどり直す最初のコホート。 */
    int first() {
      return version - plan.window();
    }

    /** たどり直す最後のコホート。 */
    int last() {
      return version - 1;
    }
  }

  /**
   * たどり直すコホートと、それを学んだ反復の記録。
   *
   * @param cohort コホートの番号
   * @param settingsRow そのコホートを学んだ反復の設定の行
   * @param learned その行の設定
   * @param gain その反復の教師のゲイン K′
   * @param tempoScale その反復の学習率の倍率
   */
  record Pass(int cohort, int settingsRow, PrismSettings learned, double gain, double tempoScale) {

    /**
     * 反復の報告の行から作る。
     *
     * @throws IOException 行が無いとき
     * @throws IllegalStateException その反復が TEMPO で学んでいないとき
     */
    static Pass of(int cohort, JsonObject iteration, List<SettingsRow> rows) throws IOException {
      if (iteration == null) {
        throw new IOException("No iteration report of cohort " + cohort);
      }
      int row = iteration.get("settingsRow").getAsInt();
      PrismSettings learned = rows.get(row - 1).bind(PrismSettings.class).value();
      if (!learned.noise().tempo().anchored()) {
        throw new IllegalStateException(
            "Cohort " + cohort + " was not learned with TEMPO, so it cannot be retraced");
      }
      JsonObject tempo =
          iteration
              .getAsJsonObject("steps")
              .getAsJsonObject(PrismStep.LEARN.name())
              .getAsJsonObject("tempo");
      return new Pass(
          cohort,
          row,
          learned,
          tempo.get("gain").getAsDouble(),
          tempo.get("lrScale").getAsDouble());
    }
  }

  /**
   * たどり直したコホート 1 つの記録。
   *
   * @param cohort コホートの番号
   * @param settingsRow そのコホートを学んだ反復の設定の行
   * @param gain 教師のゲイン K′
   * @param lrPeak 学習率のピーク
   * @param lrFloor 学習率の下限
   * @param teacher 教師に掛けた補正の腕
   * @param fit 学習の結果
   * @param seconds アンカーの計算から学習の終わりまでの時間（秒）
   */
  public record Retraced(
      int cohort,
      int settingsRow,
      double gain,
      double lrPeak,
      double lrFloor,
      LedgerReport.Arm teacher,
      LearnReport.Fit fit,
      double seconds) {}

  /**
   * まとめ直しの記録。書きかけの間は進み具合で、終えたコホートだけを持つ。
   *
   * @param version まとめ直したバージョン
   * @param first たどり直した最初のコホート
   * @param last たどり直した最後のコホート
   * @param lrMode 学習率の倍率の決め方
   * @param lrScale その倍率にさらに掛けた倍率（この値を持たない記録は 1）
   * @param cohorts たどり直したコホート（たどった順）
   */
  public record Report(
      int version,
      int first,
      int last,
      TempoLrMode lrMode,
      @Key(doc = "lrMode の倍率にさらに掛けた倍率", value = "1.0") double lrScale,
      List<Retraced> cohorts) {

    public Report {
      cohorts = List.copyOf(cohorts);
    }
  }

  @Override
  public Outcome run(Context<PrismSettings> context) throws Exception {
    RunDirectory directory = new RunDirectory(run);
    if (check) {
      Pending pending = pending(directory);
      return pending == null
          ? Outcome.ok("no consolidation is pending")
          : new Outcome(
              Exit.PROBLEMS,
              String.format(
                  Locale.ROOT,
                  "version %d awaits the consolidation of cohorts %d..%d",
                  pending.version(),
                  pending.first(),
                  pending.last()));
    }
    BooleanSupplier stop = context.signals()::requested;
    try (TrainLock lock = TrainLock.hold(directory.trainLock())) {
      Pending pending = pending(directory);
      return pending == null
          ? Outcome.ok("no consolidation is pending")
          : consolidate(directory, pending, stop);
    }
  }

  /**
   * run の次の反復の前に行うまとめ直しを返す。その反復をもう固定していれば固定した設定の行、まだなら最新の行で決める。
   *
   * @return 待っているまとめ直し。決まりでないときと、もう置いてあるときは null
   */
  static Pending pending(RunDirectory directory) throws IOException {
    if (!Files.exists(directory.state())) {
      return null;
    }
    PrismState state = RecordFile.read(PrismState.class, directory.state()).value();
    int version = state.next();
    SettingsRows rows = new SettingsRows(directory);
    SettingsRow latest = rows.latest();
    Path fixed = directory.iterationFile(version);
    SettingsRow row =
        Files.exists(fixed)
            ? rows.row(RecordFile.read(IterationFile.class, fixed).value().settingsRow())
            : latest;
    PrismSettings settings = row.bind(PrismSettings.class).value();
    if (!Consolidated.due(settings, version, state.start())
        || Files.isDirectory(Consolidated.directory(directory, version))) {
      return null;
    }
    return new Pending(
        version,
        (ConsolidateSettings.On) settings.fit().consolidate(),
        settings,
        latest.bind(PrismSettings.class).value());
  }

  /**
   * 待っているまとめ直しを、書きかけの続きから回す。
   *
   * @param stop 停止の要求が来たかを返す（コホートの境目で見る）
   */
  Outcome consolidate(RunDirectory directory, Pending pending, BooleanSupplier stop)
      throws IOException {
    long started = System.nanoTime();
    int version = pending.version(), first = pending.first(), last = pending.last();
    PrismSettings settings = pending.settings();
    PrismSettings machine = pending.machine();
    machine.runtime().apply();
    machine.diagnostics().apply();
    Map<Integer, JsonObject> iterations =
        lines(directory.report(RunDirectory.ITERATIONS), first, last);
    Map<Integer, JsonObject> ledgers =
        lines(directory.report(LearnReport.LEDGER_LINES), first, last);
    List<SettingsRow> rows = new SettingsRows(directory).read();
    Path part = Consolidated.part(directory, version);
    Path progress = part.resolve(PROGRESS);
    Report fresh =
        new Report(
            version, first, last, pending.plan().lrMode(), pending.plan().lrScale(), List.of());
    List<Retraced> done = new ArrayList<>();
    if (Files.exists(progress)) {
      Report kept = RecordFile.read(Report.class, progress).value();
      if (!new Report(
              kept.version(), kept.first(), kept.last(), kept.lrMode(), kept.lrScale(), List.of())
          .equals(fresh)) {
        throw new IllegalStateException(
            "The unfinished consolidation in "
                + part
                + " was started with other settings: delete it to start over");
      }
      done.addAll(kept.cohorts());
    } else {
      DurableFiles.delete(part);
      DurableFiles.createDirectories(part);
    }
    NetworkDevices devices = machine.learner().networkDevices();
    Path current =
        done.isEmpty()
            ? Snapshot.net(directory.snapshot(version), settings.memory().learnFrom())
            : network(part, first + done.size() - 1);
    double tempoFloor = Pass.of(last, iterations.get(last), rows).tempoScale();
    double longest = 0;
    try (Model model = Fit.load(current, devices.primary())) {
      PrismNetwork network = (PrismNetwork) model.getBlock();
      for (int cohort = first + done.size(); cohort <= last; cohort++) {
        double elapsed = (System.nanoTime() - started) / 1e9;
        if (longest > 0
            && (stop.getAsBoolean() || maxSeconds != null && elapsed + longest > maxSeconds)) {
          return new Outcome(
              Exit.STOPPED,
              String.format(
                  Locale.ROOT,
                  "version %d: retraced cohorts %d..%d of %d..%d, call again to continue",
                  version,
                  first,
                  cohort - 1,
                  first,
                  last));
        }
        Pass pass = Pass.of(cohort, iterations.get(cohort), rows);
        double peak = pending.plan().peakScale(pass.tempoScale());
        Retraced retraced =
            retrace(
                directory,
                settings,
                machine,
                pass,
                correction(pass, ledgers.get(cohort), settings),
                model,
                part.resolve(ANCHOR),
                version,
                peak,
                cohort == last ? Math.min(peak, tempoFloor) : peak,
                CrnSeeds.derive(
                    settings.run().seed(), CrnSeeds.Domain.LEARN, cohort, SALT, version));
        done.add(retraced);
        Path saved = network(part, cohort);
        DurableFiles.delete(saved);
        network.save(saved, settings.reward());
        DurableFiles.syncTree(saved);
        DurableFiles.write(
            progress,
            new Report(
                version, first, last, pending.plan().lrMode(), pending.plan().lrScale(), done));
        if (cohort > first) {
          DurableFiles.delete(network(part, cohort - 1));
        }
        longest = Math.max(longest, retraced.seconds());
      }
      Path student = part.resolve(Consolidated.STUDENT);
      DurableFiles.delete(student);
      network.save(student, settings.reward());
    }
    DurableFiles.write(
        part.resolve(Consolidated.REPORT),
        new Report(version, first, last, pending.plan().lrMode(), pending.plan().lrScale(), done));
    DurableFiles.delete(part.resolve(NETWORKS));
    DurableFiles.delete(part.resolve(ANCHOR));
    DurableFiles.delete(progress);
    Path target = Consolidated.directory(directory, version);
    DurableFiles.seal(part, target);
    return Outcome.ok(
        String.format(
            Locale.ROOT,
            "consolidated version %d on cohorts %d..%d -> %s",
            version,
            first,
            last,
            target));
  }

  /**
   * コホート 1 つを、モデルのネットワークをアンカーにしてたどり直す。重みはモデルのネットワークに残る。
   *
   * @param settings 学習器の設定を読む、次に始まる反復の設定
   * @param machine デバイス・スレッド・推論のバックエンドを読む設定
   * @param correction そのコホートの教師に掛ける補正（補正しなければ null）
   * @param anchorDirectory アンカーを置くディレクトリ（中身は置き換える）
   * @param version アンカーに付けるバージョンの番号
   * @param peakScale 学習率のピークに掛ける倍率
   * @param floorScale 学習率の下限に掛ける倍率
   * @param seed 行を並べ替える乱数の種
   */
  static Retraced retrace(
      RunDirectory directory,
      PrismSettings settings,
      PrismSettings machine,
      Pass pass,
      LedgerCorrection correction,
      Model model,
      Path anchorDirectory,
      int version,
      double peakScale,
      double floorScale,
      long seed)
      throws IOException {
    long began = System.nanoTime();
    PrismNetwork network = (PrismNetwork) model.getBlock();
    FittingSettings fitting = settings.fit();
    NetworkDevices devices = machine.learner().networkDevices();
    int threads = machine.learner().decodeThreads();
    try (CohortStore store = new CohortStore()) {
      store.addCohort(directory.rows(pass.cohort()));
      int[] rows = store.select(pass.cohort(), pass.cohort(), pass.learned().fit().rows());
      FitPlan plan =
          new FitPlan(
              fitting.fit(fitting.steps(rows.length), peakScale, floorScale),
              network.shape(),
              fitting.auxiliary(),
              FitPlan.TOKEN_BUDGET,
              seed);
      FitResult result = FitResult.empty(rows.length);
      if (plan.learner().steps() > 0) {
        DurableFiles.delete(anchorDirectory);
        network.save(anchorDirectory, settings.reward());
        AnchorScores anchor =
            AnchorScores.compute(
                store,
                rows,
                anchorDirectory,
                version,
                machine.inference().kernels(),
                devices,
                threads);
        result =
            Fit.run(
                store,
                rows,
                model,
                plan,
                new Teacher(
                    correction,
                    anchor,
                    1 - pass.gain(),
                    (float) pass.gain(),
                    null,
                    fitting.agariOrder()),
                devices,
                threads);
      }
      Retraced retraced =
          new Retraced(
              pass.cohort(),
              pass.settingsRow(),
              pass.gain(),
              plan.learner().lrPeak(),
              plan.learner().lrFloor(),
              arm(correction),
              LearnReport.Fit.of(result),
              (System.nanoTime() - began) / 1e9);
      LOG.info(
          String.format(
              Locale.ROOT,
              "consolidate v=%d cohort=%d rows=%d steps=%d gain=%.4f lr %.3e -> %.3e teacher=%s"
                  + " loss %s -> %s %.1fs",
              version,
              pass.cohort(),
              rows.length,
              result.steps(),
              pass.gain(),
              retraced.lrPeak(),
              retraced.lrFloor(),
              retraced.teacher(),
              result.firstLoss(),
              result.lastLoss(),
              retraced.seconds()));
      return retraced;
    }
  }

  /**
   * コホートを学んだ反復が教師に掛けた補正を、その反復の帳簿の報告から作り直す。
   *
   * @param ledger reports の {@value LearnReport#LEDGER_LINES} の、その反復の行（無ければ null）
   * @param settings ルールを読む設定
   * @return 教師に掛けた補正。その反復が補正しなかったときは null
   * @throws IOException 帳簿を当てはめた反復の報告が無いか、掛けた補正を報告から作り直せないとき
   */
  static LedgerCorrection correction(Pass pass, JsonObject ledger, PrismSettings settings)
      throws IOException {
    LedgerSettings learned = pass.learned().noise().ledger();
    if (!(learned instanceof LedgerSettings.Fitting)) {
      return null;
    }
    if (ledger == null) {
      throw new IOException(
          "No ledger report of cohort "
              + pass.cohort()
              + " in "
              + LearnReport.LEDGER_LINES
              + ": its teacher cannot be restored");
    }
    JsonObject report = ledger.deepCopy();
    report.remove("iteration");
    LedgerReport.Full full =
        RecordFile.read(
                LedgerReport.Full.class,
                report.toString(),
                LearnReport.LEDGER_LINES + " t" + pass.cohort())
            .value();
    if (!learned.corrects() || full.rows() == 0) {
      return null;
    }
    if (full.recording() == null) {
      throw new IOException(
          "The ledger report of cohort " + pass.cohort() + " does not record its ledger columns");
    }
    return LedgerCorrection.restore(full, full.recording(), settings.run().variant(), null);
  }

  /** 補正の腕。 */
  private static LedgerReport.Arm arm(LedgerCorrection correction) {
    return switch (correction) {
      case null -> LedgerReport.Arm.RAW;
      case LedgerCorrection.ByRoot root -> LedgerReport.Arm.ROOT;
      case LedgerCorrection.ByClass classes ->
          classes.scale() == null ? LedgerReport.Arm.CLASS : LedgerReport.Arm.COMMON_SCALE;
    };
  }

  /** コホートを終えた後のネットワークのディレクトリ。 */
  private static Path network(Path part, int cohort) {
    return part.resolve(NETWORKS).resolve(String.format(Locale.ROOT, "%05d", cohort));
  }

  /** 反復ごとに 1 行の報告のファイルから、反復が範囲に入る行を読む（同じ反復の行が複数あれば後の行）。ファイルが無ければ空。 */
  static Map<Integer, JsonObject> lines(Path file, int first, int last) throws IOException {
    Map<Integer, JsonObject> found = new HashMap<>();
    if (!Files.exists(file)) {
      return found;
    }
    try (var reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
      for (String line; (line = reader.readLine()) != null; ) {
        if (line.isBlank()) continue;
        JsonObject parsed = JsonParser.parseString(line).getAsJsonObject();
        int iteration = parsed.get("iteration").getAsInt();
        if (iteration >= first && iteration <= last) {
          found.put(iteration, parsed);
        }
      }
    }
    return found;
  }
}
