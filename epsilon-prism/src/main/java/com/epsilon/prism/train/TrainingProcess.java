package com.epsilon.prism.train;

import ai.djl.Device;
import com.epsilon.agent.run.SettingsRows;
import com.epsilon.agent.run.TrainLock;
import com.epsilon.prism.train.collect.Collector;
import com.epsilon.prism.train.run.TrainingRun;
import com.epsilon.prism.train.run.Worker;
import java.nio.file.Path;
import java.util.List;
import java.util.function.BooleanSupplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** 起動役が起こす子のプロセスの入り口。見える GPU は、その役目に割り当てた 1 台だけ。 */
public final class TrainingProcess {

  private static final Logger log = LoggerFactory.getLogger(TrainingProcess.class);
  private static final String TRAINER = "trainer";
  private static final String COLLECTOR = "collector";

  /** 半荘の記録の 1 ファイルにまとめる数の上限。 */
  private static final int GAMES = 2048;

  private TrainingProcess() {}

  /**
   * 更新をするプロセスの引数。
   *
   * @param row 起動役が読んだ設定の行の番号
   */
  static List<String> trainer(TrainingRun run, int row) {
    return List.of(run.directory().root().toString(), Integer.toString(row), TRAINER);
  }

  /**
   * 自己対戦をするプロセスの引数。
   *
   * @param index 使う GPU の、設定の中の順の番号
   */
  static List<String> collector(TrainingRun run, int row, int index) {
    return List.of(
        run.directory().root().toString(),
        Integer.toString(row),
        COLLECTOR,
        Integer.toString(index));
  }

  /** 引数は {@link #trainer} か {@link #collector} の並び。 */
  public static void main(String[] args) {
    Worker.run(log, stopping -> run(args, stopping));
  }

  private static void run(String[] args, BooleanSupplier stopping) throws Exception {
    var run = new TrainingRun(Path.of(args[0]));
    TrainingSettings settings =
        new SettingsRows(run.directory())
            .row(Integer.parseInt(args[1]))
            .bind(TrainingSettings.class)
            .value();
    switch (args[2]) {
      case TRAINER -> {
        try (var lock = TrainLock.hold(run.lock());
            var trainer = new Trainer(Device.gpu(), run, settings)) {
          trainer.run(stopping);
        }
      }
      case COLLECTOR ->
          new Collector(Device.gpu(), run, plan(settings, Integer.parseInt(args[3]))).run(stopping);
      default -> throw new IllegalArgumentException("Unknown process " + args[2]);
    }
  }

  private static Collector.Plan plan(TrainingSettings settings, int index) {
    int collectors = settings.machine().gpus().size();
    // 端数はそれぞれの収集側に残るので、最初の見込みに要る数の半分より多くは手元にためない。
    int games = Math.clamp(settings.ranks().first() / (2L * collectors), 1, GAMES);
    return new Collector.Plan(
        settings.variant(),
        settings.reward().reward(),
        settings.seed(),
        settings.collect(),
        settings.replay().cohort(),
        games,
        settings.objective().balance(),
        index,
        index == collectors - 1);
  }
}
