package com.epsilon.prism.app;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.app.Exit;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.RunStatus;
import com.epsilon.agent.run.RunStatus.State;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;
import org.testng.annotations.Test;

/** 白紙からの短い学習を、本物のプロセスと GPU で終わりまで回す。 */
public final class TrainTest {

  /** 4 歩、8 歩を 4 回、残りの周期の順に公開し、16,384 行で終わる。 */
  private static final String SETTINGS =
      """
      network.networks = 2
      update.rows = 256
      update.bundle = 128
      update.streams = 2
      schedule.steps = [4, 8]
      schedule.first = 8192
      schedule.span = 8192
      schedule.until = 16384
      replay.first = 1024
      replay.cohort = 256
      collect.workers = 4
      collect.tables = 64
      collect.games = 32
      machine.trainer = {heap = 1536, initial = 256, young = 0, processors = 4, gcThreads = 2}
      machine.collector = {heap = 1536, initial = 256, processors = 4, gcThreads = 2}
      """;

  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void aShortTrainingPublishesPlayablePoliciesAndContinues(Variant variant)
      throws IOException {
    Path root = Files.createTempDirectory("prism-train");
    try {
      Path settings =
          Files.writeString(
              root.resolve("settings.toml"), "variant = \"" + variant + "\"\n" + SETTINGS);
      String directory = root.resolve("run").toString();
      TrainingRun run = create(directory, settings);
      train(run, 0, 6);
      CommandsTest.run(
          Exit.OK,
          "settings",
          "change",
          "--run",
          directory,
          "--change",
          "schedule.until=24576",
          "--reason",
          "train longer");
      train(run, 0, 7);
      String table =
          CommandsTest.run(
              Exit.OK,
              "evaluate",
              "--model",
              directory,
              "--opponent",
              "heuristic",
              "--walls",
              "2",
              "--table.workers",
              "2",
              "--table.active-games",
              "8");
      assertTrue(table.contains("mean rank"), table);
      TrainingRun next =
          create(
              root.resolve("next").toString(),
              settings,
              "--set",
              "start=" + directory,
              "--set",
              "schedule.until=32768");
      train(next, 7, 8);
    } finally {
      DurableFiles.delete(root);
    }
  }

  private static TrainingRun create(String directory, Path settings, String... overrides) {
    var arguments = new ArrayList<>(List.of("settings", "create", "--run", directory));
    arguments.addAll(List.of("--settings", settings.toString()));
    arguments.addAll(List.of(overrides));
    CommandsTest.run(Exit.OK, arguments.toArray(String[]::new));
    return new TrainingRun(Path.of(directory));
  }

  /** 決めた行数まで学び、first から last までの番号の方策が残る事を確かめる。 */
  private static void train(TrainingRun run, int first, int last) throws IOException {
    try {
      CommandsTest.run(Exit.OK, "train", "--run", run.directory().root().toString());
    } catch (AssertionError failure) {
      var logs = new StringBuilder("The training processes failed");
      for (String process : List.of("trainer", "collector-0")) {
        logs.append("\n--- ")
            .append(process)
            .append('\n')
            .append(Files.readString(run.log(process)));
      }
      throw new AssertionError(logs.toString(), failure);
    }
    assertEquals(RunStatus.read(run.directory().status()).state(), State.FINISHED);
    List<Integer> published = IntStream.rangeClosed(first, last).boxed().toList();
    assertEquals(run.snapshots().numbers(), published);
  }
}
