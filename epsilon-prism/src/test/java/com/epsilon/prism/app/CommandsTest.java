package com.epsilon.prism.app;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.app.App;
import com.epsilon.agent.app.Exit;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.mahjong.io.RecordFiles;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.play.SelfPlayRecords;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.testng.annotations.Test;

public class CommandsTest {

  @Test
  public void helpListsEveryPlayCommandAndDescribesItsArguments() {
    String help = run(Exit.OK, "help");
    for (String name : List.of("evaluate", "records", "play-tenhou", "play-riichi")) {
      assertTrue(help.lines().anyMatch(line -> line.stripLeading().startsWith(name + " ")), name);
      assertTrue(run(Exit.OK, "help", name).contains("--model"), name);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void theSplitAndTheNumberOfPointsMustFitTheTable(Variant variant) {
    evaluate(variant, Exit.USAGE, "--split", variant.seats() == 3 ? "2v2" : "1v2");
    evaluate(variant, Exit.USAGE, "--points", "20", "--points", "-20");
  }

  @Test
  public void aMissingPolicyOrARepeatedPlayerArgumentIsAUsageError() throws IOException {
    Path empty = Files.createTempDirectory("prism-missing");
    try {
      run(Exit.USAGE, "evaluate", "--model", empty.toString(), "--opponent", "heuristic");
      evaluate(Variant.TENHOU_4P, Exit.USAGE, "--model", "heuristic");
      evaluate(Variant.TENHOU_3P, Exit.USAGE, "--opponent", "heuristic");
      run(Exit.USAGE, "evaluate", "--model", "heuristic", "--opponent", "heuristic:dir");
    } finally {
      DurableFiles.delete(empty);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void recordsRejectsMoreSeatsThanTheTableHasBeforeCreatingFiles(Variant variant)
      throws IOException {
    Path root = Files.createTempDirectory("prism-seats");
    try {
      Path out = root.resolve("games");
      records(variant, Exit.USAGE, out, variant.seats() + 1);
      assertFalse(Files.exists(out));
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void recordsWritesTheRequestedHeuristicGame(Variant variant) throws IOException {
    Path root = Files.createTempDirectory("prism-command");
    try {
      records(variant, Exit.OK, root, 1);
      var file = root.resolve(7 + SelfPlayRecords.SUFFIX);
      var game = RecordFiles.read(Files.readAllBytes(file), "7");
      assertEquals(game.variant(), variant);
      assertEquals(game.meta().names(), Collections.nCopies(variant.seats(), "heuristic"));
      assertFalse(game.rounds().isEmpty());
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void evaluatePrintsTheCompletedHeuristicMatchWithTheRequestedPoints(Variant variant) {
    String[] points = new String[2 * variant.seats()];
    for (int i = 0; i < variant.seats(); i++) {
      points[2 * i] = "--points";
      points[2 * i + 1] = Integer.toString(10 - 10 * i);
    }
    String table = evaluate(variant, Exit.OK, points);
    assertTrue(table.contains("mean rank"));
    assertTrue(table.contains("mean points"));
    assertTrue(table.contains("+0.0000 ± 0.0000"));
  }

  private static void records(Variant variant, Exit expected, Path out, int seats) {
    run(
        expected,
        "records",
        "--variant",
        variant.name(),
        "--model",
        "heuristic",
        "--opponent",
        "heuristic",
        "--seats",
        Integer.toString(seats),
        "--first-game",
        "7",
        "--games",
        "1",
        "--table.workers",
        "1",
        "--table.active-games",
        "1",
        "--out",
        out.toString());
  }

  private static String evaluate(Variant variant, Exit expected, String... extra) {
    var arguments =
        new ArrayList<>(
            List.of(
                "evaluate",
                "--model",
                "heuristic",
                "--opponent",
                "heuristic",
                "--variant",
                variant.name(),
                "--walls",
                "2",
                "--table.workers",
                "2",
                "--table.active-games",
                "4"));
    arguments.addAll(List.of(extra));
    return run(expected, arguments.toArray(String[]::new));
  }

  static String run(Exit expected, String... arguments) {
    var bytes = new ByteArrayOutputStream();
    try (var out = new PrintStream(bytes, true, StandardCharsets.UTF_8)) {
      int code = App.run(PrismApp.application(), arguments, out);
      assertEquals(code, expected.code(), String.join(" ", arguments));
    }
    return bytes.toString(StandardCharsets.UTF_8);
  }
}
