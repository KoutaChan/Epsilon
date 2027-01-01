package com.epsilon.prism.play;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertThrows;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.play.TableLoop;
import com.epsilon.agent.play.TableSettings;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.io.RecordFiles;
import com.epsilon.mahjong.record.ReplayDriver;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.SmallModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import org.testng.annotations.Test;

public class SelfPlayRecordsTest {

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class, timeOut = 120_000)
  public void replayableGamesRotateTwoConsecutiveCandidateSeatsFromTheGameNumber(Variant variant)
      throws IOException {
    Path root = Files.createTempDirectory("prism-records");
    try {
      Path policy = root.resolve("player");
      new SmallModel(variant, SmallModel.V2).save(policy);
      Path out = root.resolve("games");
      int games = variant.seats();
      int first = 11;
      var options = SmallModel.CPU;
      try (var candidate = Player.parse(policy.toString()).open(variant, options, null);
          var opponent = Player.parse("heuristic").open(variant, options, null);
          var table = new TableLoop(new TableSettings(4, 2, 100))) {
        var result = SelfPlayRecords.write(table, candidate, opponent, 2, games, first, 71, out);
        assertEquals(result.games(), games);
        try (var files = Files.list(out)) {
          assertEquals(files.count(), games);
        }
        long rounds = 0;
        for (int game = first; game < first + games; game++) {
          var file = out.resolve(game + SelfPlayRecords.SUFFIX);
          var record = RecordFiles.read(Files.readAllBytes(file), Integer.toString(game));
          assertEquals(record.variant(), variant);
          var names = new ArrayList<>(Collections.nCopies(variant.seats(), "heuristic"));
          names.set(game % variant.seats(), "prism:player");
          names.set((game + 1) % variant.seats(), "prism:player");
          assertEquals(record.meta().names(), names);
          new ReplayDriver(variant).replay(record, new RuleWorkspace(variant));
          rounds += record.rounds().size();
        }
        assertTrue(rounds >= games);
        assertEquals(result.rounds(), rounds);
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test(timeOut = 60_000)
  public void theFirstGameThatCannotBeWrittenStopsTheTable() throws IOException {
    Path root = Files.createTempDirectory("prism-unwritable");
    try (var policy = Player.parse("heuristic").open(Variant.TENHOU_4P, SmallModel.CPU, null);
        var table = new TableLoop(new TableSettings(1, 1, 0))) {
      // 牌譜の名前を、中身のあるディレクトリでふさぐ。
      Files.createDirectories(root.resolve(3 + SelfPlayRecords.SUFFIX).resolve("taken"));
      // 残りを止めずに打つと、制限時間のうちに終わらない数にする。
      int games = 200_000;
      assertThrows(
          IOException.class,
          () -> SelfPlayRecords.write(table, policy, policy, 4, games, 0, 42, root));
      // 書きかけのファイルも残らない。
      try (var left = Files.list(root)) {
        assertEquals(left.count(), 4);
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void replayingOneGameAloneWithTheSameSeedProducesIdenticalBytes(Variant variant)
      throws IOException {
    Path root = Files.createTempDirectory("prism-repeat");
    try (var policy = Player.parse("heuristic").open(variant, SmallModel.CPU, null);
        var table = new TableLoop(new TableSettings(2, 2, 0))) {
      Path pair = root.resolve("pair");
      Path single = root.resolve("single");
      SelfPlayRecords.write(table, policy, policy, variant.seats(), 2, 8, 42, pair);
      SelfPlayRecords.write(table, policy, policy, variant.seats(), 1, 9, 42, single);
      String file = 9 + SelfPlayRecords.SUFFIX;
      assertEquals(
          Files.readAllBytes(single.resolve(file)), Files.readAllBytes(pair.resolve(file)));
    } finally {
      DurableFiles.delete(root);
    }
  }
}
