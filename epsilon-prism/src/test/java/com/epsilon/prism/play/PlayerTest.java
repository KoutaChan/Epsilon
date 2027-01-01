package com.epsilon.prism.play;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.policy.Series;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.prism.model.SmallModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.annotations.Test;

public class PlayerTest {

  @Test
  public void aRunSelectsTheNewestCompletedPolicyButADirectPathKeepsItsVersion()
      throws IOException {
    Path run = Files.createTempDirectory("prism-run");
    try {
      Path snapshots = Files.createDirectories(run.resolve("snapshots"));
      Path older = Files.createDirectory(snapshots.resolve("00009"));
      Path latest = Files.createDirectory(snapshots.resolve("00012"));
      Files.createDirectory(snapshots.resolve("00013"));
      Files.writeString(older.resolve("policy.json"), "{\"version\":9}");
      Files.writeString(latest.resolve("policy.json"), "{\"version\":12}");
      var pending = Files.createDirectory(snapshots.resolve("pending"));
      Files.writeString(pending.resolve("policy.json"), "{}");
      for (String prefix : List.of("", "prism:")) {
        assertEquals(Player.parse(prefix + run), new Player(Series.PRISM, latest));
        assertEquals(Player.parse(prefix + older), new Player(Series.PRISM, older));
      }
    } finally {
      DurableFiles.delete(run);
    }
  }

  @Test
  public void classicPathsArePassedThroughAndTheRuleBotHasNoCheckpoint() throws IOException {
    var path = Path.of("models", "7");
    assertEquals(Player.parse("nano:" + path), new Player(Series.NANO, path));
    assertEquals(Player.parse("major:" + path), new Player(Series.MAJOR, path));
    var heuristic = Player.parse("heuristic");
    assertEquals(heuristic, new Player(Series.RULE_BOT, null));
    assertEquals(Player.variant(null, heuristic), TENHOU_4P);
  }

  @Test
  public void theFirstPrismModelSuppliesTheRulesUnlessTheyAreExplicit() throws IOException {
    Path directory = Files.createTempDirectory("prism-rules");
    try {
      new SmallModel(TENHOU_3P, SmallModel.V2).save(directory);
      var player = Player.parse(directory.toString());
      assertEquals(Player.variant(null, Player.parse("heuristic"), player), TENHOU_3P);
      assertEquals(Player.variant(TENHOU_4P, player), TENHOU_4P);
    } finally {
      DurableFiles.delete(directory);
    }
  }

  @Test
  public void missingCheckpointsAndMalformedNamesIdentifyTheInvalidPlayer() throws IOException {
    Path run = Files.createTempDirectory("prism-incomplete");
    try {
      Files.createDirectories(run.resolve("snapshots/00001"));
      for (String name :
          List.of("prism:", "nano:", "major:", "heuristic:dir", "prism:" + run, run + "/missing")) {
        var failure = expectThrows(SettingsException.class, () -> Player.parse(name));
        assertTrue(failure.getMessage().contains("Cannot use the player " + name));
      }
    } finally {
      DurableFiles.delete(run);
    }
  }
}
