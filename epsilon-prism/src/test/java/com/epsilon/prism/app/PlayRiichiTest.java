package com.epsilon.prism.app;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.app.Exit;
import com.epsilon.agent.policy.ClientSeat;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Settings;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.client.FakeTransport;
import com.epsilon.mahjong.client.riichi.RiichiSession;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.play.Player;
import com.google.gson.Gson;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import org.testng.annotations.Test;

public class PlayRiichiTest {
  private static final Gson JSON = new Gson();

  @Test
  public void aTokenIsRequiredAndAcceptedOnlyFromSettings() {
    var missing = new PlayRiichi("heuristic", 1, null, SmallModel.CPU, null);
    var failure = expectThrows(SettingsException.class, () -> missing.run(null));
    assertTrue(failure.getMessage().contains("play-riichi.token"));
    CommandsTest.run(Exit.USAGE, "play-riichi", "--model", "heuristic");
    var commandLine = Layer.assignments("arguments", List.of("play-riichi.token=test"));
    expectThrows(
        SettingsException.class,
        () -> Settings.section(PlayRiichi.class, "play-riichi", List.of(settings(), commandLine)));
    var command = Settings.section(PlayRiichi.class, "play-riichi", List.of(settings())).value();
    assertEquals(command.token(), "test");
    assertEquals(command.policy().device(), "cpu");
    assertEquals(command.policy().maxBatch(), 3);
  }

  private static Layer settings() {
    return Layer.parse(
        "riichi.toml",
        Layer.Source.FILE,
        """
        [play-riichi]
        model = "heuristic"
        token = "test"
        [play-riichi.policy]
        device = "cpu"
        maxBatch = 3
        """);
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void aWarmedPolicyAnswersTheServersTwinDiscardRequestOnce(Variant variant)
      throws IOException {
    Path root = Files.createTempDirectory("prism-riichi");
    try {
      new SmallModel(variant, SmallModel.V3).save(root);
      Player player = Player.parse(root.toString());
      var rules = Player.variant(null, player);
      String request = discardRequest(variant);
      var frames =
          List.of(
              "{\"type\":\"start_game\",\"id\":0}",
              request,
              request,
              "{\"type\":\"action_ack\",\"request_id\":7,\"status\":\"accepted\"}",
              JSON.toJson(Map.of("type", "end_game", "scores", scores(variant))));
      try (var opened = player.open(rules, SmallModel.CPU, null);
          var server = new FakeTransport(frames)) {
        PlayRiichi.warmUp(opened);
        var session = new RiichiSession(rules, new ClientSeat(opened), false);
        while (!session.ended()) {
          var frame = server.read();
          String reply = session.handle(frame.text(), frame.receivedNanos());
          if (reply != null) server.send(reply);
        }
        assertTrue(session.completed());
        assertEquals(server.sent().size(), 1);
        var action = JsonParser.parseString(server.sent().getFirst()).getAsJsonObject();
        assertEquals(action.get("request_id").getAsInt(), 7);
        assertEquals(action.get("actor").getAsInt(), 0);
        assertEquals(action.get("type").getAsString(), "dahai");
        assertEquals(action.get("pai").getAsString(), "S");
        assertTrue(action.get("tsumogiri").getAsBoolean());
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  /** 東 1 局の親が手にある南をもう 1 枚引き、南の手出しとツモ切りだけを提示される。 */
  private static String discardRequest(Variant variant) {
    var hands = new ArrayList<List<String>>();
    hands.add(List.of("1m", "9m", "1p", "2p", "3p", "4p", "6p", "7p", "8p", "1s", "2s", "3s", "S"));
    while (hands.size() < variant.seats()) hands.add(List.of());
    String start =
        JSON.toJson(
            Map.of(
                "type",
                "start_kyoku",
                "bakaze",
                "E",
                "kyoku",
                1,
                "honba",
                0,
                "kyotaku",
                0,
                "oya",
                0,
                "dora_marker",
                "9p",
                "tehais",
                hands,
                "scores",
                scores(variant)));
    String draw = JSON.toJson(Map.of("type", "tsumo", "actor", 0, "pai", "S"));
    String observation =
        JSON.toJson(
            Map.of(
                "player_id", 0,
                "drawn_tile", Tiles.physicalId(Tiles.NAN, 1),
                "_legal_actions", List.of(discard(0), discard(1)),
                "events", List.of(start, draw)));
    byte[] bytes = observation.getBytes(StandardCharsets.UTF_8);
    return JSON.toJson(
        Map.of(
            "type", "request_action",
            "request_id", 7,
            "time", Map.of("deadline_ms", 18_000),
            "possible_actions", List.of(Map.of("type", "dahai", "pai", "S")),
            "observation", Base64.getEncoder().encodeToString(bytes)));
  }

  private static Map<String, Object> discard(int copy) {
    return Map.of(
        "action_type", "Discard",
        "tile", Tiles.physicalId(Tiles.NAN, copy),
        "consume_tiles", List.of());
  }

  private static List<Integer> scores(Variant variant) {
    return Collections.nCopies(variant.seats(), variant.startPoints());
  }
}
