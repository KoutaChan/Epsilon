package com.epsilon.reviewer.record;

import com.epsilon.mahjong.io.mjai.MjaiCodec;
import com.epsilon.mahjong.io.tenhou.TenhouXml;
import com.epsilon.mahjong.record.RecordedGame;
import com.epsilon.mahjong.record.RecordedGames;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class LoadedRecordTest {
  private static final RecordedGame GAME = RecordedGames.play(Variant.TENHOU_4P, 0, "played-0");
  private static final List<String> MJAI = List.of(MjaiCodec.write(GAME).split("\n"));

  @DataProvider
  public Object[][] formats() {
    String xml = TenhouXml.write(GAME);
    return new Object[][] {
      {xml, "tenhou"},
      {"\uFEFF" + xml, "tenhou"},
      {String.join("\n", MJAI), "mjai"},
      {"[" + String.join(",", MJAI) + "]", "mjai"}
    };
  }

  @Test(dataProvider = "formats")
  public void everyFormatGivesTheSameGame(String text, String source) {
    byte[] plain = text.getBytes(StandardCharsets.UTF_8);
    for (byte[] bytes : List.of(plain, TestRecords.gzip(plain))) {
      LoadedRecord record = LoadedRecord.read(bytes);
      Assert.assertEquals(record.variant(), Variant.TENHOU_4P);
      Assert.assertEquals(record.summary().source(), source);
      Assert.assertEquals(record.summary().roundCount(), GAME.rounds().size());
      Assert.assertEquals(
          record.summary().finalScores(), Arrays.stream(GAME.finalScores()).boxed().toList());
    }
  }

  @Test
  public void namesAreDecoded() {
    String xml =
        TenhouXml.write(GAME).replaceFirst(" n0=\"[^\"]*\"", " n0=\"%E3%81%BF%E3%81%AA%E3%81%A8\"");
    LoadedRecord record = LoadedRecord.read(xml.getBytes(StandardCharsets.UTF_8));
    Assert.assertEquals(record.summary().names().getFirst(), "みなと");
  }

  @DataProvider
  public Object[][] unreadable() {
    int discard = first("dahai");
    List<String> riichi = new ArrayList<>(MJAI);
    int actor = event(discard).get("actor").getAsInt();
    riichi.add(discard + 1, "{\"type\":\"reach_accepted\",\"actor\":%d}".formatted(actor));
    riichi.add(discard, "{\"type\":\"reach\",\"actor\":%d}".formatted(actor));
    List<String> negated = new ArrayList<>(MJAI);
    int win = first("hora");
    JsonObject hora = event(win);
    JsonArray deltas = new JsonArray();
    hora.getAsJsonArray("deltas").forEach(delta -> deltas.add(-delta.getAsInt()));
    hora.add("deltas", deltas);
    negated.set(win, hora.toString());
    return new Object[][] {
      {"{\"format\":7,\"resultId\":\"x\"}", "An analysis result is not a record"},
      {String.join("\n", riichi), "Record replay failed"},
      {String.join("\n", negated), "Record replay failed"},
      {String.join("\n", MJAI.subList(0, MJAI.size() - 1)), "ends before the game does"}
    };
  }

  /** 聴牌していない立直、向きの逆の点の移動、途中で切れた牌譜は、理由を付けて断る。 */
  @Test(dataProvider = "unreadable")
  public void recordsThatDoNotReplayAreRefused(String text, String reason) {
    IllegalArgumentException refused =
        Assert.expectThrows(
            IllegalArgumentException.class,
            () -> LoadedRecord.read(text.getBytes(StandardCharsets.UTF_8)));
    Assert.assertTrue(refused.getMessage().contains(reason), refused.getMessage());
  }

  private static int first(String type) {
    return IntStream.range(0, MJAI.size())
        .filter(index -> event(index).get("type").getAsString().equals(type))
        .findFirst()
        .orElseThrow();
  }

  private static JsonObject event(int index) {
    return TestReviewer.json(MJAI.get(index));
  }
}
