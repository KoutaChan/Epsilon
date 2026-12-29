package com.epsilon.reviewer;

import com.epsilon.mahjong.engine.Scenes;
import com.epsilon.mahjong.io.tenhou.TenhouXml;
import com.epsilon.mahjong.record.RecordedGame;
import com.epsilon.mahjong.record.RecordedGames;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.record.LoadedRecord;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/** テストで使う牌譜。エンジンで打った対局を天鳳の牌譜の形で書き、取り込みと同じ道で読む。 */
public final class TestRecords {
  private TestRecords() {}

  /**
   * 手をランダムに選んで打った半荘の、天鳳の牌譜（gzip）。
   *
   * @param seed 同じ種なら同じ半荘になる
   */
  public static byte[] played(Variant variant, long seed) {
    return tenhou(RecordedGames.play(variant, seed, "played-" + seed));
  }

  public static byte[] tenhou(RecordedGame game) {
    return gzip(TenhouXml.write(game).getBytes(StandardCharsets.UTF_8));
  }

  public static LoadedRecord load(Variant variant, long seed) {
    return LoadedRecord.read(played(variant, seed));
  }

  /**
   * 牌を手で置いた、オーラス 1 局だけの対局。席 0 が 1 位で、動く点が小さければこの局で終わる。
   *
   * @param picks 順に選ぶ手（{@link RecordedGames#scene}）。ほかの手番はツモ切り、応答は見送り
   */
  public static LoadedRecord scene(Scenes scene, String... picks) {
    return LoadedRecord.read(tenhou(RecordedGames.scene(scene, "scene", picks)));
  }

  /** {@link #scene} に渡す、四人打ちのオーラス（親は席 3）。 */
  public static Scenes lastRound() {
    return Scenes.at(Variant.TENHOU_4P, 7, 0, 0, 40_000, 20_000, 20_000, 20_000);
  }

  /** {@link #scene} に渡す、三人打ちのオーラス（親は席 2）。 */
  public static Scenes lastThreePlayerRound() {
    return Scenes.at(Variant.TENHOU_3P, 5, 0, 0, 55_000, 25_000, 25_000);
  }

  public static byte[] gzip(byte[] bytes) {
    var out = new ByteArrayOutputStream();
    try (var gzip = new GZIPOutputStream(out)) {
      gzip.write(bytes);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
    return out.toByteArray();
  }

  public static byte[] gunzip(byte[] gzip) {
    try (var in = new GZIPInputStream(new ByteArrayInputStream(gzip))) {
      return in.readAllBytes();
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }
}
