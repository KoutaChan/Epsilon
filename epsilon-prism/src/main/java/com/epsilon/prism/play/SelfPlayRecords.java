package com.epsilon.prism.play;

import com.epsilon.agent.play.GameKey;
import com.epsilon.agent.play.GameObserver;
import com.epsilon.agent.play.PolicySeat;
import com.epsilon.agent.play.TableHooks;
import com.epsilon.agent.play.TableLoop;
import com.epsilon.agent.play.TablePlan;
import com.epsilon.agent.play.TableSeat;
import com.epsilon.agent.policy.Policy;
import com.epsilon.base.io.AtomicFiles;
import com.epsilon.mahjong.engine.DrawOrder;
import com.epsilon.mahjong.engine.FullView;
import com.epsilon.mahjong.engine.RoundEnd;
import com.epsilon.mahjong.io.tenhou.TenhouXml;
import com.epsilon.mahjong.record.GameRecorder;
import com.epsilon.mahjong.record.RecordedGame;
import com.epsilon.mahjong.rules.TableState;
import com.epsilon.mahjong.rules.Variant;
import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.LongStream;
import java.util.zip.GZIPOutputStream;

/**
 * 自己対局の半荘を、天鳳の牌譜の XML（gzip）に 1 半荘 1 ファイルで書く。手は各席の方策の分布から引くので、ネットワークの席は価値が最も
 * 高い手を打つ。
 *
 * <p>候補の席は、半荘の番号を席の数で割った余りの席から順に続き、残りの席には相手が座る。牌山は種と半荘の番号だけで決まる。ファイルの名前と
 * 牌譜の id は半荘の番号、牌譜に書く打ち手の名前は方策の名前。書き終えるまでは一時ファイルの名前にしておく。
 */
public final class SelfPlayRecords {

  /** 書いたファイルの名前の末尾。 */
  public static final String SUFFIX = ".xml.gz";

  /**
   * 書いた結果。
   *
   * @param games 書いた半荘の数
   * @param rounds 書いた局の数
   * @param seconds かかった時間（秒）
   */
  public record Result(int games, long rounds, double seconds) {}

  /** 席の割り当て。 */
  private record Lineup(Policy candidate, Policy opponent, int seats) {

    /** 半荘の席に座る方策。 */
    Policy at(long game, int seat) {
      int turn = Math.floorMod(seat - game, candidate.variant().seats());
      return turn < seats ? candidate : opponent;
    }
  }

  private SelfPlayRecords() {}

  /**
   * 半荘を打ち、牌譜のファイルに書く。
   *
   * @param seats 候補の席の数（1〜席の数）
   * @param games 打つ半荘の数（1 以上）
   * @param firstGame 最初の半荘の番号
   * @param seed 牌山の種
   * @param out 書き出すディレクトリ（無ければ作る）
   * @throws IOException ファイルを書けなかったとき
   */
  public static Result write(
      TableLoop table,
      Policy candidate,
      Policy opponent,
      int seats,
      int games,
      long firstGame,
      long seed,
      Path out)
      throws IOException {
    Variant variant = candidate.variant();
    if (seats < 1 || seats > variant.seats()) {
      throw new IllegalArgumentException(
          "The candidate takes 1 to " + variant.seats() + " seats, not " + seats);
    }
    if (games < 1) {
      throw new IllegalArgumentException("Write at least one game: " + games);
    }
    Files.createDirectories(out);
    long started = System.nanoTime();
    var lineup = new Lineup(candidate, opponent, seats);
    var writer = new Writer(variant, lineup, out);
    List<List<TableSeat>> seating = seating(lineup, variant.seats());
    var plan =
        new TablePlan(
            variant,
            seed,
            seed,
            GameKey.onePerWall(LongStream.range(firstGame, firstGame + games).boxed().toList()),
            DrawOrder.SEAT_STREAMS,
            game -> seating.get(Math.floorMod(game.wall(), seating.size())),
            writer);
    try {
      table.play(plan, TableHooks.PLAIN);
    } catch (UncheckedIOException failure) {
      throw failure.getCause();
    }
    return writer.finish(games, (System.nanoTime() - started) / 1e9);
  }

  /** 半荘の番号を席の数で割った余りごとの、各席の打ち手。 */
  private static List<List<TableSeat>> seating(Lineup lineup, int total) {
    var candidate = new PolicySeat(lineup.candidate());
    var opponent = new PolicySeat(lineup.opponent());
    List<List<TableSeat>> seating = new ArrayList<>(total);
    for (int game = 0; game < total; game++) {
      List<TableSeat> row = new ArrayList<>(total);
      for (int seat = 0; seat < total; seat++) {
        row.add(lineup.at(game, seat) == lineup.candidate() ? candidate : opponent);
      }
      seating.add(List.copyOf(row));
    }
    return List.copyOf(seating);
  }

  /** 半荘の進行を記録し、終局したらファイルに書く。進行ワーカーから並行に呼ばれる。書けなければ例外を投げ、卓を止める。 */
  private static final class Writer implements GameObserver {

    private final Variant variant;
    private final Lineup lineup;
    private final Path out;
    private final Map<Long, GameRecorder> recorders = new ConcurrentHashMap<>();
    private final AtomicInteger written = new AtomicInteger();
    private final AtomicLong rounds = new AtomicLong();

    private Writer(Variant variant, Lineup lineup, Path out) {
      this.variant = variant;
      this.lineup = lineup;
      this.out = out;
    }

    /** 全ての半荘を書き終えたことを確かめて、結果を返す。 */
    Result finish(int games, double seconds) {
      if (written.get() != games || !recorders.isEmpty()) {
        throw new IllegalStateException(
            "Recorded " + written + " of " + games + " games, " + recorders.size() + " unfinished");
      }
      return new Result(games, rounds.get(), seconds);
    }

    @Override
    public void advanced(GameKey game, FullView full) {
      recorders.computeIfAbsent(game.wall(), id -> new GameRecorder(variant)).advanced(full);
    }

    @Override
    public void roundEnded(GameKey game, FullView full, RoundEnd end) {
      recorder(game.wall()).roundEnded(full, end);
      rounds.incrementAndGet();
    }

    @Override
    public void gameEnded(GameKey key, TableState last) {
      long gameId = key.wall();
      GameRecorder recorder = recorder(gameId);
      recorders.remove(gameId);
      String[] names = new String[variant.seats()];
      for (int seat = 0; seat < names.length; seat++) {
        names[seat] = lineup.at(gameId, seat).label();
      }
      String id = Long.toString(gameId);
      RecordedGame game =
          recorder.gameEnded(
              last, new RecordedGame.Meta(id, RecordedGame.Source.TENHOU, Arrays.asList(names)));
      try {
        save(out.resolve(id + SUFFIX), TenhouXml.write(game));
      } catch (IOException failure) {
        throw new UncheckedIOException("Cannot write game " + id, failure);
      }
      written.incrementAndGet();
    }

    private GameRecorder recorder(long gameId) {
      GameRecorder recorder = recorders.get(gameId);
      if (recorder == null) {
        throw new IllegalStateException("Game " + gameId + " ended a round before it started");
      }
      return recorder;
    }

    private static void save(Path file, String xml) throws IOException {
      // 同じ場所に書くほかの卓やプロセスと、書きかけのファイルを取り合わない。
      Path temporary = AtomicFiles.createTemporary(file);
      try {
        try (OutputStream stream = new GZIPOutputStream(Files.newOutputStream(temporary))) {
          stream.write(xml.getBytes(StandardCharsets.UTF_8));
        }
        Files.move(
            temporary, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
      } finally {
        Files.deleteIfExists(temporary);
      }
    }
  }
}
