package com.epsilon.prism.train.rank;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertThrows;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.grp.GrpState;
import com.epsilon.grp.train.GameCohort;
import com.epsilon.grp.train.GameRecord;
import com.epsilon.grp.train.GameRecordCodec;
import com.epsilon.grp.train.GrpSlice;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 局末の見込みは、半荘が貯まるたびに作り直し、取り置いた半荘で外れが小さくなった時だけ公開する。 */
public class RankFitTest {

  /** 1 局に動く点の上限。小さければ今の順位が残りやすく、大きければ入れ替わりやすい。 */
  private static final int CALM = 3000;

  private static final int WILD = 16000;

  private TrainingRun run;

  @BeforeMethod
  public void create() throws IOException {
    run = new TrainingRun(Files.createTempDirectory("ranks"));
    run.create();
  }

  @AfterMethod
  public void delete() throws IOException {
    DurableFiles.delete(run.directory().root());
  }

  private static RankSettings settings(int hidden, double scratch, double warm, int steps) {
    return new RankSettings(2, hidden, 4096, 1024, scratch, warm, 512, steps, 1);
  }

  private static RankSettings quick() {
    return settings(32, .01, .01, 100);
  }

  private RankFit ranks(Variant variant, RankSettings settings) throws IOException {
    return new RankFit(run, variant, settings, 1);
  }

  private RankFit ranks(RankSettings settings) throws IOException {
    return ranks(Variant.TENHOU_4P, settings);
  }

  private static boolean fit(RankFit ranks) throws IOException {
    return ranks.fit(() -> false);
  }

  /** 毎局、乱数で決まる 2 人の間で swing 点までが動く半荘。誰かの点が無くなれば終わる。 */
  private static List<GameRecord> games(Variant variant, long seed, int count, int swing) {
    int seats = variant.seats();
    var games = new ArrayList<GameRecord>();
    for (int g = 0; g < count; g++) {
      long id = SeedMixer.derive(seed, swing, g);
      var random = new SplittableRandom(id);
      var scores = new int[seats];
      Arrays.fill(scores, variant.startPoints());
      var ends = new ArrayList<GrpState>();
      for (int round = 1; round <= 2 * seats; round++) {
        int winner = random.nextInt(seats);
        int loser = (winner + 1 + random.nextInt(seats - 1)) % seats;
        int points = 100 * (1 + random.nextInt(swing / 100));
        scores[winner] += points;
        scores[loser] -= points;
        if (round == 2 * seats || scores[loser] < 0) break;
        ends.add(new GrpState(variant, round, 0, 0, scores));
      }
      games.add(new GameRecord(variant, id, ends, scores));
    }
    return games;
  }

  private static List<GameRecord> games(long seed, int count, int swing) {
    return games(Variant.TENHOU_4P, seed, count, swing);
  }

  private Path file(int number) {
    return run.games().directory().resolve("%013d-0-0-0.bin".formatted(number));
  }

  /** number の順に届いた記録として書く。 */
  private void write(int number, List<GameRecord> games) throws IOException {
    Variant variant = games.getFirst().variant();
    GameRecordCodec.write(file(number), new GameCohort(variant, 1, games));
  }

  private double loss(Variant variant, int number, List<GameRecord> games) throws IOException {
    GrpEnsemble ranks = GrpEnsemble.read(run.ranks().path(number), variant);
    return games.stream().mapToDouble(ranks::loss).sum()
        / games.stream().mapToInt(game -> game.handEnds().size()).sum();
  }

  @DataProvider
  public static Object[][] variants() {
    return new Object[][] {{Variant.TENHOU_4P, 24}, {Variant.TENHOU_3P, 6}};
  }

  @Test(dataProvider = "variants")
  public void modelsFollowTheWayGamesArePlayed(Variant variant, int orders) throws IOException {
    RankFit ranks = ranks(variant, quick());
    assertFalse(fit(ranks), "there is no game yet");
    write(0, games(variant, 1, 1000, CALM));
    assertFalse(fit(ranks), "there are too few games");
    write(1, games(variant, 2, 1500, CALM));
    assertTrue(fit(ranks));
    assertEquals(run.ranks().numbers(), List.of(0));
    assertTrue(loss(variant, 0, games(variant, 3, 1000, CALM)) < .8 * Math.log(orders));

    write(2, games(variant, 4, 624, WILD));
    assertFalse(fit(ranks), "half of the games must be new");
    write(3, games(variant, 5, 1500, WILD));
    assertTrue(fit(ranks));
    assertEquals(run.ranks().numbers(), List.of(0, 1));
    List<GameRecord> wild = games(variant, 6, 1000, WILD);
    assertTrue(loss(variant, 1, wild) < loss(variant, 0, wild) - .01);
  }

  @Test
  public void theFirstModelsWaitOnlyForTheGamesTheyNeed() throws IOException {
    RankFit ranks = ranks(settings(8, .003, .003, 1));
    write(0, games(1, 400, CALM));
    write(1, games(2, 623, CALM));
    assertFalse(fit(ranks));
    write(2, games(3, 1, CALM));
    assertTrue(fit(ranks));
    assertEquals(run.ranks().numbers(), List.of(0));
    assertEquals(stored(3), List.of(0, 1, 2));
  }

  /** 半荘の分け方は ID で決まるので、少ないうちは、学ぶ間の外れを確かめる半荘が 1 つも無いことがある。 */
  @Test
  public void aSplitWithoutStoppingGamesWaitsForMore() throws IOException {
    RankFit ranks = ranks(settings(8, .003, .003, 1));
    List<GameRecord> all = games(1, 1200, CALM);
    write(0, all.stream().filter(game -> GrpSlice.of(game.gameId()) != GrpSlice.STOP).toList());
    assertFalse(fit(ranks));
    assertEquals(run.ranks().latest(), -1);
    write(1, games(2, 200, CALM));
    assertTrue(fit(ranks));
    assertEquals(run.ranks().latest(), 0);
  }

  @DataProvider
  public static Object[][] ranges() {
    return new Object[][] {{2048, 256, 256}, {701, 4096, 351}, {400, 4096, 256}};
  }

  @Test(dataProvider = "ranges")
  public void trainingUsesExactlyTheTailOfTheBoundaryFile(int count, int limit, int used)
      throws IOException {
    var settings = new RankSettings(1, 8, limit, 256, .003, .002, 128, 3, 1);
    List<GameRecord> all = games(1, count, CALM);
    write(0, all);
    assertTrue(fit(ranks(settings)));

    // 同じ種で末尾の半荘だけから学んだ重みと比べる。
    Variant variant = Variant.TENHOU_4P;
    var tail = new TrainingRun(run.directory().root().resolve("tail"));
    tail.create();
    GameRecordCodec.write(
        tail.games().next(0, 0, 0), new GameCohort(variant, 1, all.subList(count - used, count)));
    var exact = new RankSettings(1, 8, used, used, .003, .002, 128, 3, 1);
    assertTrue(fit(new RankFit(tail, variant, exact, 1)));
    GrpEnsemble actual = GrpEnsemble.read(run.ranks().path(0), variant);
    GrpEnsemble expected = GrpEnsemble.read(tail.ranks().path(0), variant);
    assertEquals(actual.networks().getFirst().weights(), expected.networks().getFirst().weights());

    // 次に必要な新着数も、ファイル全体でなく実際に使った半荘数から決まる。
    write(1, games(2, Math.ceilDiv(used, 2) - 1, WILD));
    assertFalse(fit(ranks(settings)));
    write(2, games(3, 1, WILD));
    assertTrue(fit(ranks(settings)));
  }

  @Test
  public void modelsThatDoNotImproveAreNotPublished() throws IOException {
    write(0, games(1, 2500, CALM));
    assertTrue(fit(ranks(quick())));
    // 形を変えると白紙から始まるので、ほとんど学ばなければ今のモデルに及ばない。
    RankSettings poor = settings(16, 1e-9, .01, 1);
    write(1, games(2, 2000, CALM));
    assertTrue(fit(ranks(poor)));
    assertEquals(run.ranks().numbers(), List.of(0));
    assertFalse(fit(ranks(poor)), "the same games are not tried again");
  }

  @Test
  public void aPublicationCarriesItsOwnRangePastAnEarlierRejection() throws IOException {
    write(0, games(1, 2500, CALM));
    assertTrue(fit(ranks(quick())));
    assertTrue(Files.isRegularFile(run.ranks().path(0).resolve("seen.json")));
    assertFalse(fit(ranks(quick())));

    write(1, games(2, 2000, CALM));
    assertTrue(fit(ranks(settings(16, 1e-9, .01, 1))));
    assertEquals(run.ranks().latest(), 0);
    Path rejected = run.ranks().parent().resolve("rejected.json");
    byte[] previous = Files.readAllBytes(rejected);
    write(2, games(3, 3000, WILD));
    assertTrue(fit(ranks(quick())));
    assertEquals(run.ranks().latest(), 1);
    Files.write(rejected, previous);
    assertFalse(fit(ranks(quick())), "a rejection belongs only to the model it compared");
  }

  @Test
  public void aStoppedFitPublishesNothingAndStartsOver() throws IOException {
    write(0, games(1, 2500, CALM));
    RankFit ranks = ranks(quick());
    assertTrue(ranks.fit(() -> true));
    assertEquals(run.ranks().latest(), -1);
    assertTrue(fit(ranks));
    assertEquals(run.ranks().latest(), 0);
    assertFalse(fit(ranks(quick())), "a restart remembers the games");
  }

  @Test
  public void stoppingAfterTrainingOrDuringEvaluationLeavesEveryGameNew() throws IOException {
    var settings = new RankSettings(1, 8, 256, 256, .003, .002, 2048, 1, 1);
    List<GameRecord> records = games(1, 256, CALM);
    write(0, records);
    var complete = new AtomicInteger();
    assertTrue(
        ranks(settings)
            .fit(
                () -> {
                  complete.incrementAndGet();
                  return false;
                }));
    // 読み込み 1 回、更新は 1 周に 1 回ずつ 2 周。評価中にも半荘ごとに確かめる。
    assertTrue(complete.get() > 10);
    for (int stop : new int[] {4, 10, complete.get()}) {
      var attempt = new TrainingRun(run.directory().root().resolve("stop-" + stop));
      attempt.create();
      Variant variant = Variant.TENHOU_4P;
      GameRecordCodec.write(attempt.games().next(0, 0, 0), new GameCohort(variant, 1, records));
      var polls = new AtomicInteger();
      var candidate = new RankFit(attempt, variant, settings, 1);
      assertTrue(candidate.fit(() -> polls.incrementAndGet() >= stop));
      assertEquals(polls.get(), stop);
      assertEquals(attempt.ranks().latest(), -1);
      assertTrue(fit(new RankFit(attempt, variant, settings, 1)));
      assertEquals(attempt.ranks().latest(), 0);
    }
  }

  @Test
  public void lateFilesWithEarlierNamesAreNewEvenAfterARestart() throws IOException {
    RankSettings settings = settings(8, .003, .003, 1);
    Path other = run.games().directory().resolve("0000000000200-1-0-0.bin");
    GameRecordCodec.write(other, new GameCohort(Variant.TENHOU_4P, 1, games(1, 1024, CALM)));
    assertTrue(fit(ranks(settings)));

    // 先に書き始めた収集側から、もう一方より遅れて届く。
    write(199, games(2, 512, CALM));
    RankFit resumed = ranks(settings);
    assertTrue(fit(resumed));
    assertFalse(fit(ranks(settings)));

    // 時計が戻ると、後に書いたファイルの名前が前のどれよりも小さくなることがある。
    write(198, games(3, 1024, WILD));
    assertTrue(fit(resumed));
    assertFalse(fit(ranks(settings)));
  }

  @Test
  public void aRestartFinishesInterruptedGameDeletionBeforeCounting() throws IOException {
    RankSettings settings = settings(8, .003, .003, 1);
    for (int i = 0; i < 8; i++) write(i, games(i, 500, CALM));
    assertTrue(fit(ranks(settings)));
    assertEquals(stored(8), List.of(4, 5, 6, 7));

    // 外した 4 ファイルのうち 2 つを消し終えていない状態で再開する。
    for (int i : List.of(1, 3, 8, 9)) write(i, games(i, 500, CALM));
    RankFit resumed = ranks(settings);
    assertEquals(stored(10), List.of(4, 5, 6, 7, 8, 9));
    assertTrue(fit(resumed));
    assertEquals(stored(10), List.of(5, 6, 7, 8, 9));
    assertFalse(fit(ranks(settings)));
  }

  @Test
  public void onlyRecentGamesAndModelsAreKept() throws IOException {
    RankFit ranks = ranks(settings(8, .003, .003, 1));
    // 足りていれば、それまでに集めた半荘の後ろの半分だけを使う。
    for (int i = 0; i < 8; i++) write(i, games(i, 500, CALM));
    assertTrue(fit(ranks));
    assertEquals(stored(8), List.of(4, 5, 6, 7));
    for (int turn = 0; turn < 5; turn++) {
      int first = 8 + 5 * turn;
      for (int i = first; i < first + 5; i++) {
        write(i, games(i, 500, turn % 2 == 0 ? WILD : CALM));
      }
      assertTrue(fit(ranks));
    }
    assertEquals(stored(33), IntStream.range(24, 33).boxed().toList());
    int latest = run.ranks().latest();
    assertTrue(latest >= 3);
    assertEquals(run.ranks().numbers(), List.of(latest - 2, latest - 1, latest));
  }

  private List<Integer> stored(int count) {
    return IntStream.range(0, count).filter(i -> Files.exists(file(i))).boxed().toList();
  }

  @Test
  public void damagedRecordsAreReported() throws IOException {
    write(0, games(1, 2500, CALM));
    Files.writeString(file(1), "broken");
    assertThrows(IOException.class, () -> fit(ranks(quick())));
    assertTrue(Files.exists(file(0)));
  }
}
