package com.epsilon.agent.play;

import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.runtime.DecisionInferenceIngress;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.DrawOrder;
import com.epsilon.mahjong.engine.FullView;
import com.epsilon.mahjong.engine.RoundEnd;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.rules.TableState;
import com.epsilon.mahjong.util.SeedMixer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Queue;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.LockSupport;
import java.util.function.Supplier;
import org.testng.Assert;
import org.testng.annotations.AfterClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/**
 * 卓のコア（{@link TableLoop}）のテスト。結果は種と打ち手だけで決まり、ワーカーの数、同時に進める半荘の数、打ち手がその場で答えるか
 * 束ねて答えるかには依らない。束は受付の区分ごとに分かれ、上限を超えない。フックは半荘ごとに決まった順で、
 * 一度に 1 つのスレッドから呼ばれる。
 */
public class TableLoopTest {
  private static final int GAMES = 6;
  private static final long RUN_SEED = 77L, ITERATION_SEED = 991L, BASE = 5_000L;

  /** 束ねて答える打ち手が答えを返すスレッド。 */
  private static final ExecutorService ANSWERS =
      Executors.newFixedThreadPool(
          3,
          task -> {
            Thread thread = new Thread(task, "table-test-answer");
            thread.setDaemon(true);
            return thread;
          });

  @AfterClass(alwaysRun = true)
  public void stopAnswers() {
    ANSWERS.shutdownNow();
  }

  private static double unit(long bits) {
    return (bits >>> 11) * 0x1.0p-53;
  }

  /** 観測の合法手と席だけから、打ち手の分布（one-hot でない）を書く。 */
  private static void answer(Query query) {
    int n = query.legalCount();
    float[] sigma = new float[n];
    for (int a = 0; a < n; a++) {
      long bits = SeedMixer.mix64(query.legal()[a] * 31L + query.seat());
      sigma[a] = (float) (0.05 + unit(bits) * unit(bits * 7));
    }
    query.sigma = sigma;
  }

  /** 受付の区分。合法手が 6 つを超えれば 1、それ以外は 0。 */
  private static int admissionOf(int legalActions) {
    return legalActions > 6 ? 1 : 0;
  }

  /** 区分ごとの束の上限。区分 0 は 3 つ、区分 1 は 5 つまで。 */
  private static int limitOf(int admission) {
    return admission == 0 ? 3 : 5;
  }

  /** その場で答える席。 */
  static class InlineSeat implements TableSeat {
    @Override
    public boolean inline() {
      return true;
    }

    @Override
    public void evaluateInline(Query query) {
      answer(query);
    }

    @Override
    public int admission(Observation observation) {
      return admissionOf(observation.legalActions());
    }
  }

  /** 束ねて受け取り、別のスレッドで少し遅れて答える席。束の区分と大きさが守られているかを確かめる。 */
  static final class BatchedSeat implements TableSeat {
    final Queue<String> violations;
    final AtomicLong batches = new AtomicLong(), rows = new AtomicLong();
    final AtomicInteger largest = new AtomicInteger();

    BatchedSeat(Queue<String> violations) {
      this.violations = violations;
    }

    @Override
    public boolean inline() {
      return false;
    }

    @Override
    public int admission(Observation observation) {
      return admissionOf(observation.legalActions());
    }

    @Override
    public int maxBatch(int admission) {
      return limitOf(admission);
    }

    @Override
    public CompletableFuture<Void> submit(List<Query> batch, DecisionInferenceIngress ingress) {
      int admission = batch.get(0).admission();
      if (batch.size() > limitOf(admission))
        violations.add("batch of " + batch.size() + " in class " + admission);
      for (Query query : batch) {
        if (query.admission() != admission)
          violations.add("classes " + admission + " and " + query.admission() + " in one batch");
        if (query.admission() != admissionOf(query.legalCount()))
          violations.add("class of " + query.legalCount() + " actions");
      }
      batches.incrementAndGet();
      rows.addAndGet(batch.size());
      largest.accumulateAndGet(batch.size(), Math::max);
      long delay = SeedMixer.mix64(batch.get(0).wall() * 131 + batch.size()) & 0xffff;
      return CompletableFuture.runAsync(
          () -> {
            LockSupport.parkNanos(delay);
            for (Query query : batch) answer(query);
          },
          ANSWERS);
    }
  }

  /** 半荘ごとの半荘の観測の要約。判断と選んだ手、局末の点数の移動、終局の点数をハッシュに混ぜる。 */
  static final class Digests implements GameObserver {
    final Map<Long, long[]> games = new ConcurrentHashMap<>();
    final Map<Long, long[]> deals = new ConcurrentHashMap<>();

    /** 判断ごとに観測が受け取った手の行動の番号（キーは半荘・判断 ID・判断の位置）。 */
    final Map<String, Integer> choices = new ConcurrentHashMap<>();

    private long[] of(long gameId) {
      return games.computeIfAbsent(gameId, key -> new long[] {key});
    }

    private static void mix(long[] state, long value) {
      state[0] = SeedMixer.mix64(state[0] ^ SeedMixer.mix64(value));
    }

    @Override
    public void gameEnded(GameKey game, TableState last) {
      long[] state = of(game.wall());
      for (int seat = 0; seat < 4; seat++) mix(state, last.score(seat));
    }

    @Override
    public void decided(GameKey game, SeatView view, Decisions decisions, int slot, int choice) {
      long[] state = of(game.wall());
      mix(state, decisions.id(slot));
      mix(state, decisions.legal(slot, choice));
      choices.put(
          game.wall() + ":" + decisions.id(slot) + ":" + slot, decisions.legal(slot, choice));
    }

    @Override
    public void advanced(GameKey game, FullView full) {
      // 最初の配牌（牌山の要約）を控える
      deals.computeIfAbsent(
          game.wall(),
          key -> {
            long[] deal = {key};
            for (int seat = 0; seat < 4; seat++)
              for (int kind = 0; kind < 34; kind++)
                mix(deal, full.seat(seat).count(kind) * 64L + kind);
            mix(deal, full.seat(0).indicator(0));
            return deal;
          });
    }

    @Override
    public void roundEnded(GameKey game, FullView full, RoundEnd end) {
      long[] state = of(game.wall());
      for (int seat = 0; seat < 4; seat++) mix(state, end.delta(seat));
    }

    Map<Long, Long> snapshot() {
      Map<Long, Long> result = new TreeMap<>();
      games.forEach((id, state) -> result.put(id, state[0]));
      return result;
    }
  }

  /** 半荘ごとに、処理の順と問い合わせの中身を確かめる。 */
  static final class Hooks implements TableHooks {
    final Queue<String> violations = new ConcurrentLinkedQueue<>();
    final Map<String, Integer> choices = new ConcurrentHashMap<>();
    final AtomicLong games = new AtomicLong(), rounds = new AtomicLong();
    final AtomicLong queries = new AtomicLong(), forced = new AtomicLong();

    @Override
    public RunHooks forGame(GameKey game) {
      games.incrementAndGet();
      return new RunHooks() {
        final AtomicBoolean inside = new AtomicBoolean();
        boolean atBoundary, ended;

        private void enter(String hook) {
          if (!inside.compareAndSet(false, true)) violations.add(hook + " overlaps another hook");
          String thread = Thread.currentThread().getName();
          if (!thread.startsWith("table-adv-")) violations.add(hook + " on " + thread);
        }

        @Override
        public void boundary(Run run) {
          enter("boundary");
          if (atBoundary || ended) violations.add("unexpected boundary at " + run);
          atBoundary = true;
          inside.set(false);
        }

        @Override
        public void decided(Run run, Decisions decisions, int[] chosen) {
          enter("decided");
          if (!atBoundary) violations.add("decided before boundary at " + run);
          atBoundary = false;
          for (int slot = 0; slot < decisions.size(); slot++) {
            int count = decisions.legalCount(slot);
            Query query = run.query(slot);
            if ((count == 1) != (query == null)) violations.add("wrong query at " + run);
            if (query == null) {
              forced.incrementAndGet();
            } else {
              queries.incrementAndGet();
              if (query.sigma == null) violations.add("decided before the answer at " + run);
              if (query.legalCount() != count || query.seat() != decisions.seat(slot))
                violations.add("observation and decision disagree at " + run);
            }
            choices.put(
                game.wall() + ":" + decisions.id(slot) + ":" + slot,
                decisions.legal(slot, chosen[slot]));
          }
          inside.set(false);
        }

        @Override
        public void roundEnded(Run run, RoundEnd end, boolean gameEnded) {
          enter("roundEnded");
          if (atBoundary || ended) violations.add("unexpected round end at " + run);
          rounds.incrementAndGet();
          ended = gameEnded;
          inside.set(false);
        }
      };
    }
  }

  record Played(TableLoop.Result result, Hooks hooks, Digests digests, List<BatchedSeat> batched) {}

  /** @param inline 席ごとに、その場で答えるなら true */
  private static Played play(int workers, int activeGames, boolean[] inline, long runSeed) {
    Queue<String> violations = new ConcurrentLinkedQueue<>();
    List<BatchedSeat> batched = new ArrayList<>();
    List<TableSeat> seats = new ArrayList<>();
    for (boolean each : inline) {
      if (each) {
        seats.add(new InlineSeat());
      } else {
        var seat = new BatchedSeat(violations);
        batched.add(seat);
        seats.add(seat);
      }
    }
    List<Long> ids = new ArrayList<>();
    for (int game = 0; game < GAMES; game++) ids.add(BASE + game);
    var hooks = new Hooks();
    var digests = new Digests();
    var seating = List.copyOf(seats);
    TableLoop.Result result;
    try (var table = new TableLoop(new TableSettings(activeGames, workers, 200L))) {
      result =
          table.play(
              new TablePlan(
                  TENHOU_4P,
                  runSeed,
                  ITERATION_SEED,
                  GameKey.onePerWall(ids),
                  DrawOrder.SEAT_STREAMS,
                  game -> seating,
                  digests),
              hooks);
    }
    hooks.violations.addAll(violations);
    return new Played(result, hooks, digests, batched);
  }

  private static final boolean[] INLINE = {true, true, true, true},
      BATCHED = {false, false, false, false};
  private static final boolean[] MIXED = {true, false, true, false};

  private static void assertSame(Played actual, Played expected, String label) {
    Assert.assertEquals(
        actual.digests().snapshot(), expected.digests().snapshot(), label + " games");
    Assert.assertEquals(actual.result().games(), expected.result().games(), label);
    Assert.assertEquals(actual.result().rounds(), expected.result().rounds(), label);
    Assert.assertEquals(
        actual.result().queriedDecisions(), expected.result().queriedDecisions(), label);
    Assert.assertEquals(
        actual.result().forcedDecisions(), expected.result().forcedDecisions(), label);
  }

  private static void assertConsistent(Played played) {
    Hooks hooks = played.hooks();
    TableLoop.Result result = played.result();
    Assert.assertTrue(hooks.violations.isEmpty(), String.join("\n", hooks.violations));
    Assert.assertEquals(result.games(), GAMES);
    Assert.assertEquals(hooks.games.get(), GAMES);
    Assert.assertEquals(played.digests().snapshot().size(), GAMES);
    Assert.assertEquals(result.rounds(), hooks.rounds.get());
    Assert.assertTrue(result.rounds() >= GAMES, "rounds " + result.rounds());
    Assert.assertEquals(result.queriedDecisions(), hooks.queries.get());
    Assert.assertEquals(result.forcedDecisions(), hooks.forced.get());
    Assert.assertEquals(played.digests().choices, hooks.choices);
    for (BatchedSeat seat : played.batched()) {
      Assert.assertTrue(seat.batches.get() > 0, "a batched seat answered no batch");
      Assert.assertTrue(seat.largest.get() <= 5, "largest " + seat.largest.get());
    }
    long batchedRows = played.batched().stream().mapToLong(seat -> seat.rows.get()).sum();
    if (played.batched().size() == BATCHED.length) {
      Assert.assertEquals(batchedRows, result.queriedDecisions());
    }
  }

  @Test(timeOut = 600_000)
  public void resultsDoNotDependOnWorkersOrBatching() {
    Played reference = play(1, 1, INLINE, RUN_SEED);
    assertConsistent(reference);
    // 同じ種から引いた手と局末・終局の点数を、牌山ごとのハッシュで確かめる。
    Assert.assertEquals(
        reference.digests().snapshot(),
        Map.of(
            5000L, -4133594326860517479L,
            5001L, -3503113844297047660L,
            5002L, -6405003167148699546L,
            5003L, 8793023945978121912L,
            5004L, -7075834283777955874L,
            5005L, -6939611847546614778L));
    Played wide = play(4, 6, BATCHED, RUN_SEED);
    assertConsistent(wide);
    assertSame(wide, reference, "4 workers, batched");
    Played mixed = play(3, 16, MIXED, RUN_SEED);
    assertConsistent(mixed);
    assertSame(mixed, reference, "3 workers, mixed");
    // 同じ設定で 2 回目を回しても同じ
    assertSame(play(4, 6, BATCHED, RUN_SEED), reference, "again");
    // 種を変えると牌山も半荘も変わる
    Played other = play(2, 4, INLINE, RUN_SEED + 1);
    assertConsistent(other);
    Map<Long, Long> first = reference.digests().snapshot(), second = other.digests().snapshot();
    for (long id : first.keySet()) {
      Assert.assertNotEquals(second.get(id), first.get(id), "game " + id);
      Assert.assertFalse(
          Arrays.equals(other.digests().deals.get(id), reference.digests().deals.get(id)),
          "deal " + id);
    }
  }

  /** 打っている途中で閉じると、残りの半荘を待ち続けずに、例外で終わる。 */
  @Test(timeOut = 300_000)
  public void closingWhilePlayingEndsTheGames() {
    var table = new TableLoop(new TableSettings(2, 2, 200L));
    var calls = new AtomicLong();
    TableSeat closing =
        new InlineSeat() {
          @Override
          public void evaluateInline(Query query) {
            if (calls.incrementAndGet() == 50) table.close();
            super.evaluateInline(query);
          }
        };
    List<TableSeat> seats = List.of(closing, new InlineSeat(), new InlineSeat(), new InlineSeat());
    var plan =
        new TablePlan(
            TENHOU_4P,
            RUN_SEED,
            ITERATION_SEED,
            GameKey.onePerWall(List.of(BASE, BASE + 1, BASE + 2, BASE + 3)),
            DrawOrder.SEAT_STREAMS,
            id -> seats,
            null);
    Assert.expectThrows(RejectedExecutionException.class, () -> table.play(plan, TableHooks.PLAIN));
  }

  /** 打ち手が失敗すると卓を止め、同じ例外をそのまま投げる。卓はその後も使える。 */
  @Test(timeOut = 300_000)
  public void seatFailureStopsTheTableAndTheLoopStaysUsable() {
    var failure = new IllegalStateException("seat failed");
    var calls = new AtomicLong();
    TableSeat failing =
        new InlineSeat() {
          @Override
          public void evaluateInline(Query query) {
            if (calls.incrementAndGet() == 200) throw failure;
            super.evaluateInline(query);
          }
        };
    List<TableSeat> seats = List.of(failing, new InlineSeat(), new InlineSeat(), new InlineSeat());
    List<Long> ids = List.of(BASE, BASE + 1, BASE + 2);
    List<GameKey> games = GameKey.onePerWall(ids);
    try (var table = new TableLoop(new TableSettings(3, 2, 200L))) {
      try {
        table.play(
            new TablePlan(
                TENHOU_4P,
                RUN_SEED,
                ITERATION_SEED,
                games,
                DrawOrder.SEAT_STREAMS,
                id -> seats,
                null),
            TableHooks.PLAIN);
        Assert.fail("the failure did not stop the table");
      } catch (IllegalStateException thrown) {
        Assert.assertSame(thrown, failure);
      }
      List<TableSeat> healthy =
          List.of(new InlineSeat(), new InlineSeat(), new InlineSeat(), new InlineSeat());
      TableLoop.Result result =
          table.play(
              new TablePlan(
                  TENHOU_4P,
                  RUN_SEED,
                  ITERATION_SEED,
                  games,
                  DrawOrder.SEAT_STREAMS,
                  id -> healthy,
                  null),
              TableHooks.PLAIN);
      Assert.assertEquals(result.games(), ids.size());
    }
  }

  /** バッチで答える席が、その場で投げる前に予約をどう扱ったか。 */
  enum Reservation {
    /** 受け取らずに返した。 */
    ABORTED,
    /** 受け取ってから返した。 */
    RELEASED,
    /** 受け取って実行先へ渡した。 */
    MOVED,
    /** 触っていない。 */
    UNTOUCHED
  }

  /** バッチにその場で答える席。決めた回のバッチでは、予約を扱ってからその場で投げる。取った予約と返した予約を数える。 */
  static final class ThrowingSeat implements TableSeat {
    final Reservation reservation;
    final RuntimeException failure;
    final int failAt;
    int submits, acquired, released;

    ThrowingSeat(Reservation reservation, RuntimeException failure, int failAt) {
      this.reservation = reservation;
      this.failure = failure;
      this.failAt = failAt;
    }

    @Override
    public boolean inline() {
      return false;
    }

    @Override
    public int admission(Observation observation) {
      return 0;
    }

    @Override
    public DecisionInferenceIngress.Attempt tryAcquireIngress(int admission) {
      acquired++;
      return DecisionInferenceIngress.Attempt.acquired(
          new DecisionInferenceIngress(this, null, () -> released++));
    }

    @Override
    public CompletableFuture<Void> submit(List<Query> batch, DecisionInferenceIngress ingress) {
      if (++submits == failAt) {
        switch (reservation) {
          case ABORTED -> ingress.abort();
          case RELEASED -> ingress.handoff(this).release();
          case MOVED -> ingress.handoff(this).move();
          case UNTOUCHED -> {}
        }
        throw failure;
      }
      ingress.handoff(this).release();
      for (Query query : batch) answer(query);
      return CompletableFuture.completedFuture(null);
    }
  }

  /** 卓を別のスレッドで打ち、時間の内に戻らなければ失敗にする（戻らない卓にテストのスレッドを取られない）。 */
  private static <T> T within(int seconds, Supplier<T> body) {
    var result = new CompletableFuture<T>();
    Thread thread =
        new Thread(
            () -> {
              try {
                result.complete(body.get());
              } catch (Throwable failure) {
                result.completeExceptionally(failure);
              }
            },
            "table-test-driver");
    thread.setDaemon(true);
    thread.start();
    try {
      return result.get(seconds, TimeUnit.SECONDS);
    } catch (TimeoutException hung) {
      throw new AssertionError("The table did not return within " + seconds + " s");
    } catch (InterruptedException | ExecutionException failed) {
      throw new AssertionError(failed);
    }
  }

  @DataProvider
  public Object[][] reservations() {
    return Arrays.stream(Reservation.values())
        .map(each -> new Object[] {each})
        .toArray(Object[][]::new);
  }

  /**
   * バッチで答える席がその場で投げると、卓は止まって同じ例外のまま投げる。席が予約を返すか受け取った後でも、卓は待ち続けない。席が
   * 触っていない予約は卓が返す。卓はその後も使える。
   */
  @Test(dataProvider = "reservations")
  public void aSeatThatThrowsFromSubmitStopsTheTable(Reservation reservation) {
    var failure = new IllegalStateException("submit failed");
    var failing = new ThrowingSeat(reservation, failure, 20);
    List<TableSeat> seats = List.of(failing, new InlineSeat(), new InlineSeat(), new InlineSeat());
    List<Long> ids = List.of(BASE, BASE + 1, BASE + 2);
    List<GameKey> games = GameKey.onePerWall(ids);
    try (var table = new TableLoop(new TableSettings(3, 2, 200L))) {
      Throwable thrown =
          within(
              120,
              () -> {
                try {
                  table.play(
                      new TablePlan(
                          TENHOU_4P,
                          RUN_SEED,
                          ITERATION_SEED,
                          games,
                          DrawOrder.SEAT_STREAMS,
                          id -> seats,
                          null),
                      TableHooks.PLAIN);
                  return null;
                } catch (RuntimeException | Error stopped) {
                  return stopped;
                }
              });
      Assert.assertSame(thrown, failure);
      Assert.assertEquals(
          failing.released, failing.acquired - (reservation == Reservation.MOVED ? 1 : 0));
      List<TableSeat> healthy =
          List.of(new InlineSeat(), new InlineSeat(), new InlineSeat(), new InlineSeat());
      TableLoop.Result result =
          table.play(
              new TablePlan(
                  TENHOU_4P,
                  RUN_SEED,
                  ITERATION_SEED,
                  games,
                  DrawOrder.SEAT_STREAMS,
                  id -> healthy,
                  null),
              TableHooks.PLAIN);
      Assert.assertEquals(result.games(), ids.size());
    }
  }
}
