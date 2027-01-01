package com.epsilon.prism.train;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertSame;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.prism.train.compare.CohortFile;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Kind;
import com.epsilon.prism.train.replay.ReplayBuffer;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CompletionException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.IntStream;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/** 用意した歩は、用意の速さに依らずいつも同じ並びで、止めて続けても変わらない。 */
public class BatchPlannerTest {

  private static final int NETWORKS = 3;
  private static final int ROWS = 16;
  private static final int BLOCK_ROWS = BatchPlanner.BLOCK * ROWS;

  private static final TrainingSettings SETTINGS =
      TrainingSettingsTest.read(
          """
          network.networks = 3
          update.rows = 16
          objective.finishUntil = 256
          schedule.until = 560
          replay.first = 1
          replay.room = 1.0
          """);

  /** 1 本のネットワークの 1 歩。比較は id で表す。 */
  private record Step(List<Integer> ids, boolean[] fresh, float[] weights, double finish) {}

  private Path root;

  @BeforeMethod
  public void create() throws IOException {
    root = Files.createTempDirectory("planner");
  }

  @AfterMethod
  public void delete() throws IOException {
    DurableFiles.delete(root);
  }

  /** 比較の番号は、イベントの数の欄に置く。 */
  private static Comparison comparison(int id) {
    var ranks = new float[] {.5f, .5f, 0, 0, 0, .2f, .3f, .5f};
    var kind = id % 2 == 0 ? Kind.DISCARD : Kind.RESPONSE;
    return new Comparison(new long[64], 3, id, kind, 0, 1, new byte[] {0, 2}, ranks, new byte[6]);
  }

  /** blocks 回だけ引ける比較を入れた置き場。 */
  private ReplayBuffer buffer(String name, int blocks) throws IOException {
    Path directory = Files.createDirectory(root.resolve(name));
    var buffer = new ReplayBuffer(directory, SETTINGS.replay(), NETWORKS, 4);
    for (int i = 0; i < blocks; i++) {
      Path arrived = root.resolve("arrived");
      List<Comparison> rows =
          IntStream.range(i * BLOCK_ROWS, (i + 1) * BLOCK_ROWS)
              .mapToObj(BatchPlannerTest::comparison)
              .toList();
      CohortFile.write(arrived, 4, rows);
      buffer.receive(arrived);
    }
    return buffer;
  }

  private static Step encode(
      List<Comparison> rows, boolean[] fresh, float[] weights, double finish) {
    return new Step(rows.stream().map(Comparison::events).toList(), fresh, weights, finish);
  }

  private static BatchPlanner<Step> planner(ReplayBuffer buffer) {
    return planner(buffer, BatchPlannerTest::encode);
  }

  private static BatchPlanner<Step> planner(
      ReplayBuffer buffer, BatchPlanner.Encoder<Step> encoder) {
    var schedule = new Schedule(SETTINGS.schedule(), ROWS);
    return new BatchPlanner<>(buffer, schedule, SETTINGS, encoder);
  }

  private static List<List<Step>> drain(BatchPlanner<Step> planner) {
    var taken = new ArrayList<List<Step>>();
    while (!planner.isEmpty()) taken.add(planner.take());
    return taken;
  }

  private static void assertSteps(List<List<Step>> actual, List<List<Step>> expected) {
    assertEquals(actual.size(), expected.size());
    for (int i = 0; i < expected.size(); i++) {
      for (int k = 0; k < NETWORKS; k++) {
        Step a = actual.get(i).get(k);
        Step b = expected.get(i).get(k);
        assertEquals(a.ids, b.ids);
        assertEquals(a.fresh, b.fresh);
        assertEquals(a.weights, b.weights);
        assertEquals(a.finish, b.finish);
      }
    }
  }

  @Test
  public void everyNetworkReadsEachComparisonOnceInItsOwnOrder() throws IOException {
    try (var buffer = buffer("run", 1);
        var planner = planner(buffer)) {
      assertTrue(planner.isEmpty() && planner.low());
      planner.fill();
      assertFalse(planner.isEmpty() || planner.low());
      planner.fill();
      List<List<Step>> steps = drain(planner);
      assertEquals(steps.size(), BatchPlanner.BLOCK, "nothing is left for a second draw");
      var orders = new ArrayList<List<Integer>>();
      for (int k = 0; k < NETWORKS; k++) {
        int network = k;
        var ids = steps.stream().flatMap(step -> step.get(network).ids.stream()).toList();
        assertEquals(ids.stream().sorted().toList(), IntStream.range(0, 128).boxed().toList());
        orders.add(ids);
      }
      assertEquals(orders.stream().distinct().count(), NETWORKS);
      for (List<Step> step : steps) {
        for (Step each : step) {
          assertEquals(each.weights.length, ROWS);
          assertEquals(each.fresh, allTrue());
          assertEquals(each.finish, SETTINGS.objective().finish());
        }
      }
    }
  }

  private static boolean[] allTrue() {
    var fresh = new boolean[ROWS];
    Arrays.fill(fresh, true);
    return fresh;
  }

  @Test
  public void aStoppedPlannerContinuesWithTheSameSteps() throws IOException {
    List<List<Step>> expected = new ArrayList<>();
    try (var buffer = buffer("whole", 6);
        var planner = planner(buffer)) {
      for (int i = 0; i < 4; i++) {
        planner.fill();
        expected.addAll(drain(planner));
      }
    }
    var state = new ByteArrayOutputStream();
    var actual = new ArrayList<List<Step>>();
    try (var buffer = buffer("stopped", 6);
        var planner = planner(buffer)) {
      for (int i = 0; i < 2; i++) {
        planner.fill();
        actual.addAll(drain(planner));
      }
      planner.save(new DataOutputStream(state));
    }
    try (var buffer = new ReplayBuffer(root.resolve("stopped"), SETTINGS.replay(), NETWORKS, 4);
        var planner = planner(buffer)) {
      planner.restore(new DataInputStream(new ByteArrayInputStream(state.toByteArray())));
      for (int i = 0; i < 2; i++) {
        planner.fill();
        actual.addAll(drain(planner));
      }
    }
    assertSteps(actual, expected);
    assertEquals(expected.size(), 32);
    // 終わり方の損失は、決めた行数を読んだ歩から外れる。
    for (int i = 0; i < expected.size(); i++) {
      double finish = i * ROWS < 256 ? SETTINGS.objective().finish() : 0;
      assertEquals(expected.get(i).getFirst().finish, finish);
    }
  }

  @Test
  public void theLastDrawEndsWhereTrainingEnds() throws IOException {
    try (var buffer = buffer("run", 6);
        var planner = planner(buffer)) {
      var counts = new ArrayList<Integer>();
      for (int i = 0; i < 6; i++) {
        planner.fill();
        counts.add(drain(planner).size());
      }
      assertEquals(counts, List.of(8, 8, 8, 8, 3, 0));
      assertEquals(buffer.clock(), SETTINGS.schedule().until());
    }
  }

  /** どれかの歩の用意が遅れても、先の歩の入力がメモリを使い続けない。 */
  @Test
  public void aSlowStepDoesNotLetLaterStepsPileUp() throws Exception {
    var started = new Semaphore(0);
    var slow = new CountDownLatch(1);
    var first = new AtomicBoolean(true);
    BatchPlanner.Encoder<Step> encoder =
        (rows, fresh, weights, finish) -> {
          started.release();
          if (first.getAndSet(false)) await(slow);
          return encode(rows, fresh, weights, finish);
        };
    int ahead = 5;
    try (var buffer = buffer("run", 1);
        var planner = planner(buffer, encoder)) {
      planner.fill();
      assertTrue(started.tryAcquire(ahead * NETWORKS, 30, TimeUnit.SECONDS));
      assertFalse(started.tryAcquire(100, TimeUnit.MILLISECONDS));
      slow.countDown();
      planner.take();
      assertTrue(started.tryAcquire(NETWORKS, 30, TimeUnit.SECONDS));
      assertFalse(started.tryAcquire(100, TimeUnit.MILLISECONDS));
      assertEquals(drain(planner).size(), BatchPlanner.BLOCK - 1);
    }
  }

  private static void await(CountDownLatch latch) {
    try {
      latch.await();
    } catch (InterruptedException closed) {
      Thread.currentThread().interrupt();
    }
  }

  @Test
  public void failuresReachTheCaller() throws IOException {
    var failure = new IllegalStateException("broken input");
    BatchPlanner.Encoder<Step> broken =
        (rows, fresh, weights, finish) -> {
          throw failure;
        };
    try (var buffer = buffer("run", 1);
        var planner = planner(buffer, broken)) {
      planner.fill();
      assertSame(expectThrows(CompletionException.class, planner::take).getCause(), failure);
    }
  }
}
