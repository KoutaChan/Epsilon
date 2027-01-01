package com.epsilon.prism.train.collect;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertThrows;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.grp.GrpField;
import com.epsilon.grp.GrpNetwork;
import com.epsilon.grp.GrpShape;
import com.epsilon.grp.GrpTensor;
import com.epsilon.grp.train.GameRecord;
import com.epsilon.grp.train.GameRecordCodec;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Resources;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.train.compare.CohortFile;
import com.epsilon.prism.train.rank.GrpEnsemble;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicIntegerArray;
import java.util.concurrent.locks.LockSupport;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class CollectorTest {
  /** どの牌山でも、局がいくつか終わる推論の回数。 */
  private static final int CALLS = 5000;

  private static Collector.Plan plan(Variant variant) {
    var settings =
        Tables.settings(
            3,
            16,
            6,
            """
            streams = 1
            sharedStreams = 3
            sampling.depth = 1
            worth.offer = 1.0
            worth.trust = 0.0
            """);
    return new Collector.Plan(variant, Tables.reward(variant), 13, settings, 257, 2, .25, 1, true);
  }

  private static class Fake implements Policies {
    private final Inference policy;
    private final int count;
    private final AtomicIntegerArray versions = new AtomicIntegerArray(2 * 3);
    final AtomicIntegerArray calls = new AtomicIntegerArray(3);
    final List<Integer> read = new ArrayList<>();
    private final Set<Integer> networks = new HashSet<>();
    boolean closed;

    Fake(Variant variant, int count) {
      this.count = count;
      policy = Tables.network(variant);
    }

    @Override
    public int read(PolicyCheckpoint checkpoint) throws IOException {
      read.add(Integer.parseInt(checkpoint.directory().getFileName().toString()));
      return count;
    }

    @Override
    public void publish(int slot, int stream) {
      versions.set(slot * 3 + stream, read.getLast());
    }

    @Override
    public List<Inference> ports(int slot, int stream, int network) {
      networks.add(network);
      assertEquals(network, (stream + 1) % count);
      return List.of(
          (words, learners, map, answers) -> {
            int version = versions.get(slot * 3 + stream);
            calls.incrementAndGet(version);
            infer(network, version, words, learners, map, answers);
            assertEquals(versions.get(slot * 3 + stream), version);
          });
    }

    void infer(
        int network,
        int version,
        long[][] words,
        boolean[] learners,
        Projection map,
        Answers answers)
        throws Exception {
      policy.infer(words, learners, map, answers);
    }

    @Override
    public void close() {
      closed = true;
    }
  }

  @DataProvider
  public Object[] networkCounts() {
    return new Integer[] {1, 2, 3};
  }

  @Test(timeOut = 30000, dataProvider = "networkCounts")
  public void aSharedCollectorWaitsForPublicationSwitchesPoliciesAndFlushesOnStop(int networks)
      throws Exception {
    for (var variant : Variant.values()) {
      var root = Files.createTempDirectory("collect-run");
      try {
        var run = new TrainingRun(root);
        run.create();
        var plan = plan(variant);
        var fake = new Fake(variant, networks);
        var collector = new Collector(run, plan, () -> fake);
        var polls = new AtomicInteger();
        collector.run(
            () -> {
              try {
                int poll = polls.incrementAndGet();
                if (poll == 2) {
                  assertTrue(fake.read.isEmpty());
                  Files.createFile(run.hold());
                  run.snapshots().publish(0, dir -> {});
                }
                if (poll == 4) {
                  assertTrue(fake.read.isEmpty());
                  Files.delete(run.hold());
                }
                if (fake.read.size() == 1 && !run.comparisons().arrived().isEmpty()) {
                  var shape = new GrpShape(variant, Set.of(GrpField.SCORE), 4, false);
                  int size = GrpTensor.starts(shape)[GrpTensor.values().length];
                  var model = GrpNetwork.of(shape, new float[size]);
                  run.ranks().publish(0, new GrpEnsemble(List.of(model))::write);
                  run.snapshots().publish(1, dir -> {});
                }
                if (fake.read.size() == 2
                    && fake.calls.get(1) > 0
                    && run.snapshots().latest() == 1) {
                  run.snapshots().publish(2, dir -> {});
                }
                return fake.calls.get(2) >= CALLS && !run.games().arrived().isEmpty();
              } catch (IOException failure) {
                throw new AssertionError(failure);
              }
            });
        assertEquals(fake.read, List.of(0, 1, 2));
        assertEquals(fake.networks.size(), networks);
        for (int i = 0; i < fake.calls.length(); i++) assertTrue(fake.calls.get(i) > 0);
        assertTrue(fake.closed);
        checkFiles(run, plan);
      } finally {
        DurableFiles.delete(root);
      }
    }
  }

  private static void checkFiles(TrainingRun run, Collector.Plan plan) throws IOException {
    var records = run.games().arrived();
    assertFalse(records.isEmpty());
    var walls = new HashSet<Long>();
    for (var path : records) {
      var games = GameRecordCodec.read(path);
      assertEquals(games.variant(), plan.variant());
      assertFalse(games.games().isEmpty());
      assertTrue(games.games().size() <= plan.games());
      for (var game : games.games()) assertTrue(walls.add(game.gameId()));
    }
    int whole = 0;
    boolean standing = false;
    boolean fitted = false;
    var files = run.comparisons().arrived();
    try (var cohort = new CohortFile()) {
      for (var path : files) {
        cohort.read(path);
        assertTrue(cohort.size() > 0 && cohort.size() < 2 * plan.cohort());
        if (cohort.size() >= plan.cohort()) whole++;
        for (int i = 0; i < cohort.size(); i++) {
          var x = cohort.get(i);
          float first = x.ranks()[0];
          if (first == 0 || first == 1) standing = true;
          else {
            assertEquals(first, 1f / plan.variant().seats(), 1e-6);
            fitted = true;
          }
        }
      }
    }
    assertTrue(standing && fitted);
    assertTrue(whole > 0 && files.size() - whole <= 1);
    assertTrue(files.stream().anyMatch(path -> path.toString().endsWith("-1-0-0.bin")));
  }

  @Test
  public void completedGamesAreWrittenInGroupsWithTheRemainderOnlyAtShutdown() throws IOException {
    var root = Files.createTempDirectory("collect-games");
    try (var resources = new Resources()) {
      var run = new TrainingRun(root);
      run.create();
      var variant = Variant.TENHOU_3P;
      var plan = plan(variant);
      var output = new CollectionFiles(run, plan, 0);
      var progress = Tables.progress(variant, plan.settings());
      var members = List.of(member(progress, resources));
      for (int i = 0; i <= plan.games(); i++)
        progress.add(new GameRecord(variant, i, List.of(), new int[variant.seats()]));
      output.flush(members, 0, false);
      var whole = run.games().arrived();
      assertEquals(whole.size(), 1);
      assertEquals(GameRecordCodec.read(whole.getFirst()).games().size(), plan.games());
      output.flush(members, 0, true);
      var tail = new ArrayList<>(run.games().arrived());
      tail.removeAll(whole);
      assertEquals(tail.size(), 1);
      assertEquals(GameRecordCodec.read(tail.getFirst()).games().size(), 1);
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test(timeOut = 10000)
  public void aHoldDuringTheFirstLoadStopsInferenceBeforeTheFirstGame() throws Exception {
    var root = Files.createTempDirectory("collect-held");
    try {
      var run = new TrainingRun(root);
      run.create();
      run.snapshots().publish(0, dir -> {});
      var variant = Variant.TENHOU_4P;
      var requested = new CountDownLatch(1);
      var fake =
          new Fake(variant, 1) {
            @Override
            public int read(PolicyCheckpoint checkpoint) throws IOException {
              int networks = super.read(checkpoint);
              Files.createFile(run.hold());
              return networks;
            }

            @Override
            void infer(
                int network,
                int version,
                long[][] words,
                boolean[] learners,
                Projection map,
                Answers answers)
                throws Exception {
              requested.countDown();
              super.infer(network, version, words, learners, map, answers);
            }
          };
      var collector = new Collector(run, plan(variant), () -> fake);
      collector.run(
          () -> {
            if (!Files.exists(run.hold())) return false;
            try {
              assertFalse(requested.await(100, TimeUnit.MILLISECONDS));
              return true;
            } catch (InterruptedException failure) {
              throw new AssertionError(failure);
            }
          });
      assertTrue(fake.closed);
    } finally {
      DurableFiles.delete(root);
    }
  }

  private static Member member(Progress progress, Resources resources) {
    return new Member(progress, new Fake(Variant.TENHOU_3P, 1), 0, new int[] {0}, 1, resources);
  }

  /** 1 本目のネットワークが方策 0 の局を終えられない間も、ほかは最新の方策に替わる。 */
  @Test(timeOut = 20000)
  public void aBusyNetworkKeepsItsPolicyWhileTheOthersMoveOn() throws Exception {
    var root = Files.createTempDirectory("collect-busy");
    try {
      var run = new TrainingRun(root);
      run.create();
      run.snapshots().publish(0, dir -> {});
      var variant = Variant.TENHOU_4P;
      var blocked = new CountDownLatch(1);
      var release = new CountDownLatch(1);
      var newest = new CountDownLatch(1);
      var fake =
          new Fake(variant, 2) {
            @Override
            void infer(
                int network,
                int version,
                long[][] words,
                boolean[] learners,
                Projection map,
                Answers answers)
                throws Exception {
              if (network == 0 && version == 0) {
                blocked.countDown();
                release.await();
              }
              if (version == 2) {
                assertEquals(network, release.getCount() > 0 ? 1 : network);
                newest.countDown();
              }
              super.infer(network, version, words, learners, map, answers);
            }
          };
      var collector = new Collector(run, plan(variant), () -> fake);
      var finished = new AtomicInteger();
      collector.run(
          () -> {
            try {
              int latest = run.snapshots().latest();
              if (blocked.getCount() == 0 && latest < 2 && fake.read.getLast() == latest) {
                run.snapshots().publish(latest + 1, dir -> {});
              }
              if (newest.getCount() > 0) return false;
              release.countDown();
              return finished.incrementAndGet() > 1;
            } catch (IOException failure) {
              throw new AssertionError(failure);
            }
          });
      assertEquals(fake.read, List.of(0, 1, 2));
    } finally {
      DurableFiles.delete(root);
    }
  }

  /** 休ませている間に公開された方策へは、すぐに再開の合図が来ても、再開する前に替わる。 */
  @Test(timeOut = 10000)
  public void aPolicyPublishedDuringAHoldIsInPlaceBeforeCollectionResumes() throws Exception {
    var root = Files.createTempDirectory("collect-resume");
    try {
      var run = new TrainingRun(root);
      run.create();
      run.snapshots().publish(0, dir -> {});
      var plan = plan(Variant.TENHOU_4P);
      var fake =
          new Fake(Variant.TENHOU_4P, 1) {
            @Override
            public int read(PolicyCheckpoint checkpoint) throws IOException {
              int before = calls.get(0);
              if (before > 0) LockSupport.parkNanos(TimeUnit.MILLISECONDS.toNanos(50));
              // 休む合図の直前に決めた推論は、合図の後にもスレッドごとに 1 回まで出る。
              assertTrue(calls.get(0) - before <= plan.settings().workers());
              return super.read(checkpoint);
            }
          };
      var collector = new Collector(run, plan, () -> fake);
      collector.run(
          () -> {
            try {
              if (Files.exists(run.hold())) {
                run.snapshots().publish(1, dir -> {});
                Files.delete(run.hold());
              } else if (fake.calls.get(0) > 0 && run.snapshots().latest() == 0) {
                Files.createFile(run.hold());
              }
              return fake.calls.get(1) > 0;
            } catch (IOException failure) {
              throw new AssertionError(failure);
            }
          });
      assertEquals(fake.read, List.of(0, 1));
    } finally {
      DurableFiles.delete(root);
    }
  }

  /** 牌山は設定の種から決まり、再開した後は前と違う山になる。 */
  @Test(timeOut = 30000)
  public void wallsFollowTheSeedAndNeverRepeatAfterARestart() throws Exception {
    var roots = new ArrayList<Path>();
    try {
      var walls = new ArrayList<Set<Long>>();
      for (int i = 0; i < 2; i++) {
        var root = Files.createTempDirectory("collect-walls");
        roots.add(root);
        var run = new TrainingRun(root);
        run.create();
        run.snapshots().publish(0, dir -> {});
        walls.add(play(run));
        walls.add(play(run));
      }
      assertFalse(Collections.disjoint(walls.get(0), walls.get(2)));
      assertFalse(Collections.disjoint(walls.get(1), walls.get(3)));
      assertTrue(Collections.disjoint(walls.get(0), walls.get(1)));
    } finally {
      for (var root : roots) DurableFiles.delete(root);
    }
  }

  /** 半荘がいくつか終わるまで打ち、その牌山を返す。 */
  private static Set<Long> play(TrainingRun run) throws Exception {
    var earlier = run.games().arrived();
    var fake = new Fake(Variant.TENHOU_3P, 1);
    new Collector(run, plan(Variant.TENHOU_3P), () -> fake).run(() -> fake.calls.get(0) >= CALLS);
    var walls = new HashSet<Long>();
    for (var path : run.games().arrived()) {
      if (earlier.contains(path)) continue;
      for (var game : GameRecordCodec.read(path).games()) walls.add(game.gameId());
    }
    return walls;
  }

  @Test(timeOut = 10000)
  public void aWorkerFailureStopsTheCollectorAndClosesInference() throws Exception {
    var root = Files.createTempDirectory("collect-fail");
    try {
      var run = new TrainingRun(root);
      run.create();
      run.snapshots().publish(0, dir -> {});
      var variant = Variant.TENHOU_4P;
      var fake =
          new Fake(variant, 1) {
            @Override
            void infer(
                int network,
                int version,
                long[][] words,
                boolean[] learners,
                Projection map,
                Answers answers)
                throws Exception {
              throw new IOException("Inference interrupted");
            }
          };
      var collector = new Collector(run, plan(variant), () -> fake);
      assertThrows(ExecutionException.class, () -> collector.run(() -> false));
      assertTrue(fake.closed);
    } finally {
      DurableFiles.delete(root);
    }
  }
}
