package com.epsilon.prism.train.replay;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertThrows;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.prism.train.compare.CohortFile;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Kind;
import com.epsilon.prism.train.run.StateFile;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.stream.IntStream;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/** 置き場の比較を、どのネットワークも決めた回数だけ、決めた間隔を空けて読む。止めて続けても、同じ比較を引く。 */
public class ReplayBufferTest {

  private static final int SEATS = 4;
  private static final long SEED = 5;

  /** 開く組が、引くたびに 1 つになる大きさ。 */
  private static final int WHOLE = ReplayBuffer.WINDOW;

  private Path directory;
  private ExecutorService workers;

  @BeforeMethod
  public void open() throws IOException {
    directory = Files.createTempDirectory("replay");
    workers = Executors.newFixedThreadPool(3);
  }

  @AfterMethod
  public void close() throws IOException {
    workers.close();
    DurableFiles.delete(directory);
  }

  private static ReplaySettings settings(
      int uses, long spacing, double stretch, double stagger, double room) {
    return new ReplaySettings(1, 1, uses, spacing, stretch, stagger, room, 100);
  }

  private static Comparison comparison(int id) {
    var ranks = new float[2 * SEATS];
    return new Comparison(
        new long[] {id}, 3, 1, Kind.DISCARD, 0, 1, new byte[] {0, 2}, ranks, new byte[6]);
  }

  private static int id(Comparison comparison) {
    return (int) comparison.observation()[0];
  }

  private void receive(ReplayBuffer buffer, List<Comparison> comparisons) throws IOException {
    Path arrived = directory.resolve("arrived");
    CohortFile.write(arrived, SEATS, comparisons);
    buffer.receive(arrived);
  }

  /** 全ての比較が同じ id の、WHOLE 件の組を足す。 */
  private void receiveWhole(ReplayBuffer buffer, int id) throws IOException {
    receive(buffer, Collections.nCopies(WHOLE, comparison(id)));
  }

  private List<Draw> draw(ReplayBuffer buffer, int count) throws IOException {
    return buffer.draw(count, SEED, workers, (network, draw) -> draw).stream()
        .map(CompletableFuture::join)
        .toList();
  }

  /** WHOLE 件を引き、ネットワークごとに、どの組を読んだかを返す。 */
  private List<Integer> drawWhole(ReplayBuffer buffer) throws IOException {
    return draw(buffer, WHOLE).stream()
        .map(
            draw -> {
              int[] ids = Arrays.stream(draw.rows()).mapToInt(ReplayBufferTest::id).toArray();
              assertEquals(Arrays.stream(ids).distinct().count(), 1);
              return ids[0];
            })
        .toList();
  }

  private boolean stored(int number) {
    return Files.exists(directory.resolve(number + ".bin"));
  }

  private static byte[] save(ReplayBuffer buffer) throws IOException {
    var bytes = new ByteArrayOutputStream();
    buffer.save(new DataOutputStream(bytes));
    return bytes.toByteArray();
  }

  private ReplayBuffer restored(ReplaySettings settings, int networks, byte[] state)
      throws IOException {
    var buffer = new ReplayBuffer(directory, settings, networks, SEATS);
    buffer.restore(new DataInputStream(new ByteArrayInputStream(state)));
    return buffer;
  }

  private static void assertSame(List<Draw> actual, List<Draw> expected) {
    for (int k = 0; k < expected.size(); k++) {
      assertEquals(actual.get(k).fresh(), expected.get(k).fresh());
      assertEquals(ids(actual.get(k)), ids(expected.get(k)));
    }
  }

  private static int[] ids(Draw draw) {
    return Arrays.stream(draw.rows()).mapToInt(ReplayBufferTest::id).toArray();
  }

  @Test
  public void everyNetworkReadsEveryComparisonTheSetNumberOfTimes() throws IOException {
    int networks = 3;
    int cohort = 192;
    int cohorts = 48;
    int count = 128;
    ReplaySettings settings = settings(3, 2000, .07, .3, 1);
    var buffer = new ReplayBuffer(directory, settings, networks, SEATS);
    int filler = cohort * cohorts;
    for (int first = 0; first < filler; first += cohort) {
      receive(
          buffer,
          IntStream.range(first, first + cohort).mapToObj(ReplayBufferTest::comparison).toList());
    }
    var uses = new int[networks][filler];
    var last = new long[networks][filler];
    long left = (long) networks * filler * settings.uses();
    for (int step = 0; left > 0; step++) {
      assertTrue(step < 5000, "comparisons are left unread: " + left);
      while (buffer.available(count, count) < count) {
        receive(buffer, Collections.nCopies(cohort, comparison(filler)));
      }
      ReplayBuffer stopped = null;
      if (step % 79 == 13) {
        stopped = buffer;
        buffer = restored(settings, networks, save(stopped));
      }
      long clock = buffer.clock();
      List<Draw> draws = draw(buffer, count);
      if (stopped != null) assertSame(draws, draw(stopped, count));
      for (int k = 0; k < networks; k++) {
        double wanted = Math.max(settings.spacing(), settings.stretch() * clock);
        long interval = (long) (wanted * (1 + settings.stagger() * k));
        for (int i = 0; i < count; i++) {
          int id = id(draws.get(k).rows()[i]);
          if (id == filler) continue;
          assertEquals(draws.get(k).fresh()[i], uses[k][id] == 0);
          if (uses[k][id] > 0) assertTrue(clock - last[k][id] >= interval);
          uses[k][id]++;
          last[k][id] = clock + i + 1;
          assertTrue(uses[k][id] <= settings.uses());
          left--;
        }
      }
    }
    assertTrue(IntStream.range(0, cohorts).allMatch(this::stored));
    buffer.discardSpent();
    assertFalse(IntStream.range(0, cohorts).anyMatch(this::stored));
    buffer.close();
  }

  @Test
  public void unreadCohortsComeFirstAndThenTheOnesJustDue() throws IOException {
    // 2 本目は、1 本目の倍の間隔を空ける。
    ReplaySettings settings = settings(2, WHOLE * 3L / 2, 0, 1, 1);
    try (var buffer = new ReplayBuffer(directory, settings, 2, SEATS)) {
      for (int id = 0; id < 4; id++) receiveWhole(buffer, id);
      var read = new ArrayList<List<Integer>>();
      for (int i = 0; i < 8; i++) read.add(drawWhole(buffer));
      assertEquals(read.stream().map(List::getFirst).toList(), List.of(0, 1, 2, 3, 1, 2, 3, 0));
      assertEquals(read.stream().map(List::getLast).toList(), List.of(0, 1, 2, 3, 0, 1, 2, 3));
    }
  }

  @Test
  public void fullStorageDropsSpentThenReadThenOldestCohorts() throws IOException {
    CohortFile.write(directory.resolve("sample"), SEATS, Collections.nCopies(WHOLE, comparison(0)));
    double room = 3.5e-9 * Files.size(directory.resolve("sample"));
    try (var buffer = new ReplayBuffer(directory, settings(2, 1, 0, 0, room), 1, SEATS)) {
      for (int id = 0; id < 3; id++) receiveWhole(buffer, id);
      for (int id : new int[] {0, 1, 2, 1}) assertEquals(drawWhole(buffer), List.of(id));
      receiveWhole(buffer, 3);
      assertEquals(drawWhole(buffer), List.of(3));
      assertFalse(stored(1), "a cohort without any use left goes first");
      assertTrue(stored(0));
      receiveWhole(buffer, 4);
      assertEquals(drawWhole(buffer), List.of(4));
      assertFalse(stored(0), "the oldest cohort that every network has read goes next");
      for (int id = 5; id < 9; id++) receiveWhole(buffer, id);
      assertEquals(drawWhole(buffer), List.of(6));
      assertEquals(IntStream.range(0, 9).filter(this::stored).boxed().toList(), List.of(6, 7, 8));
    }
  }

  @Test
  public void aSmallerRoomIsAppliedBeforeCountingReadableComparisons() throws IOException {
    byte[] state;
    var rows = Collections.nCopies(16, comparison(0));
    try (var buffer = new ReplayBuffer(directory, settings(2, 1000, 0, 0, 1), 1, SEATS)) {
      for (int i = 0; i < 3; i++) {
        receive(buffer, rows);
        draw(buffer, 16);
      }
      state = save(buffer);
    }
    double room = 2.5e-9 * Files.size(directory.resolve("0.bin"));
    try (var buffer = restored(settings(2, 1000, 0, 0, room), 1, state)) {
      assertFalse(stored(0));
      assertEquals(buffer.available(32, 32), 16);
      receive(buffer, rows);
      assertFalse(stored(1));
      assertEquals(buffer.available(32, 32), 16);
      receive(buffer, rows);
      assertTrue(buffer.available(32, 32) >= 32);
      assertEquals(draw(buffer, 32).getFirst().rows().length, 32);
    }
  }

  @Test
  public void theFirstDrawAndTheNextBatchCanExceedTheRoom() throws IOException {
    var settings = new ReplaySettings(48, 16, 1, 1, 0, 0, 1e-9, 100);
    var rows = Collections.nCopies(16, comparison(0));
    byte[] state;
    try (var buffer = new ReplayBuffer(directory, settings, 1, SEATS)) {
      buffer.begin(100);
      receive(buffer, rows);
      receive(buffer, rows);
      state = save(buffer);
    }
    try (var buffer = restored(settings, 1, state)) {
      receive(buffer, rows);
      assertEquals(buffer.available(48, 48), 48);
      draw(buffer, 48);
      assertFalse(stored(0));
      assertFalse(stored(1));
      assertEquals(buffer.available(32, 32), 0);
      receive(buffer, rows);
      receive(buffer, rows);
      assertEquals(buffer.available(32, 32), 32);
      state = save(buffer);
    }
    try (var buffer = restored(settings, 1, state)) {
      assertEquals(buffer.available(32, 32), 32);
      draw(buffer, 32);
      assertEquals(buffer.clock(), 180);
    }
  }

  @Test
  public void evictedComparisonsLeaveEveryPoolEvenWithoutARestart() throws IOException {
    var first = Collections.nCopies(128, comparison(0));
    var second = IntStream.range(1, 129).mapToObj(ReplayBufferTest::comparison).toList();
    Path sample = directory.resolve("sample");
    CohortFile.write(sample, SEATS, first);
    long bytes = Files.size(sample);
    CohortFile.write(sample, SEATS, second);
    double room = 1e-9 * (1.5 * bytes + Files.size(sample));
    ReplaySettings settings = settings(2, 1, 0, 0, room);
    try (var buffer = new ReplayBuffer(directory, settings, 2, SEATS)) {
      receive(buffer, first);
      receive(buffer, second);
      draw(buffer, 32);
      byte[] before = save(buffer);
      receive(buffer, Collections.nCopies(128, comparison(3)));
      List<Draw> draws = draw(buffer, 32);
      for (Draw next : draws) assertTrue(Arrays.stream(ids(next)).allMatch(id -> id > 0));
      assertFalse(stored(0));
      assertTrue(stored(1));
      try (var resumed = restored(settings, 2, before)) {
        assertSame(draws, draw(resumed, 32));
      }
      try (var resumed = restored(settings, 2, save(buffer))) {
        assertSame(draw(buffer, 32), draw(resumed, 32));
      }
    }
  }

  @Test
  public void loweringUsesOnRestartClosesOnlyTheExhaustedPasses() throws IOException {
    byte[] state;
    try (var buffer = new ReplayBuffer(directory, settings(2, 128, 0, 1, 1), 2, SEATS)) {
      for (int id = 0; id < 2; id++) {
        receive(buffer, Collections.nCopies(128, comparison(id)));
        draw(buffer, 128);
      }
      receive(buffer, Collections.nCopies(128, comparison(2)));
      // 1 本目だけが最初の組の 2 周目も開いている。
      List<Draw> draws = draw(buffer, 64);
      assertTrue(Arrays.stream(ids(draws.getFirst())).anyMatch(id -> id == 0));
      assertTrue(Arrays.stream(ids(draws.getLast())).allMatch(id -> id == 2));
      state = save(buffer);
    }
    try (var buffer = restored(settings(1, 128, 0, 1, 1), 2, state)) {
      receive(buffer, Collections.nCopies(128, comparison(3)));
      assertTrue(buffer.available(128, 128) >= 128);
      for (Draw next : draw(buffer, 128)) {
        assertTrue(Arrays.stream(ids(next)).allMatch(id -> id >= 2));
        assertTrue(Arrays.stream(ids(next)).anyMatch(id -> id == 2));
      }
    }
  }

  @Test
  public void aMissingNewFilePreventsTheStateFromBeingCommitted() throws IOException {
    ReplaySettings settings = settings(1, 1, 0, 0, 1);
    Path state = directory.resolve("training");
    try (var buffer = new ReplayBuffer(directory, settings, 1, SEATS)) {
      StateFile.write(state, buffer::save);
      receive(buffer, List.of(comparison(1)));
      Files.delete(directory.resolve("0.bin"));
      assertThrows(IOException.class, () -> StateFile.write(state, buffer::save));
    }
    try (var buffer = new ReplayBuffer(directory, settings, 1, SEATS)) {
      StateFile.read(state, buffer::restore);
      assertEquals(buffer.total(), 0);
    }
  }

  @Test
  public void damagedArrivalsAreDiscardedOnceIncludingOnRecovery() throws IOException {
    ReplaySettings settings = settings(1, 1, 0, 0, 1);
    byte[] state;
    try (var buffer = new ReplayBuffer(directory, settings, 1, SEATS)) {
      Path file = directory.resolve("arrived");
      buffer.receive(Files.createFile(file));
      assertFalse(Files.exists(file));
      CohortFile.write(file, SEATS, List.of(comparison(1)));
      byte[] damaged = Files.readAllBytes(file);
      damaged[damaged.length - 1] ^= 1;
      buffer.receive(Files.write(file, damaged));
      assertFalse(Files.exists(file));
      assertEquals(buffer.total(), 0);
      state = save(buffer);
      Files.write(directory.resolve("0.bin"), damaged);
      CohortFile.write(directory.resolve("1.bin"), SEATS, List.of(comparison(2)));
    }
    try (var buffer = restored(settings, 1, state)) {
      assertFalse(stored(0));
      assertEquals(buffer.total(), 1);
      state = save(buffer);
    }
    try (var buffer = restored(settings, 1, state)) {
      assertEquals(ids(draw(buffer, 1).getFirst()), new int[] {2});
    }
  }

  @Test
  public void aRestoredBufferDropsLostCohortsAndAddsNewOnes() throws IOException {
    ReplaySettings settings = settings(1, 1, 0, 0, 1);
    byte[] state;
    int drawn;
    try (var buffer = new ReplayBuffer(directory, settings, 1, SEATS)) {
      for (int first = 0; first < 128; first += 64) {
        receive(
            buffer,
            IntStream.range(first, first + 64).mapToObj(ReplayBufferTest::comparison).toList());
      }
      drawn = (int) Arrays.stream(ids(draw(buffer, 32).getFirst())).filter(id -> id >= 64).count();
      state = save(buffer);
      receive(buffer, IntStream.range(128, 192).mapToObj(ReplayBufferTest::comparison).toList());
    }
    Files.delete(directory.resolve("0.bin"));
    try (var buffer = restored(settings, 1, state)) {
      assertEquals(buffer.clock(), 32);
      assertEquals(buffer.total(), 192);
      int left = 128 - drawn;
      int[] ids = ids(draw(buffer, left).getFirst());
      assertTrue(Arrays.stream(ids).allMatch(id -> id >= 64));
      assertEquals(Arrays.stream(ids).distinct().count(), left);
      assertEquals(buffer.available(1, 1), 0);
    }
  }
}
