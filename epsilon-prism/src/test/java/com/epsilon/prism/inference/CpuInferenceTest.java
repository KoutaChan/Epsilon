package com.epsilon.prism.inference;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.runtime.DecisionInferenceIngress;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;
import com.epsilon.prism.model.SmallModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.Test;

public class CpuInferenceTest {
  private static final SmallModel MODEL = new SmallModel(Variant.TENHOU_4P, SmallModel.v4(3));
  private Path directory;

  @BeforeClass
  public void saveModel() throws IOException {
    directory = Files.createTempDirectory("prism-cpu");
    MODEL.save(directory);
  }

  @AfterClass(alwaysRun = true)
  public void cleanUp() throws IOException {
    DurableFiles.delete(directory);
  }

  @Test(timeOut = 30_000)
  public void failedEncodingWakesBlockedCallersAndReturnsTheSlot() throws Exception {
    try (var inference = open()) {
      var held = new ArrayList<DecisionInferenceIngress>();
      try {
        for (int i = 0; i < CoreShare.CORES; i++) held.add(inference.tryAcquire().ingress());
        assertFalse(inference.needsWork());
        var blocked = inference.tryAcquire();
        assertFalse(blocked.acquired());
        assertFalse(blocked.available().isDone());
        var empty =
            new Request(
                new ObservationBatch(MODEL.variant(), 1), new int[0], null, AgariMode.CERTIFIED);
        var failed = inference.answer(empty, held.removeLast());
        var error = expectThrows(CompletionException.class, failed::join);
        assertTrue(error.getCause() instanceof IllegalArgumentException);
        assertTrue(error.getCause().getMessage().contains("no decisions"));
        blocked.available().get(5, TimeUnit.SECONDS);
        assertTrue(inference.needsWork());
        var request = request();
        inference.answer(request, inference.tryAcquire().ingress()).join();
        for (int choice : request.chosen()) assertTrue(choice >= 0);
      } finally {
        held.forEach(DecisionInferenceIngress::abortIfOpen);
      }
    }
  }

  @Test(timeOut = 30_000)
  public void givingUpOneWaitLeavesTheOtherWaits() throws Exception {
    try (var inference = open()) {
      var held = new ArrayList<DecisionInferenceIngress>();
      try {
        for (int i = 0; i < CoreShare.CORES; i++) held.add(inference.tryAcquire().ingress());
        var cancelled = inference.tryAcquire().available();
        var waiting = inference.tryAcquire().available();
        assertTrue(cancelled.cancel(false));
        assertFalse(waiting.isDone());
        held.removeLast().abort();
        waiting.get(5, TimeUnit.SECONDS);
      } finally {
        held.forEach(DecisionInferenceIngress::abortIfOpen);
      }
    }
  }

  @Test
  public void cancellationCannotReturnTheArraysBeforeTheAnswerIsWritten() throws Exception {
    var request = request();
    var inference = open();
    var answer = inference.answer(request, inference.tryAcquire().ingress());
    assertFalse(answer.cancel(false));
    answer.get(10, TimeUnit.SECONDS);
    int[] finished = request.chosen().clone();
    for (int choice : finished) assertTrue(choice >= 0);
    Thread closing = Thread.startVirtualThread(inference::close);
    assertTrue(closing.join(Duration.ofSeconds(10)), "The request kept its reservation");
    assertEquals(request.chosen(), finished);
  }

  @Test(timeOut = 30_000)
  public void startingCloseWakesWaitersAndRejectsNewReservations() throws Exception {
    var inference = open();
    var held = new ArrayList<DecisionInferenceIngress>();
    for (int i = 0; i < CoreShare.CORES; i++) held.add(inference.tryAcquire().ingress());
    var blocked = inference.tryAcquire();
    Thread closing = Thread.startVirtualThread(inference::close);
    try {
      blocked.available().get(5, TimeUnit.SECONDS);
      assertTrue(closing.isAlive());
      assertFalse(inference.needsWork());
      expectThrows(IllegalStateException.class, inference::tryAcquire);
    } finally {
      held.forEach(DecisionInferenceIngress::abortIfOpen);
    }
    assertTrue(closing.join(Duration.ofSeconds(5)));
    assertFalse(inference.needsWork());
    expectThrows(IllegalStateException.class, inference::tryAcquire);
  }

  @Test(timeOut = 30_000)
  public void interruptedCloseDrainsAcceptedWorkAndRestoresTheInterrupt() throws Exception {
    var inference = open();
    var reservation = inference.tryAcquire().ingress();
    var request = request();
    var started = new CompletableFuture<Void>();
    try (var thread = Executors.newSingleThreadExecutor()) {
      var closed =
          thread.submit(
              () -> {
                Thread.currentThread().interrupt();
                started.complete(null);
                inference.close();
                return Thread.currentThread().isInterrupted();
              });
      try {
        started.get(5, TimeUnit.SECONDS);
        expectThrows(TimeoutException.class, () -> closed.get(100, TimeUnit.MILLISECONDS));
        var result = inference.answer(request, reservation);
        assertTrue(closed.get(10, TimeUnit.SECONDS));
        int[] finished = request.chosen().clone();
        for (int choice : finished) assertTrue(choice >= 0);
        result.join();
        assertEquals(request.chosen(), finished);
      } finally {
        reservation.abortIfOpen();
      }
    }
  }

  private CpuInference open() throws IOException {
    return CpuInference.open(new PolicyCheckpoint(directory).model(), Precision.FLOAT32);
  }

  private static Request request() {
    var rows = MODEL.decisions();
    int[] chosen = new int[rows.size()];
    Arrays.fill(chosen, -1);
    return new Request(rows, chosen, null, AgariMode.CERTIFIED);
  }
}
