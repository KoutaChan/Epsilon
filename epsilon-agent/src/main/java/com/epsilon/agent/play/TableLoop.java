package com.epsilon.agent.play;

import com.epsilon.agent.runtime.InferenceAdmission;
import com.epsilon.mahjong.rules.Variant;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;

/**
 * ワーカーが半荘を進め、ドライバ（{@link #play} を呼んだスレッド）が打ち手と受付の区分ごとに問い合わせをまとめて推論に出す。
 * ドライバは答えがそろった半荘をワーカーに戻し、同時に進める半荘の上限と {@link TableHooks#startable} の範囲で次の半荘を始める。
 * 結果は乱数の種と打ち手だけで決まり、ワーカーの数や同時に進める半荘の数に依らない。
 *
 * <p>ワーカーのスレッドは卓を閉じるまで使い回す。{@link #play} は 1 度に 1 つのスレッドから呼ぶ。
 */
public final class TableLoop implements AutoCloseable {

  /**
   * {@link #play} を 1 回呼んだ結果。
   *
   * @param games 半荘の数
   * @param rounds 局の数
   * @param queriedDecisions 打ち手に問い合わせた判断の数（合法手が 2 つ以上）
   * @param forcedDecisions 合法手が 1 つしかない強制の判断の数
   * @param seconds 卓を打つのにかかった時間（秒）
   */
  public record Result(
      long games, long rounds, long queriedDecisions, long forcedDecisions, double seconds) {}

  /** 進行のワーカー 1 つあたりに出すタスクの数の目安と、1 つのタスクに渡す半荘の数の上限。 */
  private static final int TASKS_PER_WORKER = 2, MAX_TASK_SIZE = 64;

  private final TableSettings settings;
  private final ExecutorService workers;
  private final AtomicInteger threadIndex = new AtomicInteger();

  /** ルールごとに、進行のスレッドが 1 つずつ持つヘルパー。 */
  private final Map<Variant, ThreadLocal<Table.Tools>> tools = new EnumMap<>(Variant.class);

  public TableLoop(TableSettings settings) {
    this.settings = settings;
    workers =
        Executors.newFixedThreadPool(
            settings.workers(),
            task -> {
              Thread thread = new Thread(task, "table-adv-" + threadIndex.getAndIncrement());
              thread.setDaemon(true);
              return thread;
            });
  }

  /**
   * 計画の半荘を並びの順に始めて打つ。系列の処理が打ち切りを返したら（{@link TableHooks#stopped}）、それより後の半荘は始めず、走っている
   * 半荘を打ち終えて返す。打ち手、系列の処理、観測のどれかが失敗したら卓を止め、その例外をそのまま投げる。
   *
   * @throws IllegalStateException 割り込まれたとき、または半荘の進行も推論も止まったとき
   */
  public Result play(TablePlan plan, TableHooks hooks) {
    return new Loop(new Table(plan, hooks, tools(plan.variant()))).run();
  }

  /** 半荘を進めるタスクを受け付けなくする。打っている途中に閉じると、{@link #play} は、次のタスクを出そうとした所で例外で終わる。 */
  @Override
  public void close() {
    workers.shutdown();
  }

  private synchronized ThreadLocal<Table.Tools> tools(Variant variant) {
    return tools.computeIfAbsent(
        variant, key -> ThreadLocal.withInitial(() -> new Table.Tools(key)));
  }

  private sealed interface Event permits Advanced, Inferred, IngressReady, Rejected {}

  private record Advanced(List<Run> runs, Throwable failure) implements Event {}

  private record Inferred(List<Query> rows, Throwable failure) implements Event {}

  private record IngressReady(Throwable failure) implements Event {}

  /** 打ち手がバッチを受け取る前に失敗した（予約は返してある）。 */
  private record Rejected(Throwable failure) implements Event {}

  private final class Loop {
    final Table table;
    final BlockingQueue<Event> events = new LinkedBlockingQueue<>();
    final InferenceAdmission<TableSeat, Integer, Query> admission;
    final List<Run> ready = new ArrayList<>();
    final List<GameKey> games;

    int nextGame, activeGames, inFlightTasks;
    boolean ingressWakeScheduled;

    Loop(Table table) {
      this.table = table;
      games = table.plan.games();
      admission =
          new InferenceAdmission<>(
              TimeUnit.MICROSECONDS.toNanos(settings.batchWaitMicros()),
              TableSeat::maxBatch,
              TableSeat::tryAcquireIngress,
              this::needsSupply);
    }

    /** 満たないバッチでも出すなら true。打ち手の実行先が空いているときか、推論中のバッチが 1 つも無いとき。 */
    private boolean needsSupply(TableSeat seat) {
      return seat.needsWork() || !admission.hasInFlightBatches();
    }

    Result run() {
      long start = System.nanoTime();
      try {
        while (true) {
          refill();
          submitReady();
          dispatch();
          scheduleIngressWake();
          if (finished()) break;
          if (inFlightTasks == 0
              && !admission.hasInFlightBatches()
              && !admission.hasQueuedRows()
              && ready.isEmpty()
              && events.isEmpty())
            throw new IllegalStateException(
                "Table stalled: games=" + activeGames + " inFlight=" + inFlightTasks);
          Event event = admission.awaitEvent(events);
          if (event != null) {
            handle(event);
            while ((event = events.poll()) != null) handle(event);
          }
        }
      } catch (InterruptedException interrupted) {
        Thread.currentThread().interrupt();
        drain(interrupted);
        throw new IllegalStateException("Table interrupted", interrupted);
      } catch (RuntimeException | Error failure) {
        drain(failure);
        throw failure;
      } catch (Throwable failure) {
        drain(failure);
        throw new IllegalStateException("Table failed", failure);
      }
      return new Result(
          table.games.sum(),
          table.rounds.sum(),
          table.queried.sum(),
          table.forced.sum(),
          (System.nanoTime() - start) / 1e9);
    }

    /** 全ての半荘を始めたか打ち切った後で、走っている半荘とタスクが全て終わったなら true。 */
    boolean finished() {
      return (nextGame == games.size() || table.hooks.stopped())
          && activeGames == 0
          && inFlightTasks == 0;
    }

    void refill() {
      int limit = Math.min(games.size(), table.hooks.startable());
      int additions = Math.min(limit - nextGame, settings.activeGames() - activeGames);
      if (additions <= 0 || table.hooks.stopped()) return;
      int first = nextGame;
      nextGame += additions;
      activeGames += additions;
      int size = taskSize(additions);
      for (int from = 0; from < additions; from += size) {
        int start = first + from, end = first + Math.min(additions, from + size);
        submit(
            () -> {
              List<Run> runs = new ArrayList<>(end - start);
              for (int index = start; index < end; index++)
                runs.add(new Run(table, games.get(index)));
              return runs;
            });
      }
    }

    void submitReady() {
      if (ready.isEmpty()) return;
      List<Run> runs = List.copyOf(ready);
      ready.clear();
      int size = taskSize(runs.size());
      for (int from = 0; from < runs.size(); from += size) {
        List<Run> part = runs.subList(from, Math.min(runs.size(), from + size));
        submit(() -> part);
      }
    }

    /** 半荘を作るか受け取り、次に止まるところまで進めるタスクを出す。 */
    void submit(Supplier<List<Run>> source) {
      inFlightTasks++;
      try {
        workers.execute(
            () -> {
              Advanced result;
              try {
                List<Run> runs = source.get();
                for (Run run : runs) run.advance();
                result = new Advanced(runs, null);
              } catch (Throwable failure) {
                result = new Advanced(null, failure);
              }
              events.add(result);
            });
      } catch (RuntimeException | Error failure) {
        events.add(new Advanced(null, failure));
      }
    }

    int taskSize(int count) {
      int target = settings.workers() * TASKS_PER_WORKER;
      return Math.max(1, Math.min(MAX_TASK_SIZE, 1 + (count - 1) / target));
    }

    void dispatch() {
      InferenceAdmission.Admitted<TableSeat, Query> batch;
      while ((batch = admission.admit(System.nanoTime(), inFlightTasks > 0)) != null) {
        List<Query> rows = batch.rows();
        try {
          batch
              .evaluator()
              .submit(rows, batch.ingress())
              .whenComplete((ignored, failure) -> events.add(new Inferred(rows, unwrap(failure))));
        } catch (RuntimeException | Error failure) {
          admission.encodingFailed(batch);
          events.add(new Rejected(failure));
        }
      }
    }

    void scheduleIngressWake() {
      if (!admission.hasQueuedRows() || !admission.waitingForIngress() || ingressWakeScheduled)
        return;
      ingressWakeScheduled = true;
      admission
          .ingressAvailable()
          .whenComplete((ignored, failure) -> events.add(new IngressReady(unwrap(failure))));
    }

    void handle(Event event) throws Throwable {
      switch (event) {
        case Advanced advanced -> {
          inFlightTasks--;
          if (advanced.failure() != null) throw advanced.failure();
          long now = System.nanoTime();
          for (Run run : advanced.runs()) {
            if (run.outstanding().isEmpty()) {
              activeGames--;
            } else {
              for (Query query : run.outstanding()) {
                admission.add(run.seat(query.seat()), query.admission(), query, now);
              }
            }
          }
        }
        case Inferred inferred -> {
          admission.inferenceFinished();
          if (inferred.failure() != null) throw inferred.failure();
          for (Query query : inferred.rows()) {
            Run run = query.owner;
            if (run.requestCompleted()) ready.add(run);
          }
        }
        case IngressReady wake -> {
          ingressWakeScheduled = false;
          if (wake.failure() != null) throw wake.failure();
        }
        case Rejected rejected -> throw rejected.failure();
      }
    }

    /** 失敗の後は新しいタスクを出さず、観測やモデルを借りて使っているタスクと推論が終わるのを待つ。 */
    void drain(Throwable original) {
      boolean interrupted = Thread.interrupted();
      try {
        while (inFlightTasks > 0 || admission.hasInFlightBatches()) {
          try {
            Event event = events.take();
            if (event instanceof Inferred inferred) {
              admission.inferenceFinished();
              suppress(original, inferred.failure());
            } else if (event instanceof Advanced advanced) {
              inFlightTasks--;
              suppress(original, advanced.failure());
            } else if (event instanceof Rejected rejected) {
              suppress(original, rejected.failure());
            }
          } catch (InterruptedException failure) {
            interrupted = true;
          }
        }
      } finally {
        if (interrupted) Thread.currentThread().interrupt();
      }
    }
  }

  private static Throwable unwrap(Throwable failure) {
    return failure instanceof CompletionException && failure.getCause() != null
        ? failure.getCause()
        : failure;
  }

  private static void suppress(Throwable original, Throwable additional) {
    if (additional != null && original != additional) original.addSuppressed(additional);
  }
}
