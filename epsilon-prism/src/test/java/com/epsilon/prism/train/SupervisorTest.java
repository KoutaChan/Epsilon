package com.epsilon.prism.train;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.app.App;
import com.epsilon.agent.app.Exit;
import com.epsilon.agent.run.ControlRequests;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.Ending;
import com.epsilon.agent.run.Request;
import com.epsilon.agent.run.RunStatus;
import com.epsilon.agent.run.RunStatus.State;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.app.PrismApp;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.train.run.StateFile;
import com.epsilon.prism.train.run.TrainingRun;
import com.epsilon.prism.train.run.Worker;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import java.util.stream.Stream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.testng.SkipException;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/** 更新と自己対戦を小さなプロセスで置き換え、起動役がいつ起こし、いつ止めるかを確かめる。 */
public final class SupervisorTest {

  private static final String TRAINER = "trainer";
  private static final String COLLECTOR = "collector";
  private static final String STARTED = "started";
  private static final String SAVED = "saved";
  private static final long SECONDS = 60;

  /** 起こされたプロセスがする事。 */
  private enum Act {
    /** 止まる合図を待ち、保存して終わる。 */
    WAIT,
    /** 方策を 1 つ公開してから、止まる合図を待つ。 */
    PUBLISH,
    /** 止まる合図の後に、方策を 1 つ公開し、保存して終わる。 */
    PUBLISH_LAST,
    FINISH,
    /** 端末から割り込まれた時と同じ道で、保存して終わる。 */
    INTERRUPT,
    FAIL,
    /** 状態を進めて保存した後に落ちる。 */
    ADVANCE,
    /** 止まる合図の後、保存できずに落ちる。 */
    LOSE,
    /** 止まる合図の後、学習を止める要求を置き、保存して終わる。 */
    ASK,
    /** 止まる合図の後に、方策を 1 つ公開し、学習を止める要求を置き、保存して終わる。 */
    PUBLISH_AND_ASK
  }

  private volatile boolean signalled;
  private TrainingRun run;
  private ControlRequests requests;

  @BeforeMethod
  public void create() throws IOException {
    signalled = false;
    create(Files.createTempDirectory("prism-supervisor"));
  }

  private void create(Path root, String... settings) {
    var arguments = new ArrayList<>(List.of("settings", "create", "--run", root.toString()));
    for (String setting : settings) arguments.addAll(List.of("--set", setting));
    int exit = App.run(PrismApp.application(), arguments.toArray(String[]::new), System.out);
    assertEquals(exit, Exit.OK.code());
    run = new TrainingRun(root);
    requests = new ControlRequests(run.directory());
  }

  @AfterMethod(alwaysRun = true)
  public void delete() throws IOException {
    DurableFiles.delete(run.directory().root());
  }

  @Test
  public void theRunEndsWhenTheTrainerHasFinished() throws Exception {
    assertEquals(launch(null, List.of(Act.FINISH), List.of(Act.WAIT)).get(), Ending.FINISHED);
    assertEquals(state(), State.FINISHED);
    assertEquals(events(COLLECTOR), List.of(STARTED, SAVED));
  }

  @Test
  public void everyProcessStartsAgainWhenOneFalls() throws Exception {
    var ending = launch(null, List.of(Act.WAIT, Act.FINISH), List.of(Act.FAIL, Act.WAIT));
    assertEquals(ending.get(), Ending.FINISHED);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED, STARTED));
    assertEquals(events(COLLECTOR), List.of(STARTED, STARTED, SAVED));
  }

  @Test
  public void onlyFailuresWithoutProgressCountTowardsGivingUp() throws Exception {
    var advancing = Stream.concat(Stream.generate(() -> Act.ADVANCE).limit(4), Stream.of(Act.FAIL));
    var ending = launch(null, advancing.toList(), List.of(Act.WAIT));
    var failure = expectThrows(ExecutionException.class, ending::get);
    String exits = "exited with " + List.of(1, Worker.STOPPED);
    assertTrue(failure.getCause().getMessage().contains(exits), failure.toString());
    assertEquals(events(TRAINER).size(), 6);
    assertEquals(state(), State.FAILED);
  }

  @Test
  public void aStoppedRunIsSavedAndCanBeStartedAgain() throws Exception {
    var ending = launch(null, List.of(Act.WAIT, Act.FINISH), List.of(Act.WAIT));
    awaitStart();
    requests.submit(new Request.Stop(Request.At.STEP));
    assertEquals(ending.get(), Ending.STOPPED);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED));
    assertEquals(events(COLLECTOR), List.of(STARTED, SAVED));
    assertTrue(requests.stopped());
    ending = launch(null, List.of(Act.WAIT, Act.FINISH), List.of(Act.WAIT));
    assertEquals(ending.get(), Ending.FINISHED);
    assertFalse(requests.stopped());
  }

  @Test
  public void aStopThatCouldNotSaveIsAFailure() throws Exception {
    var ending = launch(null, List.of(Act.LOSE, Act.FINISH), List.of(Act.WAIT));
    awaitStart();
    requests.submit(new Request.Stop(Request.At.STEP));
    var failure = expectThrows(ExecutionException.class, ending::get);
    assertTrue(failure.getCause().getMessage().contains("before the trainer saved"));
    assertEquals(state(), State.FAILED);
    assertEquals(requests.pending(), List.of());
    ending = launch(null, List.of(Act.LOSE, Act.FINISH), List.of(Act.WAIT));
    assertEquals(ending.get(), Ending.FINISHED);
  }

  /** 更新のプロセスが落ち、ほかを止めている間に、止める要求が来る。 */
  @Test
  public void aStopRightAfterTheTrainerFallsIsAFailure() throws Exception {
    var ending = launch(null, List.of(Act.FAIL, Act.FINISH), List.of(Act.ASK));
    var failure = expectThrows(ExecutionException.class, ending::get);
    assertTrue(failure.getCause().getMessage().contains("before the trainer saved"));
    assertEquals(state(), State.FAILED);
    assertEquals(events(TRAINER), List.of(STARTED));
  }

  @Test
  public void aPolicyPublishedWhileStoppingIsInTheStatus() throws Exception {
    var ending = launch(null, List.of(Act.PUBLISH_LAST), List.of(Act.WAIT));
    awaitStart();
    requests.submit(new Request.Stop(Request.At.STEP));
    assertEquals(ending.get(), Ending.STOPPED);
    assertEquals(run.snapshots().numbers(), List.of(1));
    assertEquals(RunStatus.read(run.directory().status()).iteration(), 2);
  }

  /** 自己対戦のプロセスが落ち、更新のプロセスを止めている間に、止める要求が来る。 */
  @Test
  public void aPolicyPublishedAfterAFallIsInTheStatus() throws Exception {
    var ending = launch(null, List.of(Act.PUBLISH_AND_ASK), List.of(Act.FAIL));
    assertEquals(ending.get(), Ending.STOPPED);
    assertEquals(run.snapshots().numbers(), List.of(1));
    assertEquals(RunStatus.read(run.directory().status()).iteration(), 2);
  }

  /** 自己対戦が最後の半荘を書けなくても、学んだ状態は保存できている。 */
  @Test
  public void aStopNeedsOnlyTheTrainerToSave() throws Exception {
    var ending = launch(null, List.of(Act.WAIT), List.of(Act.LOSE));
    awaitStart();
    requests.submit(new Request.Stop(Request.At.STEP));
    assertEquals(ending.get(), Ending.STOPPED);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED));
    assertEquals(events(COLLECTOR), List.of(STARTED));
  }

  @Test
  public void aTrainerInterruptedAloneStartsAgain() throws Exception {
    var ending = launch(null, List.of(Act.INTERRUPT, Act.FINISH), List.of(Act.WAIT));
    assertEquals(ending.get(), Ending.FINISHED);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED, STARTED));
    assertEquals(events(COLLECTOR), List.of(STARTED, SAVED, STARTED, SAVED));
  }

  /** 自己対戦が起きた時には、続きから学び直す方策だけが残っている。 */
  @Test
  public void policiesAfterTheSavedStateAreGoneBeforeTheProcessesStart() throws Exception {
    for (int number = 1; number <= 4; number++) run.snapshots().publish(number, directory -> {});
    run.ranks().publish(3, directory -> {});
    // 古い見込みを消している途中で止まった。
    Path half = Files.createDirectory(run.ranks().parent().resolve(".00000"));
    StateFile.write(run.state(), out -> out.writeInt(2));
    var ending = launch(null, List.of(Act.FINISH), List.of(Act.WAIT));
    assertEquals(ending.get(), Ending.FINISHED);
    assertEquals(run.snapshots().numbers(), List.of(1, 2));
    assertEquals(run.ranks().numbers(), List.of(3));
    assertFalse(Files.exists(half));
  }

  /** 初めの保存の前に落ちた学習は、ほかの学習から引き継いだ見込みも、初めから引き継ぎ直す。 */
  @Test
  public void nothingIsKeptFromARunThatNeverSaved() throws Exception {
    run.snapshots().publish(0, directory -> {});
    run.ranks().publish(0, directory -> {});
    assertEquals(launch(null, List.of(Act.FINISH), List.of(Act.WAIT)).get(), Ending.FINISHED);
    assertEquals(run.snapshots().numbers(), List.of());
    assertEquals(run.ranks().numbers(), List.of());
  }

  @Test
  public void aPausedRunHasNoProcessesUntilItResumes() throws Exception {
    var ending = launch(null, List.of(Act.WAIT, Act.FINISH), List.of(Act.WAIT));
    awaitStart();
    requests.submit(new Request.Pause(null));
    await(() -> state() == State.PAUSED);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED));
    assertEquals(events(COLLECTOR), List.of(STARTED, SAVED));
    requests.submit(new Request.Resume());
    assertEquals(ending.get(), Ending.FINISHED);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED, STARTED));
  }

  @Test
  public void aRestartAtTheIterationWaitsForTheNextPolicy() throws Exception {
    requests.submit(new Request.Restart(Request.At.ITERATION));
    var ending = launch(null, List.of(Act.PUBLISH), List.of(Act.WAIT));
    assertEquals(ending.get(), Ending.RESTART);
    assertEquals(state(), State.RESTARTING);
    assertEquals(run.snapshots().numbers(), List.of(1));
    assertEquals(events(TRAINER), List.of(STARTED, SAVED));
  }

  @Test
  public void aSignalAndTheTimeLimitSaveTheRun() throws Exception {
    var ending = launch(null, List.of(Act.WAIT), List.of(Act.WAIT));
    awaitStart();
    signalled = true;
    assertEquals(ending.get(), Ending.STOPPED);
    signalled = false;
    ending = launch(Duration.ofSeconds(1), List.of(Act.WAIT), List.of(Act.WAIT));
    assertEquals(ending.get(), Ending.LIMIT);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED, STARTED, SAVED));
    assertEquals(events(COLLECTOR), List.of(STARTED, SAVED, STARTED, SAVED));
    requests.submit(new Request.Pause(null));
    ending = launch(Duration.ofSeconds(1), List.of(Act.WAIT), List.of(Act.WAIT));
    assertEquals(ending.get(), Ending.LIMIT);
    assertEquals(events(TRAINER).size(), 4);
  }

  @Test
  public void theRunItStartsFromIsNeededOnlyOnce() throws Exception {
    Path root = run.directory().root();
    var other = new TrainingRun(root.resolve("other"));
    try {
      var model = new SmallModel(Variant.TENHOU_4P, SmallModel.published(1));
      model.save(other.snapshots().path(0));
      StateFile.write(other.state(), out -> out.writeInt(0));
      create(root.resolve("next"), "start=" + other.directory().root(), "network.networks=1");
      DurableFiles.delete(other.directory().root());
      var ending = launch(null, List.of(Act.FINISH), List.of(Act.WAIT));
      var failure = expectThrows(ExecutionException.class, ending::get);
      assertEquals(failure.getCause().getClass(), SettingsException.class);
      assertEquals(events(TRAINER), List.of());
      StateFile.write(run.state(), out -> out.writeInt(0));
      ending = launch(null, List.of(Act.FINISH), List.of(Act.WAIT));
      assertEquals(ending.get(), Ending.FINISHED);
    } finally {
      run = new TrainingRun(root);
    }
  }

  /** 割り込まれても仕事の終わりまで進め、保存できたかを終了コードで返す。 */
  @Test
  public void anInterruptedProcessReportsWhetherItSaved() throws Exception {
    run.create();
    assertEquals(interrupt(Act.WAIT), Worker.STOPPED);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED));
    assertEquals(interrupt(Act.LOSE), 1);
    assertEquals(events(TRAINER), List.of(STARTED, SAVED, STARTED));
  }

  private int interrupt(Act act) throws Exception {
    int before = events(TRAINER).size();
    Process process = child(TRAINER, List.of(act)).start();
    try {
      if (!process.supportsNormalTermination()) {
        throw new SkipException("This system cannot interrupt a process");
      }
      await(() -> events(TRAINER).size() > before);
      process.destroy();
      assertTrue(process.waitFor(SECONDS, TimeUnit.SECONDS));
      return process.exitValue();
    } finally {
      process.destroyForcibly();
    }
  }

  /** @param trainer 起こされるたびに順にする事。最後の物は、その後も続ける */
  private Future<Ending> launch(Duration limit, List<Act> trainer, List<Act> collector) {
    var task =
        new FutureTask<>(
            () ->
                Supervisor.run(
                    run.directory().root(),
                    limit,
                    () -> signalled,
                    (run, settings, row) ->
                        List.of(child(TRAINER, trainer), child(COLLECTOR, collector))));
    Thread.ofPlatform().daemon().start(task);
    return CompletableFuture.supplyAsync(
        () -> {
          try {
            return task.get(SECONDS, TimeUnit.SECONDS);
          } catch (ExecutionException failure) {
            throw new CompletionException(failure.getCause());
          } catch (Exception failure) {
            throw new CompletionException(failure);
          }
        });
  }

  private ProcessBuilder child(String name, List<Act> acts) {
    var command = new ArrayList<String>();
    command.add(Path.of(System.getProperty("java.home"), "bin", "java").toString());
    command.addAll(List.of("-Xmx64m", "-XX:+UseSerialGC", "-XX:TieredStopAtLevel=1"));
    command.addAll(List.of("-cp", System.getProperty("java.class.path"), Child.class.getName()));
    command.addAll(List.of(run.directory().root().toString(), name));
    acts.forEach(act -> command.add(act.name()));
    return new ProcessBuilder(command)
        .redirectErrorStream(true)
        .redirectOutput(ProcessBuilder.Redirect.appendTo(run.log(name).toFile()));
  }

  private void awaitStart() throws Exception {
    await(() -> !events(TRAINER).isEmpty() && !events(COLLECTOR).isEmpty());
  }

  private static void await(Callable<Boolean> condition) throws Exception {
    long end = System.nanoTime() + TimeUnit.SECONDS.toNanos(SECONDS);
    while (!condition.call()) {
      assertTrue(System.nanoTime() < end, "Timed out");
      Thread.sleep(20);
    }
  }

  private State state() throws IOException {
    return RunStatus.read(run.directory().status()).state();
  }

  private List<String> events(String name) throws IOException {
    return Child.events(run, name);
  }

  /** 起動役が起こすプロセス。 */
  static final class Child {

    private static final Logger log = LoggerFactory.getLogger(Child.class);

    public static void main(String[] args) {
      Worker.run(log, stopping -> act(new TrainingRun(Path.of(args[0])), args, stopping));
    }

    private static void act(TrainingRun run, String[] args, BooleanSupplier stopping)
        throws Exception {
      record(run, args[1], STARTED);
      int start = (int) events(run, args[1]).stream().filter(STARTED::equals).count();
      var act = Act.valueOf(args[Math.min(start + 1, args.length - 1)]);
      switch (act) {
        case FINISH -> {
          return;
        }
        case FAIL -> throw new IOException("Asked to fail");
        case ADVANCE -> {
          DurableFiles.write(run.directory().state(), new TrainingProgress(1, start, 0));
          throw new IOException("Asked to fail after saving");
        }
        case INTERRUPT -> Thread.ofPlatform().start(() -> System.exit(143));
        case PUBLISH -> run.snapshots().publish(start, directory -> {});
        case WAIT, LOSE, PUBLISH_LAST, ASK, PUBLISH_AND_ASK -> {}
      }
      while (!stopping.getAsBoolean()) Thread.sleep(5);
      switch (act) {
        case LOSE -> throw new IOException("Asked to fail before saving");
        case PUBLISH_LAST -> run.snapshots().publish(start, directory -> {});
        case ASK -> ask(run);
        case PUBLISH_AND_ASK -> {
          run.snapshots().publish(start, directory -> {});
          ask(run);
        }
        default -> {}
      }
      record(run, args[1], SAVED);
    }

    private static void ask(TrainingRun run) throws IOException {
      new ControlRequests(run.directory()).submit(new Request.Stop(Request.At.STEP));
    }

    private static Path file(TrainingRun run, String name) {
      return run.directory().root().resolve(name + ".txt");
    }

    private static void record(TrainingRun run, String name, String event) throws IOException {
      Files.writeString(
          file(run, name), event + "\n", StandardOpenOption.CREATE, StandardOpenOption.APPEND);
    }

    static List<String> events(TrainingRun run, String name) throws IOException {
      Path file = file(run, name);
      return Files.exists(file) ? Files.readAllLines(file) : List.of();
    }
  }
}
