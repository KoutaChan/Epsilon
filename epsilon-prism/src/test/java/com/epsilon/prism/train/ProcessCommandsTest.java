package com.epsilon.prism.train;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.prism.train.run.JvmSettings;
import com.epsilon.prism.train.run.TrainingRun;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.testng.annotations.Test;

public final class ProcessCommandsTest {

  private static final String ROCM = "rocm7.2";
  private static final String CUDA = "cu128";

  /** GPU ごとに自己対戦を 1 つ起こし、更新は最後の GPU に置く。 */
  @Test
  public void everyGpuCollectsAndTheLastOneAlsoTrains() {
    var settings =
        TrainingSettingsTest.read(
            """
            [machine]
            gpus = [3, 5]
            trainer = {heap = 3000, initial = 1000, young = 500, processors = 6, gcThreads = 3}
            collector = {heap = 2000, initial = 1000, processors = 8, gcThreads = 4}
            """);
    var run = new TrainingRun(Path.of("run"));
    var inherited = Map.of("JAVA_TOOL_OPTIONS", "-Xmx1g", "PATH", "/usr/bin");
    var commands = ProcessCommands.build(run, settings, 7, inherited);
    var trainer = settings.machine().trainer();
    var collector = settings.machine().collector();
    assertEquals(commands.size(), 3);
    check(commands.get(0), "5", trainer, TrainingProcess.trainer(run, 7));
    check(commands.get(1), "3", collector, TrainingProcess.collector(run, 7, 0));
    check(commands.get(2), "5", collector, TrainingProcess.collector(run, 7, 1));
  }

  /** 並べる本数や束の分け方によらず、先に用意する入力がダイレクトバッファの上限に収まる。 */
  @Test
  public void theTrainerMayHoldEveryInputItPrepares() {
    assertTrue(direct("network.networks = 1") > 4400);
    for (String text :
        List.of("network.networks = 16", "network.networks = 2\nupdate.bundle = 1")) {
      var settings = TrainingSettingsTest.read(text);
      long inputs = BatchPlanner.inputBytes(settings) >> 20;
      assertTrue(inputs > 1000, text);
      assertTrue(direct(text) >= inputs + settings.machine().trainer().heap(), text);
    }
  }

  private static long direct(String text) {
    var run = new TrainingRun(Path.of("run"));
    String name = "-XX:MaxDirectMemorySize=";
    var trainer =
        ProcessCommands.build(run, TrainingSettingsTest.read(text), 1, Map.of()).getFirst();
    String limit =
        trainer.command().stream()
            .filter(argument -> argument.startsWith(name))
            .reduce((first, last) -> last)
            .orElseThrow();
    return Long.parseLong(limit.substring(name.length(), limit.length() - 1));
  }

  /** 起動役に見えている GPU の中で数える。 */
  @Test
  public void devicesAreCountedAmongTheVisibleOnes() {
    var listed = Map.of("CUDA_VISIBLE_DEVICES", "4,GPU-3f, 6");
    for (String flavor : List.of(ROCM, CUDA)) {
      assertEquals(shown(1, flavor, Map.of()), "1");
      assertEquals(shown(1, flavor, listed), "GPU-3f");
      assertEquals(shown(2, flavor, listed), "6");
    }
    var both = Map.of("HIP_VISIBLE_DEVICES", "3", "CUDA_VISIBLE_DEVICES", "5,6");
    assertEquals(shown(0, ROCM, both), "3");
    assertEquals(shown(1, CUDA, both), "6");
    // 空の一覧は、HIP では指定が無いのと同じ。
    assertEquals(shown(1, ROCM, Map.of("CUDA_VISIBLE_DEVICES", "")), "1");
  }

  /** 起動役に見えていない GPU は、子にも見せない。 */
  @Test
  public void hiddenDevicesStayHidden() {
    for (String flavor : List.of(ROCM, CUDA)) {
      for (String visible : List.of("-1", "2", "2,-1,3")) hidden(2, flavor, visible);
      hidden(0, flavor, "-1");
    }
    hidden(0, CUDA, "");
  }

  private static void hidden(int gpu, String flavor, String visible) {
    var environment = Map.of("CUDA_VISIBLE_DEVICES", visible);
    var failure =
        expectThrows(IllegalArgumentException.class, () -> shown(gpu, flavor, environment));
    String message = "GPU " + gpu + " is not visible: CUDA_VISIBLE_DEVICES=" + visible;
    assertTrue(failure.getMessage().contains(message), failure.getMessage());
  }

  private static String shown(int gpu, String flavor, Map<String, String> before) {
    var environment = new HashMap<>(before);
    ProcessCommands.show(gpu, flavor, environment);
    return environment.get(flavor.equals(CUDA) ? "CUDA_VISIBLE_DEVICES" : "HIP_VISIBLE_DEVICES");
  }

  private static void check(
      ProcessBuilder process, String gpu, JvmSettings jvm, List<String> arguments) {
    var environment = process.environment();
    String hip = environment.get("HIP_VISIBLE_DEVICES");
    assertEquals(hip == null ? environment.get("CUDA_VISIBLE_DEVICES") : hip, gpu);
    assertFalse(environment.containsKey("JAVA_TOOL_OPTIONS"));
    assertEquals(environment.get("PATH"), "/usr/bin");
    List<String> command = process.command();
    int main = command.indexOf(TrainingProcess.class.getName());
    assertEquals(command.subList(main + 1, command.size()), arguments);
    assertEquals(
        command.subList(0, main).stream()
            .filter(argument -> argument.startsWith("-Xm") || argument.contains("GC"))
            .toList(),
        jvm.arguments().stream()
            .filter(argument -> argument.startsWith("-Xm") || argument.contains("GC"))
            .toList());
  }
}
