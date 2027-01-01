package com.epsilon.prism.train;

import com.epsilon.base.torch.Torch;
import com.epsilon.prism.train.run.JvmSettings;
import com.epsilon.prism.train.run.MachineSettings;
import com.epsilon.prism.train.run.TrainingRun;
import java.lang.ProcessBuilder.Redirect;
import java.lang.management.ManagementFactory;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/** 更新と自己対戦の子のプロセスを起こすコマンド。GPU は役目ごとに 1 台だけを見せる。 */
final class ProcessCommands {

  /** 起動役の JVM の引数のうち、子には {@link JvmSettings} の値を渡す物。 */
  private static final Pattern SIZED =
      Pattern.compile(
          "-Xm[sxn].*|-XX:[+-]Use.*GC|-XX:(ActiveProcessorCount|ParallelGCThreads"
              + "|MaxDirectMemorySize|(Min|Initial|Max|SoftMax)HeapSize|(Max)?NewSize)=.*");

  /** これらの変数の JVM の引数は、起動役の引数にも現れる。子に 2 度渡さない。 */
  private static final List<String> OPTIONS =
      List.of("JAVA_TOOL_OPTIONS", "JDK_JAVA_OPTIONS", "_JAVA_OPTIONS");

  /** 見せる GPU を決める変数。HIP は、空でない最初の物を読む。 */
  private static final List<String> HIP = List.of("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES");

  /** 見せる GPU を決める変数。CUDA は、値が空なら 1 台も見せない。 */
  private static final List<String> CUDA = List.of("CUDA_VISIBLE_DEVICES");

  /** 子の中の計算は自分でスレッドに分けるので、ライブラリには 1 本ずつ使わせる。 */
  private static final Map<String, String> THREADS =
      Map.of("OMP_NUM_THREADS", "1", "MKL_NUM_THREADS", "1", "MALLOC_ARENA_MAX", "2");

  private ProcessCommands() {}

  /**
   * 先頭が更新、残りが GPU ごとの自己対戦。最後の GPU は両方を受け持つ。
   *
   * @param row 子が読む設定の行の番号
   */
  static List<ProcessBuilder> build(TrainingRun run, TrainingSettings settings, int row) {
    return build(run, settings, row, System.getenv());
  }

  /** @param inherited 起動役の環境変数 */
  static List<ProcessBuilder> build(
      TrainingRun run, TrainingSettings settings, int row, Map<String, String> inherited) {
    var commands = new ArrayList<ProcessBuilder>();
    MachineSettings machine = settings.machine();
    List<Integer> gpus = machine.gpus();
    commands.add(
        command(
            run.log("trainer"),
            gpus.getLast(),
            trainer(settings),
            TrainingProcess.trainer(run, row),
            inherited));
    for (int i = 0; i < gpus.size(); i++) {
      commands.add(
          command(
              run.log("collector-" + i),
              gpus.get(i),
              machine.collector().arguments(),
              TrainingProcess.collector(run, row, i),
              inherited));
    }
    return commands;
  }

  /** 更新のプロセスの JVM の引数。ダイレクトバッファの上限を、既定の値であるヒープの大きさに、先に用意する入力の分を足した所に置く。 */
  private static List<String> trainer(TrainingSettings settings) {
    JvmSettings jvm = settings.machine().trainer();
    long direct = jvm.heap() + Math.ceilDiv(BatchPlanner.inputBytes(settings), 1 << 20);
    var arguments = new ArrayList<>(jvm.arguments());
    arguments.add("-XX:MaxDirectMemorySize=" + direct + "m");
    return arguments;
  }

  private static ProcessBuilder command(
      Path output,
      int gpu,
      List<String> jvm,
      List<String> arguments,
      Map<String, String> inherited) {
    var command = new ArrayList<String>();
    command.add(Path.of(System.getProperty("java.home"), "bin", "java").toString());
    for (String argument : ManagementFactory.getRuntimeMXBean().getInputArguments()) {
      if (!SIZED.matcher(argument).matches()) command.add(argument);
    }
    command.addAll(jvm);
    command.add("-cp");
    command.add(System.getProperty("java.class.path"));
    command.add(TrainingProcess.class.getName());
    command.addAll(arguments);
    var builder =
        new ProcessBuilder(command)
            .redirectErrorStream(true)
            .redirectOutput(Redirect.appendTo(output.toFile()));
    Map<String, String> environment = builder.environment();
    environment.clear();
    environment.putAll(inherited);
    OPTIONS.forEach(environment::remove);
    THREADS.forEach(environment::putIfAbsent);
    show(gpu, Torch.flavor(), environment);
    return builder;
  }

  /**
   * 起動役に見えている GPU のうち、gpu 番目の 1 台だけを見せる。
   *
   * @param flavor {@link Torch#flavor}
   */
  static void show(int gpu, String flavor, Map<String, String> environment) {
    boolean cuda = flavor != null && flavor.startsWith("cu");
    List<String> names = cuda ? CUDA : HIP;
    String device = Integer.toString(gpu);
    for (String name : names) {
      String visible = environment.get(name);
      if (visible == null || visible.isEmpty() && !cuda) continue;
      List<String> devices =
          Stream.of(visible.split(","))
              .map(String::strip)
              .takeWhile(id -> !id.isEmpty() && !id.equals("-1"))
              .toList();
      if (gpu >= devices.size()) {
        throw new IllegalArgumentException(
            "machine.gpus: GPU " + gpu + " is not visible: " + name + "=" + visible);
      }
      device = devices.get(gpu);
      break;
    }
    environment.put(names.getFirst(), device);
  }
}
