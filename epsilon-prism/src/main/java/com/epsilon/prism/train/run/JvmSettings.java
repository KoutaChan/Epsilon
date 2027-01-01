package com.epsilon.prism.train.run;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import java.util.ArrayList;
import java.util.List;

/** 子のプロセスの Java の設定。 */
public record JvmSettings(
    @Key(doc = "ヒープの最大（MiB）", value = "4096") @Range(min = 1) int heap,
    @Key(doc = "ヒープの初め（MiB）", value = "2048") @Range(min = 1) int initial,
    @Key(doc = "若い世代の大きさ（MiB）。0 なら Java に任せる", value = "0") @Range(min = 0) int young,
    @Key(doc = "使うプロセッサーの数", value = "16") @Range(min = 1) int processors,
    @Key(doc = "GC のスレッド数", value = "8") @Range(min = 1) int gcThreads) {

  public JvmSettings {
    if (initial > heap || young >= heap) {
      throw new IllegalArgumentException("initial and young must fit within heap: " + heap);
    }
  }

  /** java コマンドに渡す引数。 */
  public List<String> arguments() {
    var arguments = new ArrayList<String>();
    arguments.add("-Xmx" + heap + "m");
    arguments.add("-Xms" + initial + "m");
    if (young > 0) arguments.add("-Xmn" + young + "m");
    arguments.add("-XX:ActiveProcessorCount=" + processors);
    arguments.add("-XX:+UseParallelGC");
    arguments.add("-XX:ParallelGCThreads=" + gcThreads);
    return arguments;
  }
}
