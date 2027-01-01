package com.epsilon.prism.train.run;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import java.util.HashSet;
import java.util.List;

/** 学習に使う GPU と、子のプロセスの設定。 */
public record MachineSettings(
    @Key(doc = "使う GPU の番号。起動した時に見えている中で数える。どれも自己対戦を進め、最後の GPU は更新も受け持つ", value = "[0]")
        List<@Range(min = 0) Integer> gpus,
    @Key(
            doc = "更新をするプロセス",
            value = "{heap = 4400, initial = 2048, young = 600, processors = 12, gcThreads = 6}")
        JvmSettings trainer,
    @Key(doc = "自己対戦をするプロセス") JvmSettings collector) {

  public MachineSettings {
    if (gpus.isEmpty() || new HashSet<>(gpus).size() != gpus.size()) {
      throw new IllegalArgumentException("gpus must list distinct devices: " + gpus);
    }
  }
}
