package com.epsilon.prism.app;

import com.epsilon.agent.app.Command;
import com.epsilon.agent.app.Context;
import com.epsilon.agent.app.Exit;
import com.epsilon.agent.app.Named;
import com.epsilon.agent.app.Outcome;
import com.epsilon.agent.app.Reads;
import com.epsilon.agent.run.Ending;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.train.Supervisor;
import com.epsilon.prism.train.TrainingSettings;
import java.nio.file.Path;
import java.time.Duration;

/**
 * {@code settings create} で作った run で学習する。止めた run なら、保存した所から続ける。SIGTERM・SIGINT と control の要求で、保存して止まる。
 *
 * @param run run のディレクトリ
 * @param minutes この時間が過ぎたら、保存して終わる。無ければ、設定の行数まで学ぶ
 */
@Named(value = "train", doc = "Train the policy of a run directory", reads = Reads.RUN)
public record Train(
    @Key(doc = "Run directory", presence = Presence.REQUIRED) Path run,
    @Key(doc = "Save and exit after this many minutes", presence = Presence.ABSENT) @Range(min = 1)
        Integer minutes)
    implements Command<TrainingSettings> {

  @Override
  public Outcome run(Context<TrainingSettings> context) throws Exception {
    Duration limit = minutes == null ? null : Duration.ofMinutes(minutes);
    return outcome(Supervisor.run(run, limit, context.signals()::requested));
  }

  private static Outcome outcome(Ending ending) {
    return switch (ending) {
      case FINISHED -> Outcome.ok("finished the training");
      case LIMIT -> Outcome.ok("saved at the time limit");
      case STOPPED -> new Outcome(Exit.STOPPED, "saved and stopped");
      case RESTART -> new Outcome(Exit.RESTART, "saved and stopped to restart");
      case YIELD -> new Outcome(Exit.YIELD, "saved and stopped to yield the GPUs");
      case REFUSED -> new Outcome(Exit.USAGE, "the training cannot continue (see status.json)");
    };
  }
}
