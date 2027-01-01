package com.epsilon.agent.play;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.rules.Variant;
import java.util.concurrent.atomic.LongAdder;

/** {@link TableLoop#play} を 1 回呼ぶ間、全ての半荘が共有する計画と件数。 */
final class Table {

  final TablePlan plan;
  final TableHooks hooks;
  final LongAdder games = new LongAdder(), rounds = new LongAdder();

  /** 打ち手に問い合わせた判断の数と、合法手が 1 つしかなく打ち手に聞かなかった判断の数。 */
  final LongAdder queried = new LongAdder(), forced = new LongAdder();

  private final ThreadLocal<Tools> tools;

  Table(TablePlan plan, TableHooks hooks, ThreadLocal<Tools> tools) {
    this.plan = plan;
    this.hooks = hooks;
    this.tools = tools;
  }

  /** 呼んだスレッドのヘルパー。 */
  Tools tools() {
    return tools.get();
  }

  /** スレッドごとに使い回す。半荘は判断の時点ごとに別のスレッドへ移ることがある。 */
  static final class Tools {
    final RuleWorkspace workspace;
    final ObservationWriter writer;
    final Observation reader;

    Tools(Variant variant) {
      workspace = new RuleWorkspace(variant);
      writer = new ObservationWriter(variant);
      reader = new Observation(variant);
    }
  }
}
