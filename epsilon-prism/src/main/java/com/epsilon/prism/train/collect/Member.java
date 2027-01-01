package com.epsilon.prism.train.collect;

import com.epsilon.prism.Resources;
import java.util.ArrayList;
import java.util.List;

/** 自己対戦に使う 1 本のネットワーク。2 つの席のうち、前の方策の局が残っていない方に次の方策を載せる。 */
final class Member {
  static final int SLOTS = 2;

  final Progress progress;

  /** 席ごとの推論の受付。 */
  final List<InferencePool> pools = new ArrayList<>();

  private final Policies source;
  private final int[] streams;
  private final Policy[] policies = new Policy[SLOTS];
  private Policy current;

  /** 今の方策で見積もりを試みたか。候補に差が無い時も、次の区切りまでは待つ。 */
  private boolean attempted;

  /**
   * @param network source のうち、この対局で使うネットワーク
   * @param streams 使うストリームの番号
   * @param limit ほかの要求を待たずに計算を始める行数
   */
  Member(
      Progress progress,
      Policies source,
      int network,
      int[] streams,
      int limit,
      Resources resources) {
    this.progress = progress;
    this.source = source;
    this.streams = streams;
    for (int slot = 0; slot < SLOTS; slot++) {
      var ports = new ArrayList<Inference>();
      for (int stream : streams) ports.addAll(source.ports(slot, stream, network));
      pools.add(resources.add(new InferencePool(ports, limit)));
    }
  }

  /** 新しく始める局で使う方策の番号。まだ無ければ −1。 */
  int version() {
    return current == null ? -1 : current.version;
  }

  /**
   * source が読んだ version の方策に替える。載せる席に前の方策の局が残っている間は、今の方策のまま続ける。
   *
   * <p>方策が同じでも、打ち始めに材料がそろった時と、材料の偏りが減る頃には、局面を選ぶ見積もりを作り直す。
   *
   * @param due 材料の偏りが減る頃か
   */
  void renew(int version, boolean due) throws Exception {
    if (version == version()) {
      if (attempted && !due) return;
      var next = estimate(version, current.network);
      if (next != null) current.worth = next;
      return;
    }
    int slot = current == null ? 0 : (current.slot + 1) % SLOTS;
    if (policies[slot] != null && !policies[slot].idle()) return;
    for (int stream : streams) source.publish(slot, stream);
    var pool = pools.get(slot);
    current = new Policy(slot, version, pool, estimate(version, pool));
    policies[slot] = current;
    progress.publish(current);
  }

  private Worth estimate(int version, Inference network) throws Exception {
    attempted = progress.sampler.ready(version);
    return attempted ? progress.sampler.prepare(version, network) : null;
  }
}
