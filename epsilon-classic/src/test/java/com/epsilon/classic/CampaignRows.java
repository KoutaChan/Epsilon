package com.epsilon.classic;

import com.epsilon.agent.settings.Node;
import com.epsilon.agent.settings.Toml;
import java.util.LinkedHashMap;

/** 自己対戦の設定の行を作る。 */
public final class CampaignRows {

  private CampaignRows() {}

  /** 使わないキーにも既定値が記録された設定の木。 */
  public static Node.Table withRetiredDefaults(Node.Table settings) {
    Node.Table defaults =
        Toml.read(
            """
            inference.eventCache = {mode = "CAUSAL", eventsPerLane = 0, reserveFraction = 0.0625}
            table.writers = 4
            evaluation.alarmZ = 3.0
            evaluation.dropMargin = 0.01
            """,
            "defaults");
    var sections = new LinkedHashMap<>(settings.entries());
    defaults
        .entries()
        .forEach(
            (name, additions) -> {
              var section = (Node.Table) settings.get(name);
              var keys = new LinkedHashMap<>(section.entries());
              keys.putAll(((Node.Table) additions).entries());
              sections.put(name, new Node.Table(keys, section.origin()));
            });
    return new Node.Table(sections, settings.origin());
  }
}
