package com.epsilon.reviewer.model;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.reviewer.document.ModelInfo;

/**
 * モデルの 1 つのバージョン。
 *
 * @param revision 重みを見分ける名前
 */
public record ModelKey(
    @Key(doc = "モデルの名前", presence = Presence.REQUIRED) String modelId,
    @Key(doc = "重みを見分ける名前", presence = Presence.REQUIRED) String revision) {
  public static ModelKey of(ModelInfo info) {
    return new ModelKey(info.modelId(), info.revision());
  }

  @Override
  public String toString() {
    return modelId + " " + revision;
  }
}
