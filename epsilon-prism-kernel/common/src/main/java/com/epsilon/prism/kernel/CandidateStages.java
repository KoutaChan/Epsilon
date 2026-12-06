package com.epsilon.prism.kernel;

import java.util.List;

/** 候補層の段の組み方。並びは native の CandidateStages と同じ。 */
public enum CandidateStages {
  /** 遷移ごとの Cross-Attention と FFN の 1 段だけ。打牌の値は候補層が書く。 */
  ONE,
  /** 1 段目の後に 2 段目を持つ。2 段目は Attention だけで、遷移ごとに局・席・牌とイベントを読み直す。打牌の値はイベントの再読後に書く。 */
  REREAD,
  /** 1 段目の後に 2 段目を持つ。2 段目は Attention だけで、遷移ごとに局・席・牌だけを読み直す。打牌の値は再読後に書く。 */
  FIXED_REREAD;

  /** 2 段目を持つなら true。 */
  public boolean reread() {
    return this != ONE;
  }

  /** 2 段目がイベントも読むなら true。 */
  public boolean events() {
    return this == REREAD;
  }

  /** 宣言の段の並びの中で、2 段目に当たる段。2 段目が無ければ null。 */
  public ModelSchema.Stage stage() {
    return switch (this) {
      case ONE -> null;
      case REREAD -> ModelSchema.Stage.EVENT_REREAD;
      case FIXED_REREAD -> ModelSchema.Stage.FIXED_REREAD;
    };
  }

  /** 宣言の段の並びから、候補層の段の組み方を読む。 */
  public static CandidateStages of(List<ModelSchema.Stage> stages) {
    if (stages.contains(ModelSchema.Stage.EVENT_REREAD)) return REREAD;
    return stages.contains(ModelSchema.Stage.FIXED_REREAD) ? FIXED_REREAD : ONE;
  }
}
