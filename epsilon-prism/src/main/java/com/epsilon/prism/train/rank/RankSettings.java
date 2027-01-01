package com.epsilon.prism.train.rank;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.grp.GrpField;
import com.epsilon.grp.GrpShape;
import com.epsilon.mahjong.rules.Variant;
import java.util.EnumSet;

/** 局末の状態から最終順位を見込むモデルの大きさと、作り直し方。 */
public record RankSettings(
    @Key(doc = "確率を平均するモデルの数", value = "4") @Range(min = 1, max = 8) int members,
    @Key(doc = "隠れ層の幅", value = "128") @Range(min = 1, max = 1024) int hidden,
    @Key(doc = "作り直しに使う、新しい方からの半荘の数", value = "524288") @Range(min = 256, max = 1 << 21) int games,
    @Key(doc = "初めてモデルを作るのに要る半荘の数", value = "8192") @Range(min = 256) int first,
    @Key(doc = "白紙から作る時の学習率。1 回の作り直しの間に 0 まで下げる", value = "0.003")
        @Range(min = 0, minInclusive = false, max = 0.1)
        double scratchRate,
    @Key(doc = "今のモデルの続きから作り直す時の学習率。1 回の作り直しの間に 0 まで下げる", value = "0.002")
        @Range(min = 0, minInclusive = false, max = 0.1)
        double warmRate,
    @Key(doc = "1 回の更新に使う局末の数", value = "4096") @Range(min = 1) int rows,
    @Key(doc = "1 回の作り直しで 1 つのモデルを更新する、およその回数。半荘が多い時も、少なくとも 2 周する", value = "1000") @Range(min = 1)
        int steps,
    @Key(doc = "計算に使う CPU のスレッド数", value = "1") @Range(min = 1, max = 16) int threads) {

  public RankSettings {
    if (games < first) {
      throw new IllegalArgumentException("games must not be less than first: " + games);
    }
  }

  public GrpShape shape(Variant variant) {
    var fields =
        EnumSet.of(
            GrpField.ROUND,
            GrpField.HONBA,
            GrpField.KYOTAKU,
            GrpField.SCORE,
            GrpField.RANK,
            GrpField.GAP);
    return new GrpShape(variant, fields, hidden, false);
  }
}
