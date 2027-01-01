package com.epsilon.prism.train;

import com.epsilon.agent.run.RunDirectory;
import com.epsilon.agent.settings.BaseLayer;
import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Presence;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.train.collect.CollectSettings;
import com.epsilon.prism.train.learn.NetworkSettings;
import com.epsilon.prism.train.learn.ObjectiveSettings;
import com.epsilon.prism.train.learn.UpdateSettings;
import com.epsilon.prism.train.rank.RankSettings;
import com.epsilon.prism.train.replay.ReplaySettings;
import com.epsilon.prism.train.run.MachineSettings;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** 1 つの学習の設定。 */
public record TrainingSettings(
    @Key(doc = "ルール", value = "TENHOU_4P", change = Change.FIXED) Variant variant,
    @Key(doc = "初期値・牌山・手の選び方の乱数の種", value = "1", change = Change.FIXED) long seed,
    @Key(
            doc = "重み・最適化の状態・方策の番号を引き継ぐ、別の学習のディレクトリ。無ければ白紙から始める",
            presence = Presence.ABSENT,
            change = Change.FIXED)
        Path start,
    @Key(doc = "最終順位の配点", change = Change.FIXED) RewardSettings reward,
    @Key(doc = "ネットワークの形", change = Change.FIXED) NetworkSettings network,
    @Key(doc = "損失", change = Change.MACHINE) ObjectiveSettings objective,
    @Key(doc = "更新", change = Change.MACHINE) UpdateSettings update,
    @Key(doc = "公開と学習率の周期", change = Change.MACHINE) ScheduleSettings schedule,
    @Key(doc = "自己対戦", change = Change.MACHINE) CollectSettings collect,
    @Key(doc = "比較の置き場", change = Change.MACHINE) ReplaySettings replay,
    @Key(doc = "局末の順位の見込み", change = Change.MACHINE) RankSettings ranks,
    @Key(doc = "使う機械", change = Change.MACHINE) MachineSettings machine) {

  /** ルールごとの既定値。 */
  public static final BaseLayer RULES = new BaseLayer("variant", TrainingSettings::defaults);

  public TrainingSettings {
    if (reward.points().size() != variant.seats()) {
      throw new IllegalArgumentException(
          "reward.points must list " + variant.seats() + " ranks for " + variant);
    }
    PrismShape.V4 shape = network.shape();
    update.requireFits(shape, shape.format(variant));
  }

  /** 学ぶネットワークの形と配点。 */
  ModelHeader header() {
    PrismShape.V4 shape = network.shape();
    return new ModelHeader(shape.format(variant), shape, reward.reward());
  }

  /**
   * 引き継ぐ学習に壊れていない状態があり、ルールとネットワークの形が同じか。
   *
   * @param run この設定で学ぶディレクトリ。もう状態を保存していれば、引き継ぐ学習は読まないので、確かめない。決まっていなければ null
   */
  public List<String> problems(RunDirectory run) {
    boolean started = run != null && Files.exists(new TrainingRun(run).state());
    if (start == null || started) return List.of();
    ModelHeader wanted = header();
    ModelHeader saved;
    try {
      if (Trainer.saved(new TrainingRun(start)) < 0) {
        return List.of("start: no saved training state in " + start);
      }
      saved = ModelHeader.read(PolicyCheckpoint.latest(start).model());
    } catch (IOException unreadable) {
      return List.of("start: " + unreadable.getMessage());
    }
    if (saved.format().equals(wanted.format()) && saved.shape().equals(wanted.shape())) {
      return List.of();
    }
    return List.of(
        "start: %s has learned %s for %s, not %s for %s"
            .formatted(
                start,
                saved.shape(),
                saved.format().variant(),
                wanted.shape(),
                wanted.format().variant()));
  }

  private static Layer defaults(String name) {
    String text =
        switch (Variant.valueOf(name)) {
          case TENHOU_4P -> "";
          case TENHOU_3P ->
              """
              reward.points = [1.0, 0.0, -1.0]
              collect.sampling.main.other = 0.15
              collect.sampling.branch.other = 0.015
              """;
        };
    return Layer.parse("the defaults of " + name, Layer.Source.BUNDLED, text);
  }
}
