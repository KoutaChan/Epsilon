package com.epsilon.prism.play;

import com.epsilon.agent.policy.ModelFamily;
import com.epsilon.agent.policy.Policy;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.model.ModelHeader;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/**
 * コマンドで指定した打ち手。
 *
 * @param series 打ち手の系列
 * @param checkpoint モデルを保存したディレクトリ。モデルを持たない系列では null
 */
public record Player(Series series, Path checkpoint) {

  private static final char SEPARATOR = ':';

  /**
   * 指定を読む。{@code prism:DIR}・{@code nano:DIR}・{@code major:DIR}・{@code heuristic} のどれかで、系列を書かなければ PRISM と
   * みなす。PRISM のディレクトリは、方策のディレクトリか、学習の run のディレクトリ（最新の方策で打つ）。
   *
   * @throws SettingsException 指定を読めないか、PRISM の方策が無い
   */
  public static Player parse(String text) {
    try {
      Series.Spec spec =
          named(text) ? Series.parse(text) : new Series.Spec(Series.PRISM, Path.of(text));
      return new Player(
          spec.series(),
          spec.series() == Series.PRISM
              ? PolicyCheckpoint.latest(spec.checkpoint()).directory()
              : spec.checkpoint());
    } catch (IllegalArgumentException | IOException invalid) {
      throw new SettingsException(
          List.of("Cannot use the player " + text + ": " + invalid.getMessage()));
    }
  }

  private static boolean named(String text) {
    int end = text.indexOf(SEPARATOR);
    String prefix = end < 0 ? text : text.substring(0, end);
    for (Series series : Series.values()) {
      if (series.prefix().equals(prefix) && series.checkpointed() == end >= 0) return true;
    }
    return false;
  }

  /** 卓のルールを決める。指定が無ければ PRISM のモデルのルールで、モデルからも決まらなければ四人打ち。 */
  public static Variant variant(Variant requested, Player... players) throws IOException {
    if (requested != null) return requested;
    for (Player player : players) {
      if (player.series == Series.PRISM) {
        Path model = new PolicyCheckpoint(player.checkpoint).model();
        return ModelHeader.read(model).format().variant();
      }
    }
    return Variant.TENHOU_4P;
  }

  /**
   * 方策を開く。専用カーネルは PRISM だけが使う。
   *
   * @param runtime GPU の計算を載せるランタイム。null なら方策が自分のランタイムを持つ
   */
  public Policy open(Variant variant, PolicyOptions options, NetworkRuntime runtime)
      throws IOException {
    PolicyOptions own =
        series == Series.PRISM
            ? options
            : new PolicyOptions(
                options.device(), options.precision(), options.maxBatch(), Kernels.EAGER);
    return ModelFamily.of(series).open(checkpoint, variant, own, runtime);
  }
}
