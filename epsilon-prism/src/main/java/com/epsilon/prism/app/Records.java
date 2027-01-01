package com.epsilon.prism.app;

import com.epsilon.agent.app.Context;
import com.epsilon.agent.app.Named;
import com.epsilon.agent.app.Outcome;
import com.epsilon.agent.play.TableLoop;
import com.epsilon.agent.play.TableSettings;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.runtime.InferenceSettings;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Resources;
import com.epsilon.prism.play.Player;
import com.epsilon.prism.play.SelfPlayRecords;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/**
 * 自己対局の半荘を牌譜に書く（{@link SelfPlayRecords}）。候補を指定した数の席に座らせ、残りの席には相手を座らせる。
 *
 * @param model 候補の打ち手
 * @param out 書き出すディレクトリ
 * @param opponent 相手の打ち手
 * @param variant ルール。無ければ、PRISM のモデルがあればそのルール、無ければ四人打ち
 * @param seats 候補を座らせる席の数。無ければ全ての席
 * @param games 半荘の数
 * @param firstGame 最初の半荘の番号
 * @param seed 牌山の種。牌山は種と半荘の番号で決まる
 */
@Named(value = "records", doc = "Write self-play games as Tenhou game records")
public record Records(
    @Key(doc = "Candidate player (" + PlayCommand.PLAYER + ")", presence = Presence.REQUIRED)
        String model,
    @Key(doc = "Output directory", presence = Presence.REQUIRED) Path out,
    @Key(doc = "Opponent player (same forms as the candidate)", value = "heuristic")
        String opponent,
    @Key(
            doc = "Rules (default: those of a PRISM model, four players for others)",
            presence = Presence.ABSENT)
        Variant variant,
    @Key(doc = "Number of candidate seats (default: every seat)", presence = Presence.ABSENT)
        @Range(min = 1)
        Integer seats,
    @Key(doc = "Number of games", value = "1024") @Range(min = 1) int games,
    @Key(doc = "Number of the first game", value = "0") @Range(min = 0) long firstGame,
    @Key(doc = "Seed of the walls", value = "20261010") long seed,
    @Key(doc = "Inference devices and batches (uses the first device)") InferenceSettings inference,
    @Key(doc = "Threads and concurrent games") TableSettings table)
    implements PlayCommand {

  @Override
  public Outcome run(Context<Record> context) throws Exception {
    Player candidate = Player.parse(model);
    Player rival = Player.parse(opponent);
    Variant rules = Player.variant(variant, candidate, rival);
    if (seats != null && seats > rules.seats()) {
      throw new SettingsException(
          List.of("The candidate takes at most " + rules.seats() + " seats, not " + seats));
    }
    PolicyOptions options = PolicyOptions.of(inference, 0);
    try (var resources = new Resources()) {
      var runtime = resources.add(new NetworkRuntime(inference));
      var loop = resources.add(new TableLoop(table));
      SelfPlayRecords.Result result =
          SelfPlayRecords.write(
              loop,
              resources.add(candidate.open(rules, options, runtime)),
              resources.add(rival.open(rules, options, runtime)),
              seats == null ? rules.seats() : seats,
              games,
              firstGame,
              seed,
              out);
      return Outcome.ok(
          String.format(
              Locale.ROOT,
              "games=%d rounds=%d seconds=%.1f games/s=%.2f",
              result.games(),
              result.rounds(),
              result.seconds(),
              result.games() / result.seconds()));
    }
  }
}
