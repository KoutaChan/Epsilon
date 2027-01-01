package com.epsilon.prism.app;

import com.epsilon.agent.app.Context;
import com.epsilon.agent.app.Named;
import com.epsilon.agent.app.Outcome;
import com.epsilon.agent.eval.Split;
import com.epsilon.agent.play.TableSettings;
import com.epsilon.agent.runtime.InferenceSettings;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.eval.Match;
import com.epsilon.prism.eval.MatchPlan;
import com.epsilon.prism.eval.MatchResult;
import com.epsilon.prism.play.Player;
import java.util.List;
import java.util.Locale;

/**
 * 2 つの打ち手を同じ牌山で対戦させ、平均順位・順位の割合・打ち方を候補と相手で比べた表を書く（{@link Match}）。
 *
 * @param model 候補の打ち手
 * @param opponent 相手の打ち手
 * @param variant ルール。無ければ、PRISM のモデルがあればそのルール、無ければ四人打ち
 * @param split 候補と相手の席の数（{@code 2v2} など）。無ければ候補が 1 席
 * @param walls 牌山の数。牌山ごとに、席の並びの全ての通りを 1 半荘ずつ打つ
 * @param seed 牌山の種
 * @param firstWall 最初の牌山の番号
 * @param points 1 位から順に並べた、順位の点
 */
@Named(value = "evaluate", doc = "Play a match between two players on the same walls")
public record Evaluate(
    @Key(doc = "Candidate player (" + PlayCommand.PLAYER + ")", presence = Presence.REQUIRED)
        String model,
    @Key(doc = "Opponent player (same forms as the candidate)", presence = Presence.REQUIRED)
        String opponent,
    @Key(
            doc = "Rules (default: those of a PRISM model, four players for others)",
            presence = Presence.ABSENT)
        Variant variant,
    @Key(
            doc = "Seats of the two sides, such as 2v2 (default: one candidate seat)",
            presence = Presence.ABSENT)
        String split,
    @Key(doc = "Number of walls, each played once in every seating", value = "1000") @Range(min = 2)
        int walls,
    @Key(doc = "Seed of the walls", value = "20261010") long seed,
    @Key(doc = "Number of the first wall", value = "0") @Range(min = 0) long firstWall,
    @Key(doc = "Points of the places from first to last, compared as well when set", value = "[]")
        List<Double> points,
    @Key(doc = "Inference devices and batches") InferenceSettings inference,
    @Key(doc = "Threads and concurrent games") TableSettings table)
    implements PlayCommand {

  @Override
  public Outcome run(Context<Record> context) throws Exception {
    Player candidate = Player.parse(model);
    Player rival = Player.parse(opponent);
    MatchResult result =
        Match.play(
            plan(Player.variant(variant, candidate, rival)), candidate, rival, inference, table);
    context.out().print(result.table());
    return Outcome.ok(
        String.format(
            Locale.ROOT,
            "walls=%d games=%d rank=%+.4f error=%.4f",
            walls,
            result.games(),
            result.rank().mean(),
            result.rank().error()));
  }

  private MatchPlan plan(Variant rules) {
    try {
      Split seats = split == null ? Split.oneAgainstRest(rules) : Split.parse(split, 2, rules);
      return new MatchPlan(rules, seats, seed, firstWall, walls, points);
    } catch (IllegalArgumentException invalid) {
      throw new SettingsException(List.of(invalid.getMessage()));
    }
  }
}
