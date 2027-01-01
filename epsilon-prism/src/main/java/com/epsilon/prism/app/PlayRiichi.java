package com.epsilon.prism.app;

import com.epsilon.agent.app.Context;
import com.epsilon.agent.app.Named;
import com.epsilon.agent.app.Outcome;
import com.epsilon.agent.policy.ClientSeat;
import com.epsilon.agent.policy.Policy;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.client.riichi.RiichiClient;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.DrawOrder;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.play.Player;
import java.util.List;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * RiichiLab のランク戦を打つ（{@link RiichiClient}）。
 *
 * @param model 打ち手
 * @param games 打ち終える対局の数（0 なら止めるまで打つ）
 * @param variant ルール。無ければ、PRISM のモデルがあればそのルール、無ければ四人打ち
 * @param policy 方策を開く設定
 * @param token 接続のトークン。設定ファイルだけに書ける
 */
@Named(value = "play-riichi", doc = "Play RiichiLab ranked games")
public record PlayRiichi(
    @Key(doc = "Player (" + PlayCommand.PLAYER + ")", presence = Presence.REQUIRED) String model,
    @Key(doc = "Number of games to finish (0: play until stopped)", value = "0") @Range(min = 0)
        int games,
    @Key(
            doc = "Rules (default: those of a PRISM model, four players for others)",
            presence = Presence.ABSENT)
        Variant variant,
    @Key(doc = "Settings for opening the policy") PolicyOptions policy,
    @Key(doc = "Connection token (settings file only)", presence = Presence.ABSENT, secret = true)
        String token)
    implements PlayCommand {

  private static final Logger log = LoggerFactory.getLogger(PlayRiichi.class);

  @Override
  public Outcome run(Context<Record> context) throws Exception {
    if (token == null || token.isBlank()) {
      throw new SettingsException(
          List.of("Set play-riichi.token in the settings file before play-riichi"));
    }
    Player player = Player.parse(model);
    Variant rules = Player.variant(variant, player);
    try (Policy opened = player.open(rules, policy, null)) {
      warmUp(opened);
      log.info("RiichiLab player {} ready: variant={} games={}", opened.label(), rules, games);
      RiichiClient.Result result =
          RiichiClient.play(token, rules, games, () -> new ClientSeat(opened));
      return Outcome.ok(
          "player="
              + opened.label()
              + " completedGames="
              + result.completedGames()
              + " interruptedGames="
              + result.interruptedGames());
    }
  }

  /** 新しい半荘の最初の判断を 1 回打ち、初めて計算するときの遅れを対局の前に済ませる。 */
  static void warmUp(Policy policy) {
    var engine = new Engine(policy.variant());
    var workspace = new RuleWorkspace(policy.variant());
    engine.startGame(0L, DrawOrder.SEAT_STREAMS);
    if (engine.advance(workspace) != Boundary.DECISIONS) {
      throw new IllegalStateException("A new game starts without a decision");
    }
    Decisions decisions = engine.decisions();
    new ClientSeat(policy).decide(engine.view(decisions.seat(0)), decisions, 0);
  }
}
