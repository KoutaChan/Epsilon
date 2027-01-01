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
import com.epsilon.mahjong.client.tenhou.TenhouClient;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.play.Player;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 天鳳の個室で打つ（{@link TenhouClient}）。半荘ごとに接続し直す。
 *
 * @param model 打ち手
 * @param room 個室の番号
 * @param name 天鳳で名乗る名前
 * @param games 打つ半荘の数
 * @param variant ルール。無ければ、PRISM のモデルがあればそのルール、無ければ四人打ち
 * @param policy 方策を開く設定
 */
@Named(value = "play-tenhou", doc = "Play in a Tenhou private lobby")
public record PlayTenhou(
    @Key(doc = "Player (" + PlayCommand.PLAYER + ")", presence = Presence.REQUIRED) String model,
    @Key(doc = "Lobby number", presence = Presence.REQUIRED) String room,
    @Key(doc = "Name shown on Tenhou", value = "NoName") String name,
    @Key(doc = "Number of games to play (reconnects for each game)", value = "1") @Range(min = 1)
        int games,
    @Key(
            doc = "Rules (default: those of a PRISM model, four players for others)",
            presence = Presence.ABSENT)
        Variant variant,
    @Key(doc = "Settings for opening the policy") PolicyOptions policy)
    implements PlayCommand {

  private static final Logger log = LoggerFactory.getLogger(PlayTenhou.class);

  @Override
  public Outcome run(Context<Record> context) throws Exception {
    Player player = Player.parse(model);
    Variant rules = Player.variant(variant, player);
    long mismatched = 0;
    try (Policy opened = player.open(rules, policy, null)) {
      log.info("Tenhou room {} as {}: {} on {}", room, name, opened.label(), policy.device());
      for (int game = 1; game <= games; game++) {
        int rounds =
            TenhouClient.play(TenhouClient.SERVER, rules, room, name, new ClientSeat(opened));
        mismatched += rounds;
        log.info("Tenhou game {} finished: mismatchedRounds={}", game, rounds);
      }
    }
    return Outcome.ok("games=" + games + " mismatchedRounds=" + mismatched);
  }
}
