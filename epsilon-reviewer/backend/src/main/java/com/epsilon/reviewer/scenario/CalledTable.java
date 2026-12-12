package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.tile.TileSet;
import com.epsilon.reviewer.view.MeldLayout;
import com.epsilon.reviewer.view.MeldView;
import com.epsilon.reviewer.view.PlayerState;
import com.epsilon.reviewer.view.TableView;
import com.epsilon.reviewer.view.TileCode;
import java.util.ArrayList;
import java.util.List;

/**
 * もしもで判断する席が鳴いた後の、表示用の局面。席から見える卓は他家の伏せた牌を持たないので、取る元を分ける。鳴いた席の手牌・面子・
 * 手番と、点・供託は席から見える卓から取る（鳴かれた立直の宣言牌の立直棒は、鳴く前に払われている）。他家と河は判断の時点の表示から
 * 取り、鳴かれた牌に印を付ける。
 */
final class CalledTable {
  private CalledTable() {}

  /**
   * @param view 鳴いた席から見える、鳴いた後の卓
   * @param shown 鳴く前の、判断の時点の表示用の局面
   */
  static TableView of(SeatView view, TableView shown) {
    int seat = view.seat();
    int seats = view.variant().seats();
    TileSet tiles = view.variant().tiles();
    List<String> hand = new ArrayList<>(14);
    for (int index = 0; index < tiles.size(); index++) {
      int tile = tiles.physicalId(index);
      if (view.holds(tile)) hand.add(TileCode.of(tiles, tile));
    }
    List<MeldView> shownMelds = new ArrayList<>(view.meldCount(seat));
    for (int index = 0; index < view.meldCount(seat); index++)
      shownMelds.add(MeldLayout.of(view.meld(seat, index), seat, seats));
    int called = view.meld(seat, view.meldCount(seat) - 1);
    int from = Meld.of(called).source().seat(seat, seats);
    List<PlayerState> players = new ArrayList<>(seats);
    for (int player = 0; player < seats; player++)
      players.add(shown.players().get(player).withScore(view.score(player)));
    PlayerState own = players.get(seat);
    players.set(
        seat,
        new PlayerState(
            own.score(),
            own.riichi(),
            List.copyOf(hand),
            null,
            own.river(),
            List.copyOf(shownMelds),
            view.nuki(seat)));
    PlayerState discarder = players.get(from);
    int last = discarder.river().size() - 1;
    players.set(from, discarder.withRiverTile(last, discarder.river().get(last).asCalled()));
    return new TableView(
        List.copyOf(players), shown.dora(), shown.honba(), view.kyotaku(), shown.remaining(), seat);
  }
}
