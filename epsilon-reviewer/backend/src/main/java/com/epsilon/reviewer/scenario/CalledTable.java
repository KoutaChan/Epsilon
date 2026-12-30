package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.EventLog;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.tile.TileSet;
import com.epsilon.reviewer.view.MeldView;
import com.epsilon.reviewer.view.PlayerState;
import com.epsilon.reviewer.view.RiverTile;
import com.epsilon.reviewer.view.TableView;
import com.epsilon.reviewer.view.TileCode;
import java.util.List;
import java.util.stream.IntStream;

/** 判断する席が鳴いた後の、表示用の局面。席から見える卓に無い他家の伏せた牌だけは、判断の時点の表示から取る。 */
final class CalledTable {
  private final SeatView view;
  private final TableView before;

  private CalledTable(SeatView view, TableView before) {
    this.view = view;
    this.before = before;
  }

  /**
   * @param view 鳴いた席から見える、鳴いた後の卓
   * @param before 判断の時点の表示用の局面
   */
  static TableView of(SeatView view, TableView before) {
    var called = new CalledTable(view, before);
    return new TableView(
        IntStream.range(0, view.variant().seats()).mapToObj(called::player).toList(),
        IntStream.range(0, view.indicatorCount())
            .mapToObj(index -> TileCode.of(view.variant().tiles(), view.indicator(index)))
            .toList(),
        view.honba(),
        view.kyotaku(),
        view.liveLeft(),
        view.current());
  }

  private PlayerState player(int seat) {
    boolean own = seat == view.seat();
    PlayerState hidden = before.players().get(seat);
    List<RiverTile> river =
        IntStream.range(0, view.events().riverSize(seat))
            .mapToObj(index -> riverTile(view.events().river(seat, index)))
            .toList();
    return new PlayerState(
        view.score(seat),
        river.stream().anyMatch(RiverTile::riichi),
        own ? ownHand() : hidden.hand(),
        own ? null : hidden.draw(),
        river,
        IntStream.range(0, view.meldCount(seat))
            .mapToObj(
                index -> MeldView.of(Meld.of(view.meld(seat, index)), seat, view.variant().seats()))
            .toList(),
        view.nuki(seat));
  }

  private List<String> ownHand() {
    TileSet tiles = view.variant().tiles();
    return IntStream.range(0, tiles.size())
        .map(tiles::physicalId)
        .filter(view::holds)
        .mapToObj(tile -> TileCode.of(tiles, tile))
        .toList();
  }

  private RiverTile riverTile(int event) {
    EventLog events = view.events();
    return new RiverTile(
        TileCode.of(events.tile(event), events.red(event)),
        events.tsumogiri(event),
        events.riichi(event),
        events.calledBy(event) != EventLog.NONE);
  }
}
