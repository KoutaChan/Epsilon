package com.epsilon.reviewer.view;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.EventLog;
import com.epsilon.mahjong.engine.RoundEnd;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.record.RecordedGame;
import com.epsilon.mahjong.record.RecordedGames;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.ReplayDriver;
import com.epsilon.mahjong.record.RoundResult;
import com.epsilon.mahjong.record.SceneGames;
import com.epsilon.mahjong.rules.EndKind;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.TileSet;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;
import java.util.stream.LongStream;
import java.util.stream.Stream;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 表示用の卓と和了の内訳。手をランダムに選んで打った対局と、起きにくい場面の局を、エンジンと牌譜の結果に突き合わせる。 */
public class RecordTableTest {
  @DataProvider
  public Object[][] games() {
    Stream<RecordedGame> played =
        LongStream.range(0, 60)
            .mapToObj(
                seed ->
                    RecordedGames.play(
                        seed % 3 == 0 ? Variant.TENHOU_3P : Variant.TENHOU_4P, seed, "" + seed));
    Stream<RecordedGame> scenes =
        Stream.of(
            SceneGames.doubleRon(2),
            SceneGames.threePlayerDoubleRon(),
            SceneGames.paoTsumo(),
            SceneGames.paoFeederRon(),
            SceneGames.paoSplitRon(),
            SceneGames.chankan(),
            SceneGames.ronOnNuki(35_000, 35_000, 35_000));
    return Stream.concat(played, scenes).map(game -> new Object[] {game}).toArray(Object[][]::new);
  }

  @Test(dataProvider = "games")
  public void theTableFollowsTheEngine(RecordedGame game) {
    var driver = new ReplayDriver(game.variant());
    var ws = new RuleWorkspace(game.variant());
    for (RecordedRound round : game.rounds()) {
      var table = new RecordTable(round);
      int applied = 0;
      Boundary boundary = driver.start(round, ws);
      while (boundary == Boundary.DECISIONS) {
        while (applied < driver.cursor()) table.apply(round.events().get(applied++));
        assertMatches(table, driver.engine());
        boundary = driver.step(ws);
      }
    }
  }

  @Test(dataProvider = "games")
  public void resultsMatchTheRecord(RecordedGame game) {
    var driver = new ReplayDriver(game.variant());
    var ws = new RuleWorkspace(game.variant());
    for (RecordedRound round : game.rounds()) {
      var table = new RecordTable(round);
      round.events().forEach(table::apply);
      Boundary boundary = driver.start(round, ws);
      while (boundary == Boundary.DECISIONS) boundary = driver.step(ws);
      RoundEnd end = driver.engine().roundEnd();
      TableView before = table.state();
      if (round.result().win())
        for (int index = 0; index < round.result().wins().size(); index++)
          assertWin(round, table, end, index);
      else {
        table.settleDraw(end);
        Assert.assertEquals(table.state().kyotaku(), before.kyotaku());
      }
      int[] deltas = round.result().deltas();
      for (int seat = 0; seat < deltas.length; seat++)
        Assert.assertEquals(
            table.state().players().get(seat).score(), round.start().score(seat) + deltas[seat]);
    }
  }

  /** 和了牌は、打牌のほかに、加槓した牌と抜いた北のこともある。 */
  @Test
  public void aRobbedTileIsTheWinningTile() {
    Assert.assertEquals(lastTile(SceneGames.chankan()), "2p");
    Assert.assertEquals(lastTile(SceneGames.ronOnNuki(35_000, 35_000, 35_000)), "N");
  }

  private static void assertMatches(RecordTable table, Engine engine) {
    TableView state = table.state();
    TileSet tiles = table.variant().tiles();
    SeatView shown = engine.view(0);
    for (int seat = 0; seat < table.variant().seats(); seat++) {
      SeatView own = engine.view(seat);
      PlayerState player = state.players().get(seat);
      List<String> held =
          IntStream.range(0, tiles.size())
              .map(tiles::physicalId)
              .filter(own::holds)
              .mapToObj(tile -> TileCode.of(tiles, tile))
              .sorted()
              .toList();
      Assert.assertEquals(
          Stream.concat(player.hand().stream(), Stream.ofNullable(player.draw())).sorted().toList(),
          held);
      Assert.assertEquals(
          table.held(seat).stream().map(tile -> TileCode.of(tiles, tile)).sorted().toList(), held);
      Assert.assertEquals(player.score(), shown.score(seat));
      Assert.assertEquals(player.nuki(), shown.nuki(seat));
      EventLog events = shown.events();
      List<RiverTile> river = new ArrayList<>();
      for (int index = 0; index < events.riverSize(seat); index++) {
        int event = events.river(seat, index);
        river.add(
            new RiverTile(
                TileCode.of(events.tile(event), events.red(event)),
                events.tsumogiri(event),
                events.riichi(event),
                events.calledBy(event) != EventLog.NONE));
      }
      Assert.assertEquals(player.river(), river);
      List<MeldView> melds = new ArrayList<>();
      for (int index = 0; index < shown.meldCount(seat); index++)
        melds.add(MeldView.of(Meld.of(shown.meld(seat, index)), seat, table.variant().seats()));
      Assert.assertEquals(player.melds(), melds);
    }
    Assert.assertEquals(state.dora().size(), shown.indicatorCount());
    Assert.assertEquals(state.kyotaku(), shown.kyotaku());
    Assert.assertEquals(state.remaining(), shown.liveLeft());
    Assert.assertEquals(state.activeSeat(), shown.current());
  }

  /** 和了を 1 つ精算し、内訳と点の動きを確かめる。 */
  private static void assertWin(RecordedRound round, RecordTable table, RoundEnd end, int index) {
    RoundResult result = round.result();
    RoundResult.Win recorded = result.wins().get(index);
    TableView before = table.state();
    WinView win = WinView.of(table, result, end, index);
    boolean tsumo = result.kind() == EndKind.TSUMO;
    Assert.assertEquals(win.actor(), recorded.seat());
    Assert.assertEquals(win.target(), tsumo ? recorded.seat() : result.loser());
    if (tsumo) Assert.assertEquals(win.winningTile(), before.players().get(win.actor()).draw());
    WinView.Details details = win.details();
    if (details.yakuman() > 0) {
      Assert.assertNull(details.fu());
      Assert.assertTrue(details.yaku().stream().allMatch(yaku -> yaku.yakuman() > 0));
    } else {
      Assert.assertEquals(details.han(), recorded.han());
      Assert.assertEquals(details.fu().intValue(), recorded.fu());
      Assert.assertEquals(
          details.yaku().stream().mapToInt(WinView.Yaku::han).sum(), recorded.han());
      Assert.assertEquals(han(details, "DORA") + han(details, "NUKIDORA"), recorded.dora());
      Assert.assertEquals(han(details, "AKADORA"), recorded.aka());
      Assert.assertEquals(han(details, "URADORA"), recorded.ura());
    }
    table.settleWin(end, index);
    TableView after = table.state();
    Assert.assertEquals(after.kyotaku(), 0);
    int gain = after.players().get(win.actor()).score() - before.players().get(win.actor()).score();
    if (recorded.pao() < 0)
      Assert.assertEquals(
          gain,
          details.points()
              + (index > 0
                  ? 0
                  : before.kyotaku() * Variant.DEPOSIT
                      + before.honba() * 100 * (table.variant().seats() - 1)));
  }

  private static int han(WinView.Details details, String code) {
    return details.yaku().stream()
        .filter(yaku -> yaku.code().equals(code))
        .mapToInt(WinView.Yaku::han)
        .sum();
  }

  private static String lastTile(RecordedGame game) {
    RecordedRound round = game.rounds().getFirst();
    var table = new RecordTable(round);
    round.events().forEach(table::apply);
    return table.lastTile();
  }
}
