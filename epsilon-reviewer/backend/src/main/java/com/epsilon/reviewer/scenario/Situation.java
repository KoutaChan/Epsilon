package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.engine.EventKind;
import com.epsilon.mahjong.engine.EventLog;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.mahjong.shape.HandShape;
import com.epsilon.mahjong.shape.ShapeAnalyzer;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.scenario.ScenarioWarning.Furiten;
import com.epsilon.reviewer.scenario.ScenarioWarning.Kind;
import java.util.ArrayList;
import java.util.List;
import java.util.function.IntPredicate;
import java.util.stream.IntStream;

/**
 * 判断の時点の状況のうち、牌や北抜きの変更で変わりうる物。判断する席に見える卓だけから求める。
 *
 * @param doubleRiichi 席ごとに、ダブル立直をしているか
 * @param ippatsu 席ごとに、一発があるか
 * @param firstTurn 判断する席の第一打の前で、まだ誰も鳴いていないか
 * @param rinshan 嶺上牌か、北抜きの補充をツモった所か
 * @param lastTile 海底か河底か
 * @param furiten 判断する席の振聴の種類。振聴でないか、立直していない手番で待ちが決まっていなければ null
 * @param playsBeforeDora ドラ表示牌ごとに、めくるより前の打牌・鳴き・槓の数
 */
record Situation(
    List<Boolean> doubleRiichi,
    List<Boolean> ippatsu,
    boolean firstTurn,
    boolean rinshan,
    boolean lastTile,
    Furiten furiten,
    List<Integer> playsBeforeDora) {
  static Situation of(SeatView view) {
    EventLog events = view.events();
    TurnEvent last = view.last();
    boolean drawn = last.kind() == TurnEvent.Kind.DRAW;
    return new Situation(
        eachSeat(view, seat -> doubleRiichi(view, seat)),
        eachSeat(view, view::ippatsu),
        events.interruptions() == 0 && events.riverSize(view.seat()) == 0,
        drawn && last.rinshan(),
        view.liveLeft() == 0 && (last.kind() == TurnEvent.Kind.DISCARD || drawn && !last.rinshan()),
        furiten(view),
        IntStream.range(0, view.indicatorCount())
            .mapToObj(indicator -> playsBefore(events, view.indicatorEvent(indicator)))
            .toList());
  }

  Situation withFuriten(Furiten furiten) {
    return new Situation(
        doubleRiichi, ippatsu, firstTurn, rinshan, lastTile, furiten, playsBeforeDora);
  }

  /** この状況から変わった所（影響の重い順）。 */
  List<ScenarioWarning> changesTo(Situation after) {
    List<ScenarioWarning> changes = new ArrayList<>();
    if (furiten != after.furiten)
      changes.add(new ScenarioWarning(Kind.FURITEN, null, after.furiten != null, after.furiten));
    seats(changes, Kind.DOUBLE_RIICHI, doubleRiichi, after.doubleRiichi);
    seats(changes, Kind.IPPATSU, ippatsu, after.ippatsu);
    table(changes, Kind.FIRST_TURN, firstTurn, after.firstTurn);
    table(changes, Kind.RINSHAN, rinshan, after.rinshan);
    table(changes, Kind.LAST_TILE, lastTile, after.lastTile);
    if (!playsBeforeDora.equals(after.playsBeforeDora))
      changes.add(new ScenarioWarning(Kind.KAN_DORA_DELAY, null, true, null));
    return changes;
  }

  private static void seats(
      List<ScenarioWarning> changes, Kind kind, List<Boolean> before, List<Boolean> after) {
    for (int seat = 0; seat < before.size(); seat++)
      if (!before.get(seat).equals(after.get(seat)))
        changes.add(new ScenarioWarning(kind, seat, after.get(seat), null));
  }

  private static void table(
      List<ScenarioWarning> changes, Kind kind, boolean before, boolean after) {
    if (before != after) changes.add(new ScenarioWarning(kind, null, after, null));
  }

  private static List<Boolean> eachSeat(SeatView view, IntPredicate holds) {
    return IntStream.range(0, view.variant().seats()).mapToObj(holds::test).toList();
  }

  /** 宣言牌への応答を待っている立直は、通ったものとして見る。 */
  private static boolean doubleRiichi(SeatView view, int seat) {
    EventLog events = view.events();
    int last = events.size() - 1;
    boolean declaring =
        view.riichi(seat) == RiichiState.NONE
            && last >= 0
            && events.kind(last) == EventKind.DISCARD
            && events.seat(last) == seat
            && events.riichi(last);
    RiichiState riichi =
        declaring
            ? RiichiState.declaration(events.riverSize(seat) == 1, events.interruptions() > 0)
            : view.riichi(seat);
    return riichi == RiichiState.DOUBLE_RIICHI;
  }

  private static Furiten furiten(SeatView view) {
    int seat = view.seat();
    boolean riichi = view.riichi(seat) != RiichiState.NONE;
    boolean drawn = view.last().kind() == TurnEvent.Kind.DRAW && view.last().seat() == seat;
    long waits = riichi && drawn ? waitsBeforeDraw(view) : view.waits();
    if ((waits & view.riverKinds(seat)) != 0) return Furiten.DISCARD;
    if (waits == 0 || !view.furiten()) return null;
    return riichi ? Furiten.RIICHI : Furiten.TEMPORARY;
  }

  /** ツモる前の 13 枚の待ち。立直した後の手番でだけ、和了れる牌を表す。 */
  private static long waitsBeforeDraw(SeatView view) {
    var shape = new HandShape();
    for (int kind = 0; kind < Tiles.KINDS; kind++) {
      int held = view.count(kind) - (kind == view.last().tile() ? 1 : 0);
      for (int copy = 0; copy < held; copy++) shape.add(kind);
    }
    for (int meld = 0; meld < view.meldCount(view.seat()); meld++) shape.addMeld();
    return new ShapeAnalyzer(view.variant()).waits(shape);
  }

  private static int playsBefore(EventLog events, int end) {
    return (int)
        IntStream.range(0, end).filter(event -> events.kind(event) != EventKind.NUKI).count();
  }
}
