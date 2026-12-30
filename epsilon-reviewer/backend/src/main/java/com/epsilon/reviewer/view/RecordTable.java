package com.epsilon.reviewer.view;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.RoundEnd;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.rules.RoundOutcome;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.rules.Settlement;
import com.epsilon.mahjong.rules.Variant;
import java.util.ArrayList;
import java.util.List;

/** 牌譜の 1 局をイベントの順に進める、表示用の卓。どの席の伏せた牌も持つので、推論には渡さない。 */
public final class RecordTable {
  private final RoundStart start;
  private final Variant variant;
  private final List<ShownSeat> seats = new ArrayList<>();

  /** ドラ表示牌の物理牌の id（めくった順）。 */
  private final List<Integer> indicators = new ArrayList<>();

  private int kyotaku;
  private int remaining;
  private int active;

  /** 最後に手に入ったか手から出た牌の id。 */
  private int last = TurnEvent.NONE;

  public RecordTable(RecordedRound round) {
    start = round.start();
    variant = start.variant();
    int[][] deal = round.deal();
    for (int seat = 0; seat < variant.seats(); seat++)
      seats.add(
          new ShownSeat(seat, variant.seats(), variant.tiles(), start.score(seat), deal[seat]));
    indicators.add(round.indicator());
    kyotaku = start.kyotaku();
    remaining = variant.liveWall();
    active = dealer();
  }

  public Variant variant() {
    return variant;
  }

  /** 局の通し番号。 */
  public int round() {
    return start.round();
  }

  public int dealer() {
    return variant.dealer(start.round());
  }

  /** @throws IllegalArgumentException 牌譜が局と合わない（手に無い牌を出す、面子を作れない） */
  public void apply(RecordEvent event) {
    switch (event) {
      case RecordEvent.Draw(int seat, int tile) -> {
        act(seat).draw(tile);
        last = tile;
        remaining--;
      }
      case RecordEvent.Discard discard -> {
        act(discard.seat()).discard(discard);
        last = discard.tile();
      }
      case RecordEvent.Call(int seat, int id, List<Integer> consumed) -> {
        Meld meld = Meld.of(id);
        seats.get(meld.source().seat(seat, seats.size())).called();
        act(seat).call(meld, consumed);
      }
      case RecordEvent.ClosedKan(int seat, int kind) -> act(seat).closedKan(kind);
      case RecordEvent.AddedKan(int seat, int kind) -> last = act(seat).addedKan(kind);
      case RecordEvent.Nuki(int seat, int tile) -> {
        act(seat).nuki(tile);
        last = tile;
      }
      case RecordEvent.DoraReveal(int tile) -> indicators.add(tile);
      case RecordEvent.RiichiAccepted(int seat) -> {
        seats.get(seat).pay(Variant.DEPOSIT);
        kyotaku++;
      }
    }
  }

  /** 最後に手に入ったか手から出た牌の記号。局の終わりでは和了牌になる。 */
  public String lastTile() {
    if (last == TurnEvent.NONE)
      throw new IllegalStateException("No tile has been drawn or discarded.");
    return TileCode.of(variant.tiles(), last);
  }

  /**
   * 局末の点を、{@code index} 番目の和了まで精算したところにする。本場と供託は最初の和了者が受け取るので、後の和了の分だけを除く。
   *
   * @param index 何番目の和了か（結果の和了者の順）
   */
  public void settleWin(RoundEnd end, int index) {
    RoundOutcome outcome = end.outcome();
    int[] later = new int[seats.size()];
    for (int other = index + 1; other < outcome.winnerCount(); other++) {
      int[] taken = new int[seats.size()];
      Settlement.ron(
          variant,
          outcome.base(other),
          outcome.winner(other),
          outcome.loser(),
          dealer(),
          0,
          outcome.pao(other),
          taken);
      for (int seat = 0; seat < taken.length; seat++) later[seat] += taken[seat];
    }
    settle(end, later);
    kyotaku = 0;
  }

  /** 流局の点を精算する。場の供託は次の局へ残る。 */
  public void settleDraw(RoundEnd end) {
    settle(end, new int[seats.size()]);
  }

  /** その席の純手牌の物理牌の id（手に入った順。ツモ牌があれば最後）。 */
  public List<Integer> held(int seat) {
    return seats.get(seat).held();
  }

  /** 今の表示用の局面。 */
  public TableView state() {
    return new TableView(
        seats.stream().map(ShownSeat::state).toList(),
        indicators.stream().map(tile -> TileCode.of(variant.tiles(), tile)).toList(),
        start.honba(),
        kyotaku,
        remaining,
        active);
  }

  /** 局の始めの持ち点に局全体の点の移動を足し、まだ精算しない分 {@code unsettled} を引く。 */
  private void settle(RoundEnd end, int[] unsettled) {
    for (int seat = 0; seat < unsettled.length; seat++)
      seats.get(seat).setScore(start.score(seat) + end.delta(seat) - unsettled[seat]);
  }

  /** 手番を移し、その席を返す。 */
  private ShownSeat act(int seat) {
    active = seat;
    return seats.get(seat);
  }
}
