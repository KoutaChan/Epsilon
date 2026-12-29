package com.epsilon.reviewer.view;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.TileSet;
import com.epsilon.mahjong.tile.Tiles;
import java.util.ArrayList;
import java.util.List;

/** 表示用の卓の 1 席。手牌は物理牌で持ち、手に無い牌を出そうとしたら IllegalArgumentException を投げる。 */
final class ShownSeat {
  private final int seat;
  private final int seats;
  private final TileSet tiles;

  /** 純手牌の物理牌の id（手に入った順）。 */
  private final List<Integer> hand = new ArrayList<>(Variant.HAND + 1);

  /** 手牌から離して見せるツモ牌の id。無ければ {@link TurnEvent#NONE}。 */
  private int drawn = TurnEvent.NONE;

  private final List<RiverTile> river = new ArrayList<>();
  private final List<Meld> melds = new ArrayList<>();
  private boolean riichi;
  private int nuki;
  private int score;

  ShownSeat(int seat, int seats, TileSet tiles, int score, int[] deal) {
    this.seat = seat;
    this.seats = seats;
    this.tiles = tiles;
    this.score = score;
    for (int tile : deal) hand.add(tile);
  }

  void draw(int tile) {
    if (!tiles.contains(tile))
      throw new IllegalArgumentException("Seat " + seat + " cannot draw tile " + tile);
    hand.add(tile);
    drawn = tile;
  }

  void discard(RecordEvent.Discard discard) {
    release(discard.tile());
    String tile = TileCode.of(tiles, discard.tile());
    river.add(new RiverTile(tile, discard.tsumogiri(), discard.riichi(), false));
    riichi |= discard.riichi();
    drawn = TurnEvent.NONE;
  }

  /** 最後の打牌に、鳴かれた印を付ける。 */
  void called() {
    if (river.isEmpty())
      throw new IllegalArgumentException("Seat " + seat + " has no discard to call.");
    river.add(river.removeLast().asCalled());
  }

  void call(Meld meld, List<Integer> consumed) {
    consumed.forEach(this::release);
    melds.add(meld);
    drawn = TurnEvent.NONE;
  }

  void closedKan(int kind) {
    boolean red = false;
    for (int copy = 0; copy < Tiles.COPIES; copy++) {
      int tile = Tiles.physicalId(kind, copy);
      release(tile);
      red |= tiles.red(tile);
    }
    melds.add(Meld.ankan(kind, red));
    drawn = TurnEvent.NONE;
  }

  /** ポンに 1 枚足す。面子の位置は変えない。 */
  int addedKan(int kind) {
    int tile = held(kind);
    release(tile);
    int index = 0;
    while (index < melds.size() && !isPon(melds.get(index), kind)) index++;
    if (index == melds.size())
      throw new IllegalArgumentException("Seat " + seat + " has no pon of kind " + kind);
    melds.set(index, Meld.kakan(melds.get(index), tiles.red(tile)));
    drawn = TurnEvent.NONE;
    return tile;
  }

  void nuki(int tile) {
    release(tile);
    nuki++;
    drawn = TurnEvent.NONE;
  }

  void pay(int points) {
    score -= points;
  }

  void setScore(int score) {
    this.score = score;
  }

  /** 純手牌の物理牌の id（手に入った順。ツモ牌があれば最後）。 */
  List<Integer> held() {
    return List.copyOf(hand);
  }

  PlayerState state() {
    return new PlayerState(
        score,
        riichi,
        hand.stream().filter(tile -> tile != drawn).sorted().map(this::code).toList(),
        drawn == TurnEvent.NONE ? null : code(drawn),
        List.copyOf(river),
        melds.stream().map(meld -> MeldView.of(meld, seat, seats)).toList(),
        nuki);
  }

  private String code(int tile) {
    return TileCode.of(tiles, tile);
  }

  private void release(int tile) {
    if (!hand.remove((Integer) tile))
      throw new IllegalArgumentException("Seat " + seat + " does not hold tile " + tile);
  }

  private int held(int kind) {
    return hand.stream()
        .filter(tile -> Tiles.kind(tile) == kind)
        .findFirst()
        .orElseThrow(
            () -> new IllegalArgumentException("Seat " + seat + " holds no tile of kind " + kind));
  }

  private static boolean isPon(Meld meld, int kind) {
    return meld.type() == Meld.Type.PON && meld.base() == kind;
  }
}
