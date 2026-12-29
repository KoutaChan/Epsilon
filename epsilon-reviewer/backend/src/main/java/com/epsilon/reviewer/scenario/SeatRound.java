package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatTable;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.TileCopies;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Predicate;
import java.util.stream.IntStream;

/**
 * 判断する席から見た、局の始めから判断までの記録。他家の配牌は持たず、他家のツモ牌は {@link TurnEvent#NONE} で伏せる。見えている
 * 物理牌は、どれも重ならない。
 *
 * @param hand 判断する席の配牌の物理牌
 * @param indicator 局の始めのドラ表示牌の物理牌
 * @param events 判断より前のイベント
 */
record SeatRound(
    Variant variant,
    int seat,
    Opening opening,
    List<Integer> hand,
    int indicator,
    List<RecordEvent> events) {
  /** 局の始めの卓。点と供託の和が配給の合計になるとは限らない。 */
  record Opening(int round, int honba, int kyotaku, List<Integer> scores) {}

  /** @param end 判断より前のイベントの数 */
  static SeatRound of(RecordedRound round, int seat, int end) {
    RoundStart start = round.start();
    return new SeatRound(
        start.variant(),
        seat,
        new Opening(
            start.round(),
            start.honba(),
            start.kyotaku(),
            Arrays.stream(start.scores()).boxed().toList()),
        Arrays.stream(round.deal()[seat]).boxed().toList(),
        round.indicator(),
        round.events().subList(0, end).stream().map(event -> seenFrom(seat, event)).toList());
  }

  /**
   * 席から見える卓を、判断の時点まで進めて返す。
   *
   * @throws IllegalArgumentException 記録の手が合法でない
   * @throws IllegalStateException 記録の手が合法でない
   */
  SeatTable replay(RuleWorkspace ws) {
    if (spareWall().stream().anyMatch(spare -> spare < 0))
      throw new IllegalStateException("Too few tiles are left in the live wall");
    var table = new SeatTable(variant, seat);
    table.startScenario(
        opening.round, opening.honba, opening.kyotaku, ints(opening.scores), ints(hand), indicator);
    for (RecordEvent event : events) event.applyTo(table, ws);
    return table;
  }

  /**
   * 山の残りに下限がある手（立直・鳴き・槓・北抜き）ごとに、その時の残りが下限を何枚上回るか。負なら打てない手。他家の手では席から見える
   * 卓が下限を確かめないので、ここで数える。
   */
  List<Integer> spareWall() {
    List<Integer> spare = new ArrayList<>();
    int left = variant.liveWall();
    for (RecordEvent event : events)
      switch (event) {
        case RecordEvent.Draw ignored -> left--;
        case RecordEvent.Discard discard -> {
          if (discard.riichi()) spare.add(left - variant.riichiMinWall());
        }
        case RecordEvent.Call ignored -> spare.add(left - 1);
        case RecordEvent.ClosedKan ignored -> spare.add(left - 1);
        case RecordEvent.AddedKan ignored -> spare.add(left - 1);
        case RecordEvent.Nuki ignored -> spare.add(left - 1);
        case RecordEvent.DoraReveal ignored -> {}
        case RecordEvent.RiichiAccepted ignored -> {}
      }
    return spare;
  }

  /** 判断する席に見えている物理牌を、割り当て済みにした表。 */
  TileCopies seenCopies() {
    var copies = new TileCopies(variant);
    hand.forEach(copies::use);
    copies.use(indicator);
    for (RecordEvent event : events)
      switch (event) {
        case RecordEvent.Draw(int ignored, int tile) -> {
          if (tile != TurnEvent.NONE) copies.use(tile);
        }
        case RecordEvent.Discard discard -> copies.use(discard.tile());
        case RecordEvent.Call call -> call.consumed().forEach(copies::use);
        case RecordEvent.ClosedKan(int ignored, int kind) -> useAll(copies, kind);
        case RecordEvent.AddedKan(int ignored, int kind) -> useAll(copies, kind);
        case RecordEvent.Nuki(int ignored, int tile) -> copies.use(tile);
        case RecordEvent.DoraReveal(int tile) -> copies.use(tile);
        case RecordEvent.RiichiAccepted ignored -> {}
      }
    return copies;
  }

  /** その席の打牌（河の順）。 */
  List<RecordEvent.Discard> river(int owner) {
    return events.stream()
        .filter(event -> event instanceof RecordEvent.Discard discard && discard.seat() == owner)
        .map(RecordEvent.Discard.class::cast)
        .toList();
  }

  /** めくったドラ表示牌の物理牌（めくった順）。 */
  List<Integer> indicators() {
    List<Integer> indicators = new ArrayList<>(List.of(indicator));
    for (RecordEvent event : events)
      if (event instanceof RecordEvent.DoraReveal(int tile)) indicators.add(tile);
    return indicators;
  }

  SeatRound withOpening(Opening opening) {
    return new SeatRound(variant, seat, opening, hand, indicator, events);
  }

  /**
   * 牌を物理牌の対応で置き換える。配牌・自分のツモ・打牌・表示牌にあるその牌が全て替わるので、手に入れてから打った牌も 1 つの指定で替わる。
   *
   * @param tiles 今の物理牌から新しい物理牌への対応
   */
  SeatRound withTiles(Map<Integer, Integer> tiles) {
    return new SeatRound(
        variant,
        seat,
        opening,
        hand.stream().map(tile -> tiles.getOrDefault(tile, tile)).toList(),
        tiles.getOrDefault(indicator, indicator),
        events.stream()
            .map(
                event ->
                    switch (event) {
                      case RecordEvent.Draw(int drawer, int tile) ->
                          new RecordEvent.Draw(drawer, tiles.getOrDefault(tile, tile));
                      case RecordEvent.Discard discard ->
                          new RecordEvent.Discard(
                              discard.seat(),
                              tiles.getOrDefault(discard.tile(), discard.tile()),
                              discard.tsumogiri(),
                              discard.riichi());
                      case RecordEvent.DoraReveal(int tile) ->
                          new RecordEvent.DoraReveal(tiles.getOrDefault(tile, tile));
                      default -> event;
                    })
            .toList());
  }

  /** @param marks 打牌の物理牌から、新しいツモ切りの印への対応 */
  SeatRound withTsumogiri(Map<Integer, Boolean> marks) {
    return withEvents(
        events.stream()
            .map(
                event ->
                    event instanceof RecordEvent.Discard discard
                            && marks.containsKey(discard.tile())
                        ? new RecordEvent.Discard(
                            discard.seat(),
                            discard.tile(),
                            marks.get(discard.tile()),
                            discard.riichi())
                        : event)
            .toList());
  }

  /** その席の北抜きの位置（早い順）。 */
  List<Integer> nukis(int owner) {
    return positions(event -> event instanceof RecordEvent.Nuki nuki && nuki.seat() == owner);
  }

  /** その席のツモの位置（早い順）。 */
  List<Integer> draws(int owner) {
    return positions(event -> event instanceof RecordEvent.Draw draw && draw.seat() == owner);
  }

  /**
   * ツモの前に、北をツモって抜く手を入れる。元のツモは、その補充になる。
   *
   * @param draw ツモの位置
   * @param north 抜く北の物理牌
   */
  SeatRound withNuki(int draw, int north) {
    int owner = ((RecordEvent.Draw) events.get(draw)).seat();
    List<RecordEvent> changed = new ArrayList<>(events);
    changed.add(draw, seenFrom(seat, new RecordEvent.Draw(owner, north)));
    changed.add(draw + 1, new RecordEvent.Nuki(owner, north));
    return withEvents(changed);
  }

  /**
   * 北抜きを 1 つ取り消す。抜いた北を手に入れた所で、北抜きの前にツモった牌を手に入れたことにし、北抜きの前のツモは補充のツモで置き換える。
   * 判断の時点の手牌は変わらない。北抜きの直後にめくった槓ドラは、その席の次の手の後でめくる。
   *
   * @param nuki 北抜きの位置
   * @return 判断より前に、補充のツモか、槓ドラをめくれる次の手が無ければ空
   */
  Optional<SeatRound> withoutNuki(int nuki) {
    boolean reveals =
        nuki + 1 < events.size() && events.get(nuki + 1) instanceof RecordEvent.DoraReveal;
    int replacement = reveals ? nuki + 2 : nuki + 1;
    int needed = reveals ? replacement + 2 : replacement + 1;
    if (events.size() < needed) return Optional.empty();
    List<RecordEvent> kept = new ArrayList<>(events.subList(0, nuki - 1));
    kept.addAll(events.subList(replacement, events.size()));
    if (reveals) kept.add(nuki + 1, events.get(nuki + 1));
    int drawn = ((RecordEvent.Draw) events.get(nuki - 1)).tile();
    int north = ((RecordEvent.Nuki) events.get(nuki)).tile();
    return Optional.of(withEvents(kept).withTiles(Map.of(north, drawn)));
  }

  private SeatRound withEvents(List<RecordEvent> events) {
    return new SeatRound(variant, seat, opening, hand, indicator, List.copyOf(events));
  }

  private List<Integer> positions(Predicate<RecordEvent> matching) {
    return IntStream.range(0, events.size())
        .filter(position -> matching.test(events.get(position)))
        .boxed()
        .toList();
  }

  /** 他家のツモなら、牌を伏せる。 */
  private static RecordEvent seenFrom(int seat, RecordEvent event) {
    return event instanceof RecordEvent.Draw draw && draw.seat() != seat
        ? new RecordEvent.Draw(draw.seat(), TurnEvent.NONE)
        : event;
  }

  private static void useAll(TileCopies copies, int kind) {
    for (int copy = 0; copy < Tiles.COPIES; copy++) copies.use(Tiles.physicalId(kind, copy));
  }

  private static int[] ints(List<Integer> values) {
    return values.stream().mapToInt(Integer::intValue).toArray();
  }
}
