package com.epsilon.reviewer.engine.scenario;

import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatTable;
import com.epsilon.mahjong.record.RecordEditor;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.TileCopies;
import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.engine.scenario.VisibleTileCount.Placement;
import com.epsilon.reviewer.engine.view.PlayerState;
import com.epsilon.reviewer.engine.view.RiverTile;
import com.epsilon.reviewer.engine.view.TableView;
import com.epsilon.reviewer.engine.view.TileCode;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.function.BiConsumer;
import java.util.function.Function;

/**
 * もしもの変更を確かめて、判断のある局に反映する。反映する先は、判断する席から見た局の記録と、判断の時点の表示用の局面。確かめる順は
 * 河 → ドラ → 手牌 → 点 → 本場 → 供託 → 見える牌の数。
 *
 * <p>変更する牌は、判断の時点の表示での位置で指す。河はその席の打牌の順、ドラはめくった順（0 は局の始め、1 から先は槓ドラ）、手牌は
 * {@code hand[]} の位置（{@code hand.length} はツモ牌）で指す。点と供託は判断の時点の値で受け取る。判断までの立直の支払いが変わらない
 * よう、局の始めの値を同じ差だけ動かす。
 *
 * <p>河・ドラ・手牌で牌を替えたときの物理牌は、見える牌の数を確かめてから割り当てる。まず替えた牌の物理牌を全て空ける。次に新しい牌
 * ごとに、その牌の空いている写しのうち番号の最も小さいものを割り当て、元の物理牌があった所へ書く。書く所は、打牌、ドラ表示牌、または
 * 判断する席にその牌が入った所（配牌の位置かツモ）。判断する席に見える物理牌（その席の配牌とツモ、全ての打牌、鳴きで手から面子へ
 * 移した牌、ドラ表示牌）は、どれも判断の時点の表示に見える牌なので、見える牌の数の確かめを通れば写しは足りる。
 */
public final class RoundRewriter {
  private final Variant variant;
  private final int seats;
  private final LocatedDecision decision;
  private final int seat;
  private final RecordedRound recorded;
  private final RecordEditor editor;
  private final List<PlayerState> players;
  private final List<String> dora;

  /** 判断する席の手牌。判断の局面の {@code hand[]} の位置のまま書き換え、最後に並べ直す。 */
  private final List<String> hand;

  private String draw;

  /** 判断する席の伏せた手牌の物理牌（手に入った順）。手牌の変更で替えた牌は外す。 */
  private final List<Integer> concealed;

  /** 判断する席に見える物理牌。 */
  private final TileCopies copies;

  /** 編集前の時点で割り当て済みの物理牌（削除と追加のバックトラック用に複製する）。 */
  private final boolean[] initialUsed = new boolean[Tiles.PHYSICAL_IDS];

  /** 席ごとに、判断より前の打牌のイベントの位置（河の順）。 */
  private final List<List<Integer>> discards = new ArrayList<>();

  /** めくったドラ表示牌の物理牌（めくった順。0 は局の始め）。 */
  private final List<Integer> indicators = new ArrayList<>();

  /** ツモ切りの印を替えた他家の打牌（席、河の位置）と、新しい印。 */
  private final Map<RiverKey, Boolean> tsumogiri = new TreeMap<>();

  /** 牌を替えた変更（適用した順）。 */
  private final List<Placement> placements = new ArrayList<>();

  private final List<Replacement> replacements = new ArrayList<>();

  private RoundRewriter(RecordedRound recorded, LocatedDecision decision) {
    variant = recorded.start().variant();
    seats = variant.seats();
    this.decision = decision;
    seat = decision.seat();
    this.recorded = recorded;
    editor = new RecordEditor(recorded, decision.position(), seat);
    copies = new TileCopies(variant);
    players = new ArrayList<>(decision.table().players());
    dora = new ArrayList<>(decision.table().dora());
    hand = new ArrayList<>(players.get(seat).hand());
    draw = players.get(seat).draw();
    concealed = new ArrayList<>(decision.concealed());
    for (int player = 0; player < seats; player++) discards.add(new ArrayList<>());
    for (int index = 0; index < Variant.HAND; index++)
      markUsed(recorded.deal(seat, index));
    reveal(recorded.indicator());
    List<RecordEvent> events = recorded.events();
    for (int position = 0; position < decision.position(); position++) {
      switch (events.get(position)) {
        case RecordEvent.Draw drawn when drawn.seat() == seat ->
            markUsed(drawn.tile());
        case RecordEvent.Discard discard -> {
          discards.get(discard.seat()).add(position);
          markUsed(discard.tile());
        }
        case RecordEvent.Call call -> call.consumed().forEach(this::markUsed);
        case RecordEvent.Nuki nuki -> markUsed(nuki.tile());
        case RecordEvent.DoraReveal revealed -> reveal(revealed.tile());
        default -> {}
      }
    }
    for (int player = 0; player < seats; player++)
      if (discards.get(player).size() != players.get(player).river().size())
        throw new IllegalStateException("The river of seat " + player + " differs from the round");
  }

  /**
   * @param recorded 判断のある局
   * @throws ReviewerException invalid_request（点の数が席の数と違う）、または invalid_edit（変更が正しくない）
   */
  public static RewrittenRound apply(
      RecordedRound recorded, LocatedDecision decision, ScenarioEdits edits) {
    int seats = recorded.start().variant().seats();
    if (!edits.scores().isEmpty() && edits.scores().size() != seats)
      throw new ReviewerException(
          ErrorCode.INVALID_REQUEST, "edits.scores must contain " + seats + " scores.");
    var round = new RoundRewriter(recorded, decision);
    each(edits.rivers(), "edits.rivers", edit -> List.of(edit.seat(), edit.index()), round::river);
    each(edits.dora(), "edits.dora", DoraEdit::index, round::dora);
    each(edits.hand(), "edits.hand", HandEdit::index, round::hand);
    return round.finish(edits);
  }

  /** 変更を順に適用する。同じ所を 2 回変えようとしたら断る。 */
  private static <E> void each(
      List<E> edits, String field, Function<E, Object> place, BiConsumer<E, String> apply) {
    Set<Object> places = new HashSet<>();
    for (int i = 0; i < edits.size(); i++) {
      E edit = edits.get(i);
      String name = field + "[" + i + "]";
      if (!places.add(place.apply(edit)))
        throw invalidEdit(name + ": the same tile is edited twice.");
      apply.accept(edit, name);
    }
  }

  private void markUsed(int physicalId) {
    copies.use(physicalId);
    initialUsed[physicalId] = true;
  }

  private TileCopies freshCopies() {
    var fresh = new TileCopies(variant);
    for (int id = 0; id < initialUsed.length; id++) {
      if (initialUsed[id]) fresh.use(id);
    }
    return fresh;
  }

  private void reveal(int physicalId) {
    markUsed(physicalId);
    indicators.add(physicalId);
  }

  /**
   * 河の牌を 1 枚替える（鳴かれた牌は替えない）。他家の打牌なら、牌とツモ切りの印を替える。判断する席の打牌なら牌だけを替え、その牌が
   * 手に入った所も同じ物理牌にする。打牌は判断より前に手から出ているので、判断の時点の手牌は変わらない。
   */
  private void river(RiverEdit edit, String name) {
    if (edit.seat() < 0 || edit.seat() >= seats)
      throw invalidEdit(name + ": seat must be between 0 and " + (seats - 1) + ".");
    PlayerState player = players.get(edit.seat());
    if (edit.index() < 0 || edit.index() >= player.river().size())
      throw invalidEdit(name + ": the river has no tile at this index at the decision.");
    RiverTile old = player.river().get(edit.index());
    if (old.called()) throw invalidEdit(name + ": a called tile cannot be edited.");
    requireTile(edit.tile(), name);
    if (edit.seat() == seat && edit.tsumogiri() != old.tsumogiri())
      throw invalidEdit(name + ": a discard of the deciding seat keeps its recorded tsumogiri.");
    int position = discards.get(edit.seat()).get(edit.index());
    var discard = (RecordEvent.Discard) recorded.events().get(position);
    if (edit.tsumogiri() != old.tsumogiri())
      tsumogiri.put(new RiverKey(edit.seat(), edit.index()), edit.tsumogiri());
    if (!edit.tile().equals(old.tile()))
      replace(
          name, discard.tile(), edit.tile(), new Slot.Discarded(edit.seat(), edit.index()));
    players.set(
        edit.seat(),
        player.withRiverTile(edit.index(), old.withTile(edit.tile(), edit.tsumogiri())));
  }

  /** めくられているドラ表示牌を 1 枚替える。 */
  private void dora(DoraEdit edit, String name) {
    if (edit.index() < 0 || edit.index() >= dora.size())
      throw invalidEdit(name + ": no dora indicator is revealed at this index at the decision.");
    requireTile(edit.tile(), name);
    if (edit.tile().equals(dora.get(edit.index()))) return;
    replace(name, indicators.get(edit.index()), edit.tile(), new Slot.Indicator(edit.index()));
    dora.set(edit.index(), edit.tile());
  }

  /**
   * 判断する席の手牌かツモ牌を 1 枚替える。同じ牌が手に何枚かあれば、どの位置を指しても、最も後に手に入った 1 枚を替える。同じ牌を
   * もう 1 枚替えると、その次に新しい 1 枚を替える。
   */
  private void hand(HandEdit edit, String name) {
    if (decision.riichi())
      throw invalidEdit(name + ": the hand cannot be edited after a riichi declaration.");
    PlayerState shown = decision.table().players().get(seat);
    int size = shown.hand().size();
    boolean drawn = edit.index() == size;
    if (edit.index() < 0 || edit.index() > size || drawn && shown.draw() == null)
      throw invalidEdit(name + ": the hand has no tile at this index at the decision.");
    requireTile(edit.tile(), name);
    String old = drawn ? shown.draw() : shown.hand().get(edit.index());
    if (edit.tile().equals(old)) return;
    int id = drawn ? decision.drawn() : takeNewest(old);
    replace(name, id, edit.tile(), new Slot.Held(id));
    if (drawn) draw = edit.tile();
    else hand.set(edit.index(), edit.tile());
  }

  /** 河・ドラ・手牌で牌を替える変更を控えておく。新しい牌の物理牌は、外す物理牌があった所へ後で書く。 */
  private void replace(String name, int removed, String tile, Slot slot) {
    placements.add(new Placement(name, tile));
    replacements.add(new Replacement(removed, tile, slot));
  }

  /** 伏せた手牌にある指定の牌のうち、最も後に手に入った物理牌を取り出す。 */
  private int takeNewest(String code) {
    for (int i = concealed.size() - 1; i >= 0; i--)
      if (copies.matches(concealed.get(i), TileCode.face(code))) return concealed.remove(i);
    throw new IllegalStateException("The hand of seat " + seat + " does not hold " + code);
  }

  /**
   * 判断する席の手牌を並べ直し、点・本場・供託・抜いた北の数を反映する。見える牌の数を確かめてから物理牌を割り当て、局の始まりを
   * 作り直す。
   */
  private RewrittenRound finish(ScenarioEdits edits) {
    hand.sort(Comparator.comparingInt(TileCode::order));
    players.set(seat, players.get(seat).withHand(List.copyOf(hand), draw));
    TableView shown = decision.table();
    int[] nukiDeltas = nukiDeltas(edits.nuki());
    int netNukiDelta = 0;
    for (int player = 0; player < seats; player++) {
      int delta = nukiDeltas[player];
      if (delta != 0) {
        players.set(player, players.get(player).withNuki(players.get(player).nuki() + delta));
        netNukiDelta += delta;
        if (delta > 0) {
          placements.add(new Placement("edits.nuki[" + player + "]", TileCode.of(Tiles.PEI, false)));
        }
      }
    }
    List<RecordEvent> baseEvents = editor.events();
    boolean pendingReplacement =
        !baseEvents.isEmpty()
            && (baseEvents.getLast() instanceof RecordEvent.Nuki
                || baseEvents.getLast() instanceof RecordEvent.AddedKan);
    int remaining = shown.remaining() - netNukiDelta;
    if (remaining < 0 || (netNukiDelta > 0 && pendingReplacement && remaining < 1)) {
      int minNeeded = netNukiDelta + (pendingReplacement ? 1 : 0);
      throw invalidEdit(
          "edits.nuki: not enough tiles remain in the live wall ("
              + shown.remaining()
              + " left, need "
              + minNeeded
              + ").");
    }
    int[] scores = scores(edits.scores());
    int honba = edits.honba() == null ? recorded.start().honba() : requireHonba(edits.honba());
    int deposited = shown.kyotaku() - recorded.start().kyotaku();
    int kyotaku =
        edits.kyotaku() == null ? shown.kyotaku() : requireKyotaku(edits.kyotaku(), deposited);
    var table =
        new TableView(
            List.copyOf(players),
            List.copyOf(dora),
            honba,
            kyotaku,
            remaining,
            shown.activeSeat());
    VisibleTileCount.require(variant, table, seat, placements);

    int[] workHand = editor.hand();
    int workIndicator = editor.indicator();
    List<RecordEvent> workEvents = new ArrayList<>(editor.events());
    boolean kanDoraShifted = false;

    boolean hasRemoval = false;
    boolean hasAddition = false;
    for (int delta : nukiDeltas) {
      if (delta < 0) hasRemoval = true;
      if (delta > 0) hasAddition = true;
    }

    SeatTable baseline = null;
    if (hasRemoval || hasAddition) {
      baseline = new SeatTable(variant, seat);
      NukiRewriter.replayStrict(
          baseline,
          editor.round(),
          editor.honba(),
          editor.kyotaku(),
          editor.scores(),
          editor.hand(),
          editor.indicator(),
          editor.events(),
          new RuleWorkspace(variant));
    }

    if (hasRemoval && hasAddition) {
      List<NukiRewriter.RemovalResult> removals =
          NukiRewriter.removeCandidates(
              variant,
              seat,
              decision.kind(),
              editor.round(),
              editor.honba(),
              editor.kyotaku(),
              editor.scores(),
              workHand,
              workIndicator,
              workEvents,
              nukiDeltas,
              baseline.view());
      int bestScore = Integer.MAX_VALUE;
      int[] bestHand = null;
      int bestIndicator = workIndicator;
      List<RecordEvent> bestEvents = null;
      boolean bestShifted = false;
      ReviewerException firstFailure = null;
      for (NukiRewriter.RemovalResult rem : removals) {
        TileCopies trialCopies = freshCopies();
        for (int id : rem.removedTiles()) trialCopies.release(id);
        int[] trialHand = rem.hand().clone();
        List<RecordEvent> trialEvents = new ArrayList<>(rem.events());
        int trialIndicator = assign(trialCopies, trialHand, workIndicator, trialEvents);
        applyTsumogiri(trialEvents);
        try {
          NukiRewriter.InsertResult inserted =
              NukiRewriter.insertWithScore(
                  variant,
                  seat,
                  editor.round(),
                  editor.honba(),
                  editor.kyotaku(),
                  editor.scores(),
                  trialHand,
                  trialIndicator,
                  trialEvents,
                  nukiDeltas,
                  trialCopies,
                  baseline.view(),
                  rem.kanDoraShifted(),
                  rem.auxPenalty());
          if (bestEvents == null || inserted.totalScore() < bestScore) {
            bestScore = inserted.totalScore();
            bestHand = trialHand;
            bestIndicator = trialIndicator;
            bestEvents = inserted.events();
            bestShifted = rem.kanDoraShifted();
          }
        } catch (ReviewerException failure) {
          if (firstFailure == null) firstFailure = failure;
        }
      }
      if (bestEvents == null) throw firstFailure;
      workHand = bestHand;
      workIndicator = bestIndicator;
      workEvents = new ArrayList<>(bestEvents);
      kanDoraShifted = bestShifted;
    } else if (hasRemoval) {
      NukiRewriter.RemovalResult removed =
          NukiRewriter.removeCandidates(
                  variant,
                  seat,
                  decision.kind(),
                  editor.round(),
                  editor.honba(),
                  editor.kyotaku(),
                  editor.scores(),
                  workHand,
                  workIndicator,
                  workEvents,
                  nukiDeltas,
                  baseline.view())
              .getFirst();
      workHand = removed.hand();
      workEvents = new ArrayList<>(removed.events());
      kanDoraShifted = removed.kanDoraShifted();
      for (int id : removed.removedTiles()) copies.release(id);
      workIndicator = assign(copies, workHand, workIndicator, workEvents);
      applyTsumogiri(workEvents);
    } else {
      workIndicator = assign(copies, workHand, workIndicator, workEvents);
      applyTsumogiri(workEvents);
      if (hasAddition) {
        workEvents =
            new ArrayList<>(
                NukiRewriter.insertWithScore(
                        variant,
                        seat,
                        editor.round(),
                        editor.honba(),
                        editor.kyotaku(),
                        editor.scores(),
                        workHand,
                        workIndicator,
                        workEvents,
                        nukiDeltas,
                        copies,
                        baseline.view(),
                        false,
                        0)
                    .events());
      }
    }

    editor.replaceStart(honba, kyotaku - deposited, scores);
    return new RewrittenRound(
        editor.round(),
        editor.honba(),
        editor.kyotaku(),
        editor.scores(),
        workHand,
        workIndicator,
        List.copyOf(workEvents),
        table,
        kanDoraShifted);
  }

  private void applyTsumogiri(List<RecordEvent> workEvents) {
    for (Map.Entry<RiverKey, Boolean> entry : tsumogiri.entrySet()) {
      int position = discardPosition(workEvents, entry.getKey().seat(), entry.getKey().index());
      var discard = (RecordEvent.Discard) workEvents.get(position);
      workEvents.set(
          position,
          new RecordEvent.Discard(
              discard.seat(), discard.tile(), entry.getValue(), discard.riichi()));
    }
  }

  /**
   * 替えた牌の物理牌を全て空けてから、新しい牌ごとに空いている写しを割り当てて書く。結果が変更の順に左右されないよう、空ける物理牌の
   * 番号の順に割り当てる。書き込み前に全ての位置を解決し、同じ物理牌を別の変更へ再割り当てしても衝突しないようにする。
   */
  private int assign(
      TileCopies targetCopies, int[] workHand, int workIndicator, List<RecordEvent> workEvents) {
    replacements.sort(Comparator.comparingInt(Replacement::removed));
    int[] discardPos = new int[replacements.size()];
    int[] entryPos = new int[replacements.size()];
    for (int i = 0; i < replacements.size(); i++) {
      Replacement replacement = replacements.get(i);
      discardPos[i] = -1;
      entryPos[i] = -1;
      switch (replacement.slot()) {
        case Slot.Discarded(int owner, int riverIndex) -> {
          int position = discardPosition(workEvents, owner, riverIndex);
          discardPos[i] = position;
          if (owner == seat) {
            var discard = (RecordEvent.Discard) workEvents.get(position);
            entryPos[i] = findHeldEntry(workHand, workEvents, position, discard.tile());
          }
        }
        case Slot.Indicator ignored -> {}
        case Slot.Held(int removed) ->
            entryPos[i] = findHeldEntry(workHand, workEvents, workEvents.size(), removed);
      }
    }
    for (Replacement replacement : replacements) targetCopies.release(replacement.removed());
    int indicator = workIndicator;
    for (int i = 0; i < replacements.size(); i++) {
      Replacement replacement = replacements.get(i);
      int id = targetCopies.reveal(TileCode.face(replacement.tile()));
      switch (replacement.slot()) {
        case Slot.Discarded(int owner, int ignored) -> {
          int position = discardPos[i];
          var discard = (RecordEvent.Discard) workEvents.get(position);
          workEvents.set(
              position,
              new RecordEvent.Discard(discard.seat(), id, discard.tsumogiri(), discard.riichi()));
          if (owner == seat) {
            int entry = entryPos[i];
            if (entry < Variant.HAND) workHand[entry] = id;
            else workEvents.set(entry - Variant.HAND, new RecordEvent.Draw(seat, id));
          }
        }
        case Slot.Indicator(int index) -> {
          if (index == 0) indicator = id;
          else {
            int position = indicatorPosition(workEvents, index);
            workEvents.set(position, new RecordEvent.DoraReveal(id));
          }
        }
        case Slot.Held ignored -> {
          int entry = entryPos[i];
          if (entry < Variant.HAND) workHand[entry] = id;
          else workEvents.set(entry - Variant.HAND, new RecordEvent.Draw(seat, id));
        }
      }
    }
    return indicator;
  }

  private static int discardPosition(List<RecordEvent> events, int owner, int riverIndex) {
    int seen = 0;
    for (int pos = 0; pos < events.size(); pos++) {
      if (events.get(pos) instanceof RecordEvent.Discard d && d.seat() == owner) {
        if (seen++ == riverIndex) return pos;
      }
    }
    throw new IllegalStateException("Seat " + owner + " has no discard at index " + riverIndex);
  }

  private static int indicatorPosition(List<RecordEvent> events, int index) {
    int revealed = 0;
    for (int pos = 0; pos < events.size(); pos++) {
      if (events.get(pos) instanceof RecordEvent.DoraReveal && ++revealed == index) return pos;
    }
    throw new IllegalStateException("Indicator " + index + " is not revealed before the decision");
  }

  private int findHeldEntry(int[] workHand, List<RecordEvent> events, int limit, int physicalId) {
    for (int i = 0; i < Variant.HAND; i++) {
      if (workHand[i] == physicalId) return i;
    }
    for (int pos = 0; pos < limit; pos++) {
      if (events.get(pos) instanceof RecordEvent.Draw draw
          && draw.seat() == seat
          && draw.tile() == physicalId) {
        return Variant.HAND + pos;
      }
    }
    throw new IllegalStateException(
        "Tile " + physicalId + " never entered the hand of seat " + seat);
  }

  private int[] nukiDeltas(List<Integer> edits) {
    int[] deltas = new int[seats];
    if (edits.isEmpty()) return deltas;
    if (edits.size() != seats) {
      throw new ReviewerException(
          ErrorCode.INVALID_REQUEST, "edits.nuki must contain " + seats + " counts.");
    }
    if (!variant.has(RuleFlag.NUKI)) {
      throw invalidEdit("edits.nuki: this variant does not support kita (nuki).");
    }
    for (int player = 0; player < seats; player++) {
      Integer raw = edits.get(player);
      if (raw == null || raw < 0 || raw > Tiles.COPIES) {
        throw invalidEdit(
            "edits.nuki[" + player + "]: kita count must be between 0 and " + Tiles.COPIES + ".");
      }
      deltas[player] = raw - players.get(player).nuki();
    }
    return deltas;
  }

  /** 判断の時点の持ち点を受け取り、局の始まりの持ち点を同じ差だけ動かす。 */
  private int[] scores(List<Integer> edits) {
    int[] scores = recorded.start().scores();
    for (int player = 0; player < edits.size(); player++) {
      int score = edits.get(player);
      String name = "edits.scores[" + player + "]";
      if (score % ScenarioLimits.POINT_UNIT != 0)
        throw invalidEdit(name + ": scores must be multiples of 100.");
      if (score < ScenarioLimits.MIN_SCORE || score > ScenarioLimits.MAX_SCORE)
        throw invalidEdit(name + ": the score is out of range.");
      scores[player] += score - players.get(player).score();
      players.set(player, players.get(player).withScore(score));
    }
    return scores;
  }

  private static int requireHonba(int honba) {
    if (honba < 0 || honba > ScenarioLimits.MAX_HONBA)
      throw invalidEdit(
          "edits.honba: honba must be between 0 and " + ScenarioLimits.MAX_HONBA + ".");
    return honba;
  }

  /** 判断の時点の供託は、この局で判断までに出た立直棒の数より少なくできない。 */
  private int requireKyotaku(int kyotaku, int deposited) {
    int max = ScenarioLimits.maxKyotaku(variant);
    if (kyotaku < deposited || kyotaku > max)
      throw invalidEdit(
          "edits.kyotaku: kyotaku must be between "
              + deposited
              + " (riichi sticks deposited in this round) and "
              + max
              + ".");
    return kyotaku;
  }

  private static void requireTile(String tile, String name) {
    if (!TileCode.isValid(tile)) throw invalidEdit(name + ": invalid tile code " + tile + ".");
  }

  private static ReviewerException invalidEdit(String message) {
    return new ReviewerException(ErrorCode.INVALID_EDIT, message);
  }

  /** 新しい物理牌を書く所。 */
  private sealed interface Slot {
    /** 打牌（席と河の中の位置）。 */
    record Discarded(int seat, int riverIndex) implements Slot {}

    /** ドラ表示牌の番号（0 は局の始め）。 */
    record Indicator(int index) implements Slot {}

    /** 判断する席の手にある物理牌（その牌が手に入った所へ書く）。 */
    record Held(int physicalId) implements Slot {}
  }

  private record RiverKey(int seat, int index) implements Comparable<RiverKey> {
    @Override
    public int compareTo(RiverKey other) {
      int bySeat = Integer.compare(seat, other.seat);
      return bySeat != 0 ? bySeat : Integer.compare(index, other.index);
    }
  }

  /**
   * 物理牌を替える 1 枚。
   *
   * @param removed 局から外す物理牌
   * @param tile 新しい牌
   * @param slot 新しい牌の物理牌を書く所
   */
  private record Replacement(int removed, String tile, Slot slot) {}
}
