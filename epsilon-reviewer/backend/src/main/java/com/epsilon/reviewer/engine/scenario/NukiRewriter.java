package com.epsilon.reviewer.engine.scenario;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.EventKind;
import com.epsilon.mahjong.engine.EventLog;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatTable;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.TileCopies;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.mahjong.tile.Face;
import com.epsilon.reviewer.engine.scenario.LocatedDecision.Kind;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning.Code;
import com.epsilon.reviewer.engine.view.TileCode;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * 三人打ちのもしもで抜いた北（北抜き）の数を変えるための、最小変更の履歴書き換えと副作用の算出。
 *
 * <p>戦略（最小副作用ヒューリスティック）:
 *
 * <ul>
 *   <li>追加（+1）: 対象席の既存の合法なツモ（保留中の槓ドラが無い時点）を候補とし、元の局面と比較した副作用の重みが最小となる位置へ
 *       {@code Draw(北) → Nuki(北) → 元の Draw} を差し込む。同じ重みなら前の巡目を優先し、複数枚追加するときは別の巡目へ分散させる。
 *       他家のツモは伏せ牌（{@code TurnEvent.NONE}）のままなので、手牌・河・副露・ツモ切りは一切変えない。
 *   <li>削除（-1）: 現在の判断が北抜きへの応答（{@code NUKI_RESPONSE}）ならその直前の北抜きは削除しない。削除後に保留の槓ドラを
 *       めくる合法な位置が判断の前に無い北抜きも削除しない。残る候補から副作用の重みが最小のものを削る（自家はツモ北即抜きを優先し、
 *       同じ重みなら後の巡目を優先する）。自家が手牌に持っていた北を後から抜いた場合は、元の入牌位置（配牌かツモ）を当巡のツモ牌へ
 *       置き換えて当巡のツモを補充牌にすることで、最終手牌とツモ切りを保つ。
 * </ul>
 *
 * <p>避けられない境界ケース（いずれも再再生が合法なら許容し、{@link ScenarioWarning} で報告する）:
 *
 * <ul>
 *   <li>第一巡しかツモっていない席に +1 すると、第一巡の状態が失われる（両立直・九種九牌・天地和に影響）、または現在のツモが嶺上ツモに
 *       なる。
 *   <li>他家の一発が有効な期間しかツモが無い席に +1 すると、その一発が消える。
 *   <li>両立直が宣言された局で、両立直の前にしかツモが無い席に +1 すると、両立直が通常の立直に変わる。
 *   <li>他家の一発を消した唯一の北抜きを -1 すると、その一発が復活する。
 *   <li>他家の第一巡立直の前にあった唯一の北抜きを -1 すると、その立直が両立直に変わる。
 *   <li>自家が北抜き直後の補充ツモで判断しているときにその北抜きを -1 すると、現在のツモが通常ツモに戻る。
 *   <li>海底・河底の対象となる局面に入るか、そこから抜ける。
 *   <li>削除した北抜きの直後に保留の槓ドラ表示牌があった場合は、同じ手番の次の打牌・槓・北抜きへ移動する。
 * </ul>
 *
 * <p>物理的に不可能な変更（常に {@code invalid_edit} で断る）:
 *
 * <ul>
 *   <li>北抜きの無いルール（四人打ち）での変更、席ごとの値が 0〜4 の外、または見える北の総数が 4 を超える。
 *   <li>山の残り枚数（{@code liveLeft}）が負になる。
 *   <li>追加したい席が判断の前に一度も合法なツモをしていない（例: 東一巡目の親のツモで南・西家に +1、または全ツモが保留槓ドラ待ち）。
 *   <li>削除したい席の北抜きが現在の {@code NUKI_RESPONSE} の対象である、または保留槓ドラの移動先が判断の前に無い。
 * </ul>
 */
final class NukiRewriter {
  private static final Face NORTH = TileCode.face("N");

  // 副作用の回避優先度（大きいほど強く避ける）。
  static final int PENALTY_FURITEN = 10_000_000;
  private static final int PENALTY_DOUBLE_RIICHI = 1_000_000;
  private static final int PENALTY_IPPATSU = 100_000;
  private static final int PENALTY_FIRST_TURN = 10_000;
  private static final int PENALTY_RINSHAN = 5_000;
  private static final int PENALTY_HAITEI = 5_000;
  private static final int PENALTY_KAN_DORA_SHIFT = 2_000;
  private static final int PENALTY_HELD_NORTH = 100;
  private static final int PENALTY_REUSED_DRAW = 50;

  private NukiRewriter() {}

  /** 削除の結果。 */
  record RemovalResult(
      int[] hand,
      List<RecordEvent> events,
      List<Integer> removedTiles,
      boolean kanDoraShifted,
      int auxPenalty,
      boolean furitenBeforeEdits) {}

  /** 追加の結果。score は振聴以外の副作用罰分と補助罰分の合計。 */
  record InsertResult(List<RecordEvent> events, int score, boolean furiten) {}

  /**
   * 編集前の局面と編集後の局面を比較し、発生した副作用の一覧を返す。
   *
   * @param kanDoraShifted 削除した北抜きに付いていた保留の槓ドラ表示牌を移動したか
   */
  static List<ScenarioWarning> warnings(
      SeatView original, SeatView rewritten, boolean kanDoraShifted) {
    return warnings(original, rewritten, kanDoraShifted, false);
  }

  /**
   * 編集前の局面と編集後の局面を比較し、発生した副作用の一覧を返す。
   *
   * @param kanDoraShifted 削除した北抜きに付いていた保留の槓ドラ表示牌を移動したか
   * @param afterCall 編集後の局面が鳴き（チー・ポン）の直後か。true のとき、元の局面は直前の立直宣言牌を成立させて比較し、
   *     鳴きで両側とも消える一発・第一巡・嶺上の警告は出さない
   */
  static List<ScenarioWarning> warnings(
      SeatView original, SeatView rewritten, boolean kanDoraShifted, boolean afterCall) {
    List<ScenarioWarning> result =
        new ArrayList<>(nonFuritenWarnings(original, rewritten, kanDoraShifted, afterCall));
    result.addAll(
        ScenarioWarning.furitenChange(
            ScenarioWarning.isFuriten(original), ScenarioWarning.isFuriten(rewritten)));
    return List.copyOf(result);
  }

  /** 振聴以外の副作用を編集前の局面と比較して返す（削除と追加で相殺された変化は数えない）。 */
  static List<ScenarioWarning> nonFuritenWarnings(
      SeatView original, SeatView rewritten, boolean kanDoraShifted, boolean afterCall) {
    List<ScenarioWarning> result = new ArrayList<>();
    int seats = original.variant().seats();
    for (int seat = 0; seat < seats; seat++) {
      boolean origDouble = isDoubleRiichi(original, seat, afterCall);
      boolean newDouble = isDoubleRiichi(rewritten, seat, false);
      if (origDouble && !newDouble) result.add(ScenarioWarning.seat(Code.DOUBLE_RIICHI_LOST, seat));
      else if (!origDouble && newDouble)
        result.add(ScenarioWarning.seat(Code.DOUBLE_RIICHI_GAINED, seat));
    }
    if (!afterCall) {
      for (int seat = 0; seat < seats; seat++) {
        boolean origIppatsu = original.ippatsu(seat);
        boolean newIppatsu = rewritten.ippatsu(seat);
        if (origIppatsu && !newIppatsu) result.add(ScenarioWarning.seat(Code.IPPATSU_LOST, seat));
        else if (!origIppatsu && newIppatsu)
          result.add(ScenarioWarning.seat(Code.IPPATSU_GAINED, seat));
      }
      boolean origFirst = isFirstTurn(original);
      boolean newFirst = isFirstTurn(rewritten);
      if (origFirst && !newFirst) result.add(ScenarioWarning.table(Code.FIRST_TURN_LOST));
      else if (!origFirst && newFirst) result.add(ScenarioWarning.table(Code.FIRST_TURN_GAINED));
      boolean origRinshan = isRinshanDraw(original);
      boolean newRinshan = isRinshanDraw(rewritten);
      if (!origRinshan && newRinshan) result.add(ScenarioWarning.table(Code.RINSHAN_GAINED));
      else if (origRinshan && !newRinshan) result.add(ScenarioWarning.table(Code.RINSHAN_LOST));
    }
    if (!isLastTileState(original) && isLastTileState(rewritten))
      result.add(ScenarioWarning.table(Code.HAITEI_GAINED));
    else if (isLastTileState(original) && !isLastTileState(rewritten))
      result.add(ScenarioWarning.table(Code.HAITEI_LOST));
    if (kanDoraShifted) result.add(ScenarioWarning.table(Code.KAN_DORA_SHIFTED));
    return List.copyOf(result);
  }

  private static int nonFuritenPenalty(
      SeatView original, SeatView candidate, boolean kanDoraShifted) {
    return warningPenalty(nonFuritenWarnings(original, candidate, kanDoraShifted, false));
  }

  /**
   * 減らす分の北抜き（{@code deltas[seat] < 0}）について、合法に再再生できる全ての削除パターンを返す。採点は牌の編集後に行う。
   *
   * <p>1 局の北抜きは最大 4 回なので全組み合わせを列挙でき、後続の追加編集と組み合わせてバックトラックできる。
   */
  static List<RemovalResult> removeCandidates(
      Variant variant,
      int self,
      Kind decisionKind,
      int round,
      int honba,
      int kyotaku,
      int[] scores,
      int[] dealHand,
      int indicator,
      List<RecordEvent> baseEvents,
      int[] deltas) {
    int seats = variant.seats();
    int[] toRemove = new int[seats];
    for (int seat = 0; seat < seats; seat++) {
      toRemove[seat] = Math.max(0, -deltas[seat]);
    }
    boolean protectLastNuki = decisionKind == Kind.RESPONSE;
    var ws = new RuleWorkspace(variant);
    List<RemovalResult> results = new ArrayList<>();
    enumerateRemovals(
        variant,
        self,
        protectLastNuki,
        round,
        honba,
        kyotaku,
        scores,
        dealHand.clone(),
        indicator,
        baseEvents,
        toRemove,
        0,
        Integer.MAX_VALUE,
        new ArrayList<>(),
        false,
        0,
        ws,
        results);
    if (results.isEmpty()) {
      int failSeat =
          findFailingRemoveSeat(
              variant,
              self,
              protectLastNuki,
              round,
              honba,
              kyotaku,
              scores,
              dealHand,
              indicator,
              baseEvents,
              toRemove,
              ws);
      throw invalidEdit(
          "edits.nuki["
              + failSeat
              + "]: cannot remove a kita before the decision without breaking the replay"
              + (protectLastNuki ? " (the active kita response cannot be removed)." : "."));
    }
    return List.copyOf(results);
  }

  private static void enumerateRemovals(
      Variant variant,
      int self,
      boolean protectLastNuki,
      int round,
      int honba,
      int kyotaku,
      int[] scores,
      int[] hand,
      int indicator,
      List<RecordEvent> events,
      int[] remaining,
      int seat,
      int maxPosExclusive,
      List<Integer> removedTiles,
      boolean shiftedAny,
      int auxPenalty,
      RuleWorkspace ws,
      List<RemovalResult> out) {
    int seats = variant.seats();
    while (seat < seats && remaining[seat] == 0) {
      seat++;
      maxPosExclusive = Integer.MAX_VALUE;
    }
    if (seat == seats) {
      var probe = new SeatTable(variant, self);
      if (!tryReplay(probe, round, honba, kyotaku, scores, hand, indicator, events, ws)) {
        return;
      }
      out.add(
          new RemovalResult(
              hand.clone(),
              List.copyOf(events),
              List.copyOf(removedTiles),
              shiftedAny,
              auxPenalty,
              ScenarioWarning.isFuriten(probe.view())));
      return;
    }
    int protectedPos =
        protectLastNuki && !events.isEmpty() && events.getLast() instanceof RecordEvent.Nuki
            ? events.size() - 1
            : -1;
    List<Integer> positions = new ArrayList<>();
    for (int pos = 0; pos < events.size(); pos++) {
      if (events.get(pos) instanceof RecordEvent.Nuki nuki && nuki.seat() == seat) {
        positions.add(pos);
      }
    }
    // 同じ罰分なら後の巡目の北抜きを優先して削除するよう、末尾から降順に列挙する。
    for (int i = positions.size() - 1; i >= 0; i--) {
      int pos = positions.get(i);
      if (pos >= maxPosExclusive || pos == protectedPos) continue;
      RecordEvent.Nuki nuki = (RecordEvent.Nuki) events.get(pos);
      RemovalAttempt attempt = tryRemoveOne(seat, self, hand, events, pos);
      if (attempt == null) continue;
      int nextAux = auxPenalty + (attempt.heldNorth ? PENALTY_HELD_NORTH : 0) + Math.max(0, 100 - i);
      remaining[seat]--;
      removedTiles.add(nuki.tile());
      enumerateRemovals(
          variant,
          self,
          protectLastNuki,
          round,
          honba,
          kyotaku,
          scores,
          attempt.hand,
          indicator,
          attempt.events,
          remaining,
          seat,
          pos,
          removedTiles,
          shiftedAny || attempt.kanDoraShifted,
          nextAux,
          ws,
          out);
      removedTiles.removeLast();
      remaining[seat]++;
    }
  }

  private static int findFailingRemoveSeat(
      Variant variant,
      int self,
      boolean protectLastNuki,
      int round,
      int honba,
      int kyotaku,
      int[] scores,
      int[] dealHand,
      int indicator,
      List<RecordEvent> baseEvents,
      int[] toRemove,
      RuleWorkspace ws) {
    int firstSeat = 0;
    int seatCount = 0;
    for (int seat = 0; seat < toRemove.length; seat++) {
      if (toRemove[seat] > 0) {
        if (seatCount == 0) firstSeat = seat;
        seatCount++;
      }
    }
    if (seatCount <= 1) return firstSeat;
    for (int seat = 0; seat < toRemove.length; seat++) {
      if (toRemove[seat] <= 0) continue;
      int[] single = new int[toRemove.length];
      single[seat] = toRemove[seat];
      List<RemovalResult> probe = new ArrayList<>();
      enumerateRemovals(
          variant,
          self,
          protectLastNuki,
          round,
          honba,
          kyotaku,
          scores,
          dealHand.clone(),
          indicator,
          baseEvents,
          single,
          0,
          Integer.MAX_VALUE,
          new ArrayList<>(),
          false,
          0,
          ws,
          probe);
      if (probe.isEmpty()) return seat;
    }
    return firstSeat;
  }

  /**
   * 増やす分の北抜き（{@code deltas[seat] > 0}）を、全席まとめてバックトラック探索し、非振聴・振聴それぞれで
   * 副作用が最小となる差し込み結果を最大 2 件返す。
   *
   * <p>追加する北の物理牌は、河・ドラ・手牌の割り当てと削除分の解放が終わった後の {@code copies} から確保する。
   */
  static List<InsertResult> insertOutcomes(
      Variant variant,
      int self,
      int round,
      int honba,
      int kyotaku,
      int[] scores,
      int[] dealHand,
      int indicator,
      List<RecordEvent> baseEvents,
      int[] deltas,
      TileCopies copies,
      SeatView originalView,
      boolean kanDoraShifted,
      int baseAuxPenalty) {
    int seats = variant.seats();
    int totalToAdd = 0;
    for (int seat = 0; seat < seats; seat++) {
      if (deltas[seat] > 0) totalToAdd += deltas[seat];
    }
    if (totalToAdd == 0) {
      var probe = new SeatTable(variant, self);
      if (!tryReplay(probe, round, honba, kyotaku, scores, dealHand, indicator, baseEvents, new RuleWorkspace(variant))) {
        throw invalidEdit("edits.nuki: cannot replay the round after applying edits.");
      }
      boolean furiten = ScenarioWarning.isFuriten(probe.view());
      int score = nonFuritenPenalty(originalView, probe.view(), kanDoraShifted) + baseAuxPenalty;
      return List.of(new InsertResult(List.copyOf(baseEvents), score, furiten));
    }

    int[] stepSeats = new int[totalToAdd];
    int cursor = 0;
    for (int seat = 0; seat < seats; seat++) {
      for (int i = 0; i < deltas[seat]; i++) stepSeats[cursor++] = seat;
    }
    int[] peiIds = new int[totalToAdd];
    int allocated = 0;
    try {
      for (int i = 0; i < totalToAdd; i++) {
        peiIds[i] = copies.reveal(NORTH);
        allocated++;
      }
      var ws = new RuleWorkspace(variant);
      // best[0]: 非振聴の最善、best[1]: 振聴の最善。
      InsertResult[] best = new InsertResult[2];
      searchInsert(
          variant,
          self,
          round,
          honba,
          kyotaku,
          scores,
          dealHand,
          indicator,
          baseEvents,
          stepSeats,
          peiIds,
          0,
          Set.of(),
          0,
          baseAuxPenalty,
          null,
          originalView,
          kanDoraShifted,
          ws,
          best);
      if (best[0] == null && best[1] == null) {
        int failSeat =
            findFailingInsertSeat(
                variant,
                self,
                round,
                honba,
                kyotaku,
                scores,
                dealHand,
                indicator,
                baseEvents,
                deltas,
                peiIds[0],
                ws);
        releaseAll(copies, peiIds, allocated);
        allocated = 0;
        throw invalidEdit(
            "edits.nuki["
                + failSeat
                + "]: cannot insert kita without breaking the recorded play. Check for a prior draw"
                + " and enough live tiles for subsequent calls, riichi and replacement draws.");
      }
      List<InsertResult> outcomes = new ArrayList<>(2);
      if (best[0] != null) outcomes.add(best[0]);
      if (best[1] != null) outcomes.add(best[1]);
      return List.copyOf(outcomes);
    } catch (RuntimeException failure) {
      if (allocated > 0) releaseAll(copies, peiIds, allocated);
      throw failure;
    }
  }

  private static void searchInsert(
      Variant variant,
      int self,
      int round,
      int honba,
      int kyotaku,
      int[] scores,
      int[] dealHand,
      int indicator,
      List<RecordEvent> currentEvents,
      int[] stepSeats,
      int[] peiIds,
      int step,
      Set<Integer> usedDraws,
      int minPos,
      int auxPenaltySoFar,
      SeatView lastView,
      SeatView originalView,
      boolean kanDoraShifted,
      RuleWorkspace ws,
      InsertResult[] best) {
    if (step == stepSeats.length) {
      boolean furiten = ScenarioWarning.isFuriten(lastView);
      int bucket = furiten ? 1 : 0;
      int score = nonFuritenPenalty(originalView, lastView, kanDoraShifted) + auxPenaltySoFar;
      if (best[bucket] == null || score < best[bucket].score()) {
        best[bucket] = new InsertResult(List.copyOf(currentEvents), score, furiten);
      }
      return;
    }

    int seat = stepSeats[step];
    boolean sameSeatAsPrev = step > 0 && stepSeats[step - 1] == seat;
    Set<Integer> activeUsed = sameSeatAsPrev ? usedDraws : Set.of();
    int activeMinPos = sameSeatAsPrev ? minPos : 0;

    boolean[] doraPending = doraPendingBefore(currentEvents);
    int[] wallSegments = wallSegmentsBefore(currentEvents);
    Set<Long> seenBuckets = new HashSet<>();
    List<StepCandidate> candidates = new ArrayList<>();
    int drawOrdinal = 0;
    for (int pos = 0; pos < currentEvents.size(); pos++) {
      if (!(currentEvents.get(pos) instanceof RecordEvent.Draw draw) || draw.seat() != seat) continue;
      int ordinal = drawOrdinal++;
      if (pos < activeMinPos || doraPending[pos]) continue;
      List<RecordEvent> trial = insertOne(currentEvents, pos, seat, self, peiIds[step]);
      var probe = new SeatTable(variant, self);
      if (!tryReplay(probe, round, honba, kyotaku, scores, dealHand, indicator, trial, ws)) {
        continue;
      }
      boolean reused = activeUsed.contains(pos);
      long key = probeBucketKey(probe.view(), wallSegments[pos], reused);
      // 同じ壁区間・同じ局面状態では、より前のツモが常に補助罰分でも後続探索範囲でも有利。
      if (!seenBuckets.add(key)) continue;
      int stepAux = (reused ? PENALTY_REUSED_DRAW : 0) + ordinal;
      int heuristic =
          nonFuritenPenalty(originalView, probe.view(), kanDoraShifted)
              + auxPenaltySoFar
              + stepAux;
      candidates.add(new StepCandidate(heuristic, pos, stepAux, trial, probe.view()));
    }
    candidates.sort(Comparator.comparingInt(StepCandidate::heuristic));
    for (StepCandidate candidate : candidates) {
      Set<Integer> nextUsed = new HashSet<>();
      for (int old : activeUsed) {
        nextUsed.add(old >= candidate.pos ? old + 2 : old);
      }
      nextUsed.add(candidate.pos);
      nextUsed.add(candidate.pos + 2);
      searchInsert(
          variant,
          self,
          round,
          honba,
          kyotaku,
          scores,
          dealHand,
          indicator,
          candidate.events,
          stepSeats,
          peiIds,
          step + 1,
          nextUsed,
          candidate.pos + 1,
          auxPenaltySoFar + candidate.stepAux,
          candidate.view,
          originalView,
          kanDoraShifted,
          ws,
          best);
    }
  }

  private static int findFailingInsertSeat(
      Variant variant,
      int self,
      int round,
      int honba,
      int kyotaku,
      int[] scores,
      int[] dealHand,
      int indicator,
      List<RecordEvent> baseEvents,
      int[] deltas,
      int probePeiId,
      RuleWorkspace ws) {
    int firstSeat = 0;
    boolean foundFirst = false;
    boolean[] doraPending = doraPendingBefore(baseEvents);
    for (int seat = 0; seat < deltas.length; seat++) {
      if (deltas[seat] <= 0) continue;
      if (!foundFirst) {
        firstSeat = seat;
        foundFirst = true;
      }
      boolean anyLegal = false;
      for (int pos = 0; pos < baseEvents.size(); pos++) {
        if (!(baseEvents.get(pos) instanceof RecordEvent.Draw draw) || draw.seat() != seat) continue;
        if (doraPending[pos]) continue;
        List<RecordEvent> trial = insertOne(baseEvents, pos, seat, self, probePeiId);
        var probe = new SeatTable(variant, self);
        if (tryReplay(probe, round, honba, kyotaku, scores, dealHand, indicator, trial, ws)) {
          anyLegal = true;
          break;
        }
      }
      if (!anyLegal) return seat;
    }
    return firstSeat;
  }

  private static void releaseAll(TileCopies copies, int[] peiIds, int count) {
    for (int i = 0; i < count; i++) {
      copies.release(peiIds[i]);
    }
  }

  /** 各イベントを適用する前に残っている、山枚数の制約を受け得るイベント数を数える。 */
  // ポン・チーは補充ツモを伴わない。後続のツモがあれば鳴き時点の残りは最低1枚、
  // なければ鳴き以降に挿入候補はない。区間は分けず、残り0枚の鳴きは replayStrict で拒否する。
  private static int[] wallSegmentsBefore(List<RecordEvent> events) {
    int[] segments = new int[events.size()];
    int seg = 0;
    for (int i = events.size() - 1; i >= 0; i--) {
      segments[i] = seg;
      RecordEvent event = events.get(i);
      if (event instanceof RecordEvent.Discard d && d.riichi()
          || event instanceof RecordEvent.Nuki
          || event instanceof RecordEvent.AddedKan
          || event instanceof RecordEvent.ClosedKan
          || event instanceof RecordEvent.Call c
              && Meld.of(c.meld()).type() == Meld.Type.DAIMINKAN) {
        seg++;
      }
    }
    return segments;
  }

  private static long probeBucketKey(SeatView view, int wallSegment, boolean reused) {
    long key = wallSegment;
    key = (key << 1) | (reused ? 1L : 0L);
    key = (key << 1) | (isFirstTurn(view) ? 1L : 0L);
    key = (key << 1) | (ScenarioWarning.isFuriten(view) ? 1L : 0L);
    key = (key << 1) | (isRinshanDraw(view) ? 1L : 0L);
    int seats = view.variant().seats();
    for (int seat = 0; seat < seats; seat++) {
      key = (key << 2) | (view.riichi(seat).ordinal() & 0x3L);
      key = (key << 1) | (view.ippatsu(seat) ? 1L : 0L);
    }
    return key;
  }

  private static List<RecordEvent> insertOne(
      List<RecordEvent> events, int pos, int seat, int self, int peiId) {
    List<RecordEvent> trial = new ArrayList<>(events.size() + 2);
    trial.addAll(events.subList(0, pos));
    if (seat == self) {
      trial.add(new RecordEvent.Draw(self, peiId));
      trial.add(new RecordEvent.Nuki(self, peiId));
      trial.add(events.get(pos));
    } else {
      trial.add(new RecordEvent.Draw(seat, TurnEvent.NONE));
      trial.add(new RecordEvent.Nuki(seat, peiId));
      trial.add(events.get(pos));
    }
    trial.addAll(events.subList(pos + 1, events.size()));
    return trial;
  }

  /**
   * 位置 {@code nukiPos} の北抜きを 1 つ削除したコピーを作る。不可能なら null を返す。
   *
   * <p>他家の場合: {@code Nuki(s, pei)} と直後の補充 {@code Draw(s, NONE)} を削る。
   *
   * <p>自家の場合:
   *
   * <ul>
   *   <li>ツモ北即抜き（直前が {@code Draw(self, pei)}）: {@code Draw(self, pei)} と {@code Nuki(self, pei)}
   *       を削り、補充ツモ {@code Draw(self, R)} をそのまま残す。
   *   <li>手牌に持っていた北を後から抜いた場合（{@code pei} が配牌か前のツモで入り、直前が {@code Draw(self, X)}）:
   *       {@code pei} が入った所を {@code X} に替え、直前の {@code Draw(self, X)} を補充ツモ {@code Draw(self, R)}
   *       に替え、{@code Nuki(self, pei)} と {@code Draw(self, R)} を削る。
   * </ul>
   *
   * <p>北抜きの直後に保留の槓ドラ表示牌 {@code DoraReveal(d)} が続いていれば、その手番で次に {@code d} をめくれる
   * 位置（打牌・暗槓・加槓・北抜きの直後）へ移動する。判断の前に移動先が無ければ null を返す。
   */
  private static RemovalAttempt tryRemoveOne(
      int seat, int self, int[] dealHand, List<RecordEvent> events, int nukiPos) {
    if (nukiPos <= 0 || !(events.get(nukiPos) instanceof RecordEvent.Nuki nuki)) return null;
    if (!(events.get(nukiPos - 1) instanceof RecordEvent.Draw prevDraw)
        || prevDraw.seat() != seat) {
      return null;
    }
    int pos = nukiPos + 1;
    RecordEvent.DoraReveal shiftedReveal = null;
    if (pos < events.size() && events.get(pos) instanceof RecordEvent.DoraReveal reveal) {
      shiftedReveal = reveal;
      pos++;
    }
    if (pos >= events.size()
        || !(events.get(pos) instanceof RecordEvent.Draw replacementDraw)
        || replacementDraw.seat() != seat) {
      return null;
    }
    int replacementPos = pos;

    int[] nextHand = dealHand.clone();
    List<RecordEvent> nextEvents = new ArrayList<>(events.size());
    boolean heldNorth = false;
    if (seat == self && prevDraw.tile() != nuki.tile()) {
      heldNorth = true;
      int entry = findEntry(dealHand, events, nukiPos, self, nuki.tile());
      if (entry == -1) return null;
      if (entry < Variant.HAND) {
        nextHand[entry] = prevDraw.tile();
      }
      for (int i = 0; i < events.size(); i++) {
        if (i == nukiPos || i == replacementPos || shiftedReveal != null && i == nukiPos + 1) {
          continue;
        }
        if (i == entry - Variant.HAND) {
          nextEvents.add(new RecordEvent.Draw(self, prevDraw.tile()));
        } else if (i == nukiPos - 1) {
          nextEvents.add(new RecordEvent.Draw(self, replacementDraw.tile()));
        } else {
          nextEvents.add(events.get(i));
        }
      }
    } else if (seat == self) {
      // ツモ北即抜き: prevDraw (nukiPos - 1) と nuki (nukiPos) と（あれば）shiftedReveal を削る。
      for (int i = 0; i < events.size(); i++) {
        if (i == nukiPos - 1 || i == nukiPos || shiftedReveal != null && i == nukiPos + 1) {
          continue;
        }
        nextEvents.add(events.get(i));
      }
    } else {
      // 他家の北抜き: nuki と（あれば）shiftedReveal と補充ツモ replacementPos を削る。
      for (int i = 0; i < events.size(); i++) {
        if (i == nukiPos || i == replacementPos || shiftedReveal != null && i == nukiPos + 1) {
          continue;
        }
        nextEvents.add(events.get(i));
      }
    }

    if (shiftedReveal != null) {
      int insertAt = findRevealShiftTarget(nextEvents, nukiPos, seat);
      if (insertAt < 0) return null;
      nextEvents.add(insertAt, shiftedReveal);
    }
    return new RemovalAttempt(nextHand, nextEvents, heldNorth, shiftedReveal != null);
  }

  /**
   * 自家の手牌にある指定の物理牌 {@code physicalId} が {@code limit} より前で最後に入った位置を返す。
   * 配牌の {@code i} 枚目なら {@code i}、イベントの {@code pos} 番目なら {@code Variant.HAND + pos}。見つからなければ -1。
   */
  private static int findEntry(
      int[] dealHand, List<RecordEvent> events, int limit, int self, int physicalId) {
    int entry = -1;
    for (int i = 0; i < Variant.HAND; i++) {
      if (dealHand[i] == physicalId) entry = i;
    }
    for (int pos = 0; pos < limit; pos++) {
      if (events.get(pos) instanceof RecordEvent.Draw draw
          && draw.seat() == self
          && draw.tile() == physicalId) {
        entry = Variant.HAND + pos;
      }
    }
    return entry;
  }

  /**
   * 保留の槓ドラ表示牌を移動する先を探す。{@code from} 以降で、対象席が打牌・暗槓・加槓・北抜きを行った直後を返す。
   * 判断の前にそのようなイベントが無ければ -1。
   */
  private static int findRevealShiftTarget(List<RecordEvent> events, int from, int seat) {
    for (int i = Math.max(0, from); i < events.size(); i++) {
      RecordEvent event = events.get(i);
      if (event instanceof RecordEvent.Discard d && d.seat() == seat
          || event instanceof RecordEvent.ClosedKan c && c.seat() == seat
          || event instanceof RecordEvent.AddedKan a && a.seat() == seat
          || event instanceof RecordEvent.Nuki n && n.seat() == seat) {
        return i + 1;
      }
    }
    return -1;
  }

  /** 各イベントを適用する直前の時点で、保留中の槓ドラがあるかを返す。 */
  private static boolean[] doraPendingBefore(List<RecordEvent> events) {
    boolean[] pending = new boolean[events.size()];
    boolean deferred = false;
    for (int i = 0; i < events.size(); i++) {
      pending[i] = deferred;
      switch (events.get(i)) {
        case RecordEvent.Call call
            when com.epsilon.mahjong.action.Meld.of(call.meld()).type()
                == com.epsilon.mahjong.action.Meld.Type.DAIMINKAN ->
            deferred = true;
        case RecordEvent.AddedKan ignored -> deferred = true;
        case RecordEvent.DoraReveal ignored -> deferred = false;
        default -> {}
      }
    }
    return pending;
  }

  private static int warningPenalty(List<ScenarioWarning> warnings) {
    int total = 0;
    for (ScenarioWarning warning : warnings) {
      total +=
          switch (warning.code()) {
            case FURITEN_GAINED, FURITEN_LOST -> PENALTY_FURITEN;
            case DOUBLE_RIICHI_LOST, DOUBLE_RIICHI_GAINED -> PENALTY_DOUBLE_RIICHI;
            case IPPATSU_LOST, IPPATSU_GAINED -> PENALTY_IPPATSU;
            case FIRST_TURN_LOST, FIRST_TURN_GAINED -> PENALTY_FIRST_TURN;
            case RINSHAN_GAINED, RINSHAN_LOST -> PENALTY_RINSHAN;
            case HAITEI_GAINED, HAITEI_LOST -> PENALTY_HAITEI;
            case KAN_DORA_SHIFTED -> PENALTY_KAN_DORA_SHIFT;
          };
    }
    return total;
  }

  private static boolean isDoubleRiichi(SeatView view, int seat, boolean settlePendingDiscard) {
    if (view.riichi(seat) == RiichiState.DOUBLE_RIICHI) return true;
    if (!settlePendingDiscard || view.riichi(seat) != RiichiState.NONE) return false;
    EventLog events = view.events();
    int last = events.size() - 1;
    return last >= 0
        && events.kind(last) == EventKind.DISCARD
        && events.seat(last) == seat
        && events.riichi(last)
        && events.riverSize(seat) == 1
        && events.interruptions() == 0;
  }

  private static boolean isFirstTurn(SeatView view) {
    return view.events().interruptions() == 0 && view.events().riverSize(view.seat()) == 0;
  }

  private static boolean isLastTileState(SeatView view) {
    if (view.liveLeft() != 0) return false;
    TurnEvent last = view.last();
    return last.kind() == TurnEvent.Kind.DISCARD
        || (last.kind() == TurnEvent.Kind.DRAW && !last.rinshan());
  }

  private static boolean isRinshanDraw(SeatView view) {
    TurnEvent last = view.last();
    return last.kind() == TurnEvent.Kind.DRAW && last.rinshan();
  }

  static void replayStrict(
      SeatTable table,
      int round,
      int honba,
      int kyotaku,
      int[] scores,
      int[] hand,
      int indicator,
      List<RecordEvent> events,
      RuleWorkspace ws) {
    Variant variant = table.view().variant();
    table.startScenario(round, honba, kyotaku, scores, hand, indicator);
    for (RecordEvent event : events) {
      int liveLeft = table.view().liveLeft();
      switch (event) {
        case RecordEvent.Discard d when d.riichi() && liveLeft < variant.riichiMinWall() ->
            throw new IllegalStateException(
                "Seat "
                    + d.seat()
                    + " cannot declare riichi with "
                    + liveLeft
                    + " live tiles left.");
        case RecordEvent.Nuki n when liveLeft <= 0 ->
            throw new IllegalStateException(
                "Seat " + n.seat() + " cannot take out a north with no live tiles left.");
        case RecordEvent.AddedKan k when liveLeft <= 0 ->
            throw new IllegalStateException(
                "Seat " + k.seat() + " cannot declare an added kan with no live tiles left.");
        case RecordEvent.ClosedKan k when liveLeft <= 0 ->
            throw new IllegalStateException(
                "Seat " + k.seat() + " cannot declare a closed kan with no live tiles left.");
        case RecordEvent.Call c
            when liveLeft <= 0 ->
            throw new IllegalStateException(
                "Seat " + c.seat() + " cannot call with no live tiles left.");
        default -> {}
      }
      event.applyTo(table, ws);
    }
  }

  static boolean tryReplay(
      SeatTable table,
      int round,
      int honba,
      int kyotaku,
      int[] scores,
      int[] hand,
      int indicator,
      List<RecordEvent> events,
      RuleWorkspace ws) {
    try {
      replayStrict(table, round, honba, kyotaku, scores, hand, indicator, events, ws);
      return true;
    } catch (IllegalArgumentException | IllegalStateException failure) {
      return false;
    }
  }

  private static ReviewerException invalidEdit(String message) {
    return new ReviewerException(ErrorCode.INVALID_EDIT, message);
  }

  private record RemovalAttempt(
      int[] hand, List<RecordEvent> events, boolean heldNorth, boolean kanDoraShifted) {}

  private record StepCandidate(
      int heuristic, int pos, int stepAux, List<RecordEvent> events, SeatView view) {}
}
