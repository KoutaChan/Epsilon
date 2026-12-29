package com.epsilon.reviewer.view;

import com.epsilon.mahjong.engine.RoundEnd;
import com.epsilon.mahjong.record.RoundResult;
import com.epsilon.mahjong.rules.EndKind;
import com.epsilon.mahjong.rules.RoundOutcome;
import com.epsilon.mahjong.rules.Settlement;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.ScoringYaku;
import com.epsilon.mahjong.score.WinScore;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;

/**
 * 和了 1 つ。和了した席と放銃した席は牌譜の結果から、採点はエンジンの局末から、和了牌は表示用の卓から取る。
 *
 * @param target 放銃した席。ツモなら {@code actor} と同じ
 * @param winningTile 和了牌の記号（ツモ牌、打牌、槍槓された加槓の牌、または抜いた北）
 */
public record WinView(int actor, int target, String winningTile, Details details) {
  /**
   * 採点の内訳。
   *
   * @param han 役とドラの翻の合計。役満なら 0
   * @param fu 符。役満なら null
   * @param points 本場・供託・包を含まない和了点（ツモなら、払う席の支払いの合計）
   * @param yakuman 役満の倍率。役満でなければ 0
   * @param yaku 役とドラ。役満なら役満の役だけ
   * @param uraIndicators 裏ドラ表示牌の記号（表示牌の順）。立直の和了でないか、めくった表示牌が無ければ null
   */
  public record Details(
      int han, Integer fu, int points, int yakuman, List<Yaku> yaku, List<String> uraIndicators) {}

  /**
   * 内訳に並べる役 1 つ。
   *
   * @param code {@link ScoringYaku} の名前。自風と場風の役牌には風を付ける（YAKUHAI_SEAT_E など）。ドラは
   *     DORA・AKADORA・URADORA・NUKIDORA
   * @param han 翻。役満の役なら 0
   * @param yakuman 役満の倍率。役満でない役は 0
   */
  public record Yaku(String code, int han, int yakuman) {}

  /**
   * @param table 局の最後のイベントまで進めた表示用の卓
   * @param end エンジンの局末（和了は結果と同じ順に並ぶ）
   * @param index 何番目の和了か
   */
  public static WinView of(RecordTable table, RoundResult result, RoundEnd end, int index) {
    int winner = result.wins().get(index).seat();
    return new WinView(
        winner,
        result.kind() == EndKind.TSUMO ? winner : result.loser(),
        table.lastTile(),
        details(table.variant(), table.round(), result, end, index));
  }

  private static Details details(
      Variant variant, int round, RoundResult result, RoundEnd end, int index) {
    WinScore score = end.score(index);
    boolean limit = score.yakuman() > 0;
    boolean riichi = score.has(ScoringYaku.RIICHI) || score.has(ScoringYaku.DOUBLE_RIICHI);
    return new Details(
        score.han(),
        limit ? null : score.fu(),
        points(variant, round, end.outcome(), index, score.base()),
        score.yakuman(),
        yaku(variant, round, end.outcome().winner(index), score),
        riichi && result.uraCount() > 0
            ? IntStream.range(0, result.uraCount())
                .mapToObj(ura -> TileCode.of(variant.tiles(), result.ura(ura)))
                .toList()
            : null);
  }

  private static int points(Variant variant, int round, RoundOutcome outcome, int index, int base) {
    int winner = outcome.winner(index);
    int dealer = variant.dealer(round);
    int[] delta = new int[variant.seats()];
    if (outcome.kind() == EndKind.TSUMO)
      Settlement.tsumo(variant, base, winner, dealer, 0, RoundOutcome.NO_SEAT, delta);
    else
      Settlement.ron(
          variant, base, winner, outcome.loser(), dealer, 0, RoundOutcome.NO_SEAT, delta);
    return delta[winner];
  }

  /** 役を {@link ScoringYaku} の順に並べ、役満でなければ後ろにドラを足す。 */
  private static List<Yaku> yaku(Variant variant, int round, int winner, WinScore score) {
    List<Yaku> yaku = new ArrayList<>();
    for (ScoringYaku each : ScoringYaku.values())
      if (score.has(each)) {
        String code =
            switch (each) {
              case YAKUHAI_SEAT -> each.name() + wind(variant.seatWind(round, winner));
              case YAKUHAI_ROUND -> each.name() + wind(variant.roundWind(round));
              default -> each.name();
            };
        yaku.add(new Yaku(code, each.han(score.closed()), each.yakuman() ? 1 : 0));
      }
    if (score.yakuman() > 0) return yaku;
    addDora(yaku, "DORA", score.dora());
    addDora(yaku, "AKADORA", score.aka());
    addDora(yaku, "URADORA", score.ura());
    addDora(yaku, "NUKIDORA", score.nuki());
    return yaku;
  }

  private static String wind(int kind) {
    return "_" + TileCode.of(kind, false);
  }

  private static void addDora(List<Yaku> yaku, String code, int count) {
    if (count > 0) yaku.add(new Yaku(code, count, 0));
  }
}
