package com.epsilon.reviewer.review;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.view.TileCode;
import java.util.List;
import java.util.stream.IntStream;

/**
 * 判断の候補 1 つ。
 *
 * @param actionId 行動の番号（{@code Action.code}）
 * @param value 価値を返すモデルなら最善との価値の差（損失。最善が 0）、返さないモデルなら確率
 * @param tiles 鳴きと槓に使う牌（protocol/result.ts の CALL_TYPES の手）。ほかの手は牌が行動の番号だけで決まるので null
 */
public record Candidate(int actionId, float value, List<String> tiles) {
  /** @param view 判断する席から見える卓 */
  static Candidate of(int actionId, float value, SeatView view) {
    Action action = Action.of(actionId);
    List<String> tiles =
        switch (action.type()) {
          case CHI -> chi(action, view);
          case PON -> set(action, 3, action.selection().red() || calledRed(action.tile(), view));
          case DAIMINKAN, ANKAN ->
              set(action, 4, holdsRed(action.tile(), view) || calledRed(action.tile(), view));
          case KAKAN ->
              set(action, 4, holdsRed(action.tile(), view) || ponRed(action.tile(), view));
          default -> null;
        };
    return new Candidate(actionId, value, tiles);
  }

  private static List<String> chi(Action action, SeatView view) {
    return IntStream.range(action.base(), action.base() + 3)
        .mapToObj(
            kind -> {
              boolean red =
                  kind == action.tile() ? calledRed(kind, view) : action.selection().red();
              return TileCode.of(kind, red && Tiles.contains(Tiles.FIVES, kind));
            })
        .toList();
  }

  /** 同じ種類の牌を並べる。赤があれば先頭に置く。 */
  private static List<String> set(Action action, int size, boolean red) {
    return IntStream.range(0, size)
        .mapToObj(index -> TileCode.of(action.tile(), red && index == 0))
        .toList();
  }

  /** 直前の打牌が、その種類の赤の 5 か。 */
  private static boolean calledRed(int kind, SeatView view) {
    TurnEvent last = view.last();
    return last.kind() == TurnEvent.Kind.DISCARD && last.tile() == kind && last.red();
  }

  private static boolean holdsRed(int kind, SeatView view) {
    int red = Tiles.physicalId(kind, Tiles.RED_COPY);
    return view.variant().tiles().red(red) && view.holds(red);
  }

  /** 加槓する種類のポンに赤が含まれるか。 */
  private static boolean ponRed(int kind, SeatView view) {
    return IntStream.range(0, view.meldCount(view.seat()))
        .mapToObj(index -> Meld.of(view.meld(view.seat(), index)))
        .anyMatch(meld -> meld.type() == Meld.Type.PON && meld.base() == kind && meld.red());
  }
}
