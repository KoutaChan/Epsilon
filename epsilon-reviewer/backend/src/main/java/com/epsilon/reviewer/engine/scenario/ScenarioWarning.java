package com.epsilon.reviewer.engine.scenario;

import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.mahjong.shape.HandShape;
import com.epsilon.mahjong.shape.ShapeAnalyzer;
import com.epsilon.mahjong.tile.Tiles;
import java.util.List;
import java.util.Objects;

/**
 * 北抜きなどの変更に伴って発生した、盤面・局状態の副作用。
 *
 * <p>編集前の {@code SeatTable} と編集後の {@code SeatTable} を比較して決定論的に算出する。
 *
 * @param code 副作用の種類
 * @param seat 対象の絶対席。局全体の副作用（振聴・第一巡・嶺上・海底・河底・槓ドラ位置）では null
 * @param furiten 表示用の振聴の種類。探索の採点には使用しない
 */
public record ScenarioWarning(Code code, Integer seat, Furiten furiten) {
  public ScenarioWarning(Code code, Integer seat) {
    this(code, seat, null);
  }

  public enum Furiten {
    DISCARD, TEMPORARY, RIICHI, UNKNOWN
  }

  // 河と待ちが一致すれば、見逃しフラグがあっても見逃しとは断定しない。
  static Furiten currentFuriten(SeatView view) {
    if (discardFuriten(view)) return Furiten.DISCARD;
    if (!view.furiten()) return null;
    if (view.riichi(view.seat()) != RiichiState.NONE) return Furiten.RIICHI;
    return view.waits() == 0 ? Furiten.UNKNOWN : Furiten.TEMPORARY;
  }

  // WinLegality.claimable と同じく、見逃しのほか自分の河にある待ち牌も含める。
  static boolean isFuriten(SeatView view) {
    return view.furiten() || discardFuriten(view);
  }

  private static boolean discardFuriten(SeatView view) {
    int seat = view.seat();
    long river = view.riverKinds(seat);
    if (river == 0) return false;
    TurnEvent last = view.last();
    // ツモ直後は waits() が空。立直中だけ、固定されたツモ前の待ちを復元する。
    if (view.riichi(seat) != RiichiState.NONE
        && last.kind() == TurnEvent.Kind.DRAW && last.seat() == seat) {
      var shape = new HandShape();
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        int count = view.count(kind) - (kind == last.tile() ? 1 : 0);
        for (int i = 0; i < count; i++) shape.add(kind);
      }
      for (int i = 0; i < view.meldCount(seat); i++) shape.addMeld();
      return (new ShapeAnalyzer(view.variant()).waits(shape) & river) != 0;
    }
    return (view.waits() & river) != 0;
  }

  static List<ScenarioWarning> furitenChange(boolean before, boolean after) {
    if (before == after) return List.of();
    return List.of(table(after ? Code.FURITEN_GAINED : Code.FURITEN_LOST));
  }

  /** 局面編集で起こり得る全 13 種類の副作用。 */
  public enum Code {
    /** 両立直が通常の立直に変わった（席ごと）。 */
    DOUBLE_RIICHI_LOST("double_riichi_lost", true),
    /** 通常の立直が両立直に変わった（席ごと）。 */
    DOUBLE_RIICHI_GAINED("double_riichi_gained", true),
    /** 一発が消えた（席ごと）。 */
    IPPATSU_LOST("ippatsu_lost", true),
    /** 一発が復活した（席ごと）。 */
    IPPATSU_GAINED("ippatsu_gained", true),
    /** 第一巡の状態が失われた（両立直・九種九牌・天地和に影響）。 */
    FIRST_TURN_LOST("first_turn_lost", false),
    /** 第一巡の状態が復活した（両立直・九種九牌・天地和に影響）。 */
    FIRST_TURN_GAINED("first_turn_gained", false),
    /** 現在のツモが嶺上（補充）ツモに変わった。 */
    RINSHAN_GAINED("rinshan_gained", false),
    /** 現在のツモが嶺上（補充）ツモから通常のツモに戻った。 */
    RINSHAN_LOST("rinshan_lost", false),
    /** 視点の席が振聴になった。 */
    FURITEN_GAINED("furiten_gained", false),
    /** 視点の席の振聴が解消した。 */
    FURITEN_LOST("furiten_lost", false),
    /** 海底・河底の対象となる局面に入った。 */
    HAITEI_GAINED("haitei_gained", false),
    /** 海底・河底の対象となる局面から抜けた。 */
    HAITEI_LOST("haitei_lost", false),
    /** 削除した北抜きに続いてめくられていた保留の槓ドラ表示牌が、同じ手番の後の位置へ移動した。 */
    KAN_DORA_SHIFTED("kan_dora_shifted", false);

    private final String wire;
    private final boolean perSeat;

    Code(String wire, boolean perSeat) {
      this.wire = wire;
      this.perSeat = perSeat;
    }

    /** プロトコル上のコード名。 */
    public String wire() {
      return wire;
    }

    /** 席を指定する副作用か。 */
    public boolean perSeat() {
      return perSeat;
    }
  }

  public ScenarioWarning {
    Objects.requireNonNull(code, "code");
    if (code.perSeat() && seat == null) {
      throw new IllegalArgumentException(code + " requires a seat");
    }
    if (!code.perSeat() && seat != null) {
      throw new IllegalArgumentException(code + " does not take a seat");
    }
  }

  public static ScenarioWarning table(Code code) {
    return new ScenarioWarning(code, null);
  }

  public static ScenarioWarning seat(Code code, int seat) {
    return new ScenarioWarning(code, seat);
  }
}
