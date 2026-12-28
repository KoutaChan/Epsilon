package com.epsilon.reviewer.engine.scenario;

import java.util.Objects;

/**
 * 北抜きなどの変更に伴って発生した、盤面・局状態の副作用。
 *
 * <p>編集前の {@code SeatTable} と編集後の {@code SeatTable} を比較して決定論的に算出する。
 *
 * @param code 副作用の種類
 * @param seat 対象の絶対席。局全体の副作用（第一巡・嶺上・海底・河底・槓ドラ位置）では null
 */
public record ScenarioWarning(Code code, Integer seat) {

  /** 北抜き編集で起こり得る全 13 種類の副作用。 */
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
