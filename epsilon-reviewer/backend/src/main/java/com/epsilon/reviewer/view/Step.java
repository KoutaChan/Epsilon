package com.epsilon.reviewer.view;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.record.RecordEvent;
import java.util.Locale;

/**
 * 解析結果の文書に並ぶ手順のうち、卓で起きたこと 1 つ。
 *
 * @param actor 動いた席。局の始まり・終わりのように席を持たない手順は {@link #NO_ACTOR}
 */
public record Step(Kind kind, int actor) {
  public static final int NO_ACTOR = -1;

  public static final Step START_KYOKU = new Step(Kind.START_KYOKU, NO_ACTOR);
  public static final Step RYUKYOKU = new Step(Kind.RYUKYOKU, NO_ACTOR);
  public static final Step END_KYOKU = new Step(Kind.END_KYOKU, NO_ACTOR);
  public static final Step END_GAME = new Step(Kind.END_GAME, NO_ACTOR);

  /** 牌譜のイベントの手順。立直の宣言牌も打牌にする。 */
  public static Step of(RecordEvent event) {
    return switch (event) {
      case RecordEvent.Draw draw -> new Step(Kind.TSUMO, draw.seat());
      case RecordEvent.Discard discard -> new Step(Kind.DAHAI, discard.seat());
      case RecordEvent.Call call ->
          new Step(
              switch (Meld.of(call.meld()).type()) {
                case CHI -> Kind.CHI;
                case PON -> Kind.PON;
                case DAIMINKAN -> Kind.DAIMINKAN;
                case ANKAN, KAKAN -> throw new IllegalArgumentException("Not a call: " + call);
              },
              call.seat());
      case RecordEvent.ClosedKan kan -> new Step(Kind.ANKAN, kan.seat());
      case RecordEvent.AddedKan kan -> new Step(Kind.KAKAN, kan.seat());
      case RecordEvent.Nuki nuki -> new Step(Kind.NUKI, nuki.seat());
      case RecordEvent.RiichiAccepted accepted -> new Step(Kind.REACH_ACCEPTED, accepted.seat());
      case RecordEvent.DoraReveal ignored -> new Step(Kind.DORA, NO_ACTOR);
    };
  }

  /** 牌譜の 1 つのイベントが文書の手順のいくつになるか。立直の宣言牌は、宣言と打牌の 2 つになる。 */
  public static int count(RecordEvent event) {
    return declaresRiichi(event) ? 2 : 1;
  }

  public static boolean declaresRiichi(RecordEvent event) {
    return event instanceof RecordEvent.Discard discard && discard.riichi();
  }

  /** 手順の種類。protocol/result.ts の EVENT_KINDS と同じ名前で、北抜きは RiichiEnv の mjai に合わせて kita と書く。 */
  public enum Kind {
    START_KYOKU,
    TSUMO,
    DAHAI,
    CHI,
    PON,
    DAIMINKAN,
    ANKAN,
    KAKAN,
    NUKI("kita"),
    /** 立直の宣言。 */
    REACH,
    /** 立直の成立（供託の支払い）。 */
    REACH_ACCEPTED,
    /** 槓ドラの表示。 */
    DORA,
    HORA,
    RYUKYOKU,
    END_KYOKU,
    END_GAME;

    private final String wireName;

    Kind() {
      wireName = name().toLowerCase(Locale.ROOT);
    }

    Kind(String wireName) {
      this.wireName = wireName;
    }

    public String wireName() {
      return wireName;
    }
  }
}
