package com.epsilon.prism.input;

import com.epsilon.agent.observe.codec.SchemaDigest;
import com.epsilon.mahjong.rules.Vocabulary;
import com.epsilon.mahjong.score.MeldYaku;

/** 基本の入力に加える列と、公開履歴の読み方。 */
public enum InputFeature {
  /** 各遷移の基本キーに続けて、牌の状態と公開情報の組のコードを書く。 */
  CANDIDATE_SEGMENTS {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      for (var slot : format.candidateCodes().slots()) {
        digest.with(
            slot.parameter(),
            slot.column() + "/" + slot.firstRow() + "/" + slot.space().describe());
      }
    }
  },
  /** 物理牌と公開順を使い、イベントの各列を公開時点で確定させる。 */
  PUBLIC_ORDER_EVENTS {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      digest.with(
          name(),
          "physical tiles, public position/"
              + format.eventCapacity()
              + ", caller on open meld, owner history through event");
    }
  },
  /** 牌のトークンに、数字と色のフィールドを足す。 */
  TILE_RANK_SUIT {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      digest.with(name(), fields(format.tile()));
    }
  },
  /** 色の違う数牌どうしの関係を、数字の差で分ける。 */
  CROSS_SUIT_RANK_DELTA {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      digest.with(name(), format.tileRelations().describe());
    }
  },
  /** 遷移に、その手の打牌が通ったら起きる途中流局を足す。 */
  ABORTIVE_DISCARDS {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      StringBuilder text = new StringBuilder(fields(format.transition()));
      for (var field : format.transition().fields()) {
        if (field.feature() == this) {
          text.append(format.transition().spec(field).values());
        }
      }
      digest.with(name(), text);
    }
  },
  /** 牌種を数字・色・字牌に分け、全席の副露と緑の印を渡す。 */
  BOARD_TILES {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      digest.with(name(), "honors replace tile ids/" + fields(format.tile()));
    }
  },
  /** 牌のトークンに、各相手の手が変わってから通った牌の印を足す。 */
  READING_FACTS {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      digest.with(name(), fields(format.tile()));
    }
  },
  /** 席のトークンに、公開した面子から見てまだ作れる役の印を足す。 */
  YAKU_FACTS {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      digest.with(name(), fields(format.seat()) + Vocabulary.of(MeldYaku.class, format.variant()));
    }
  },
  /** 牌のトークンに、自分の手番でその牌を打った後の手の事実を足す。 */
  DISCARD_FACTS {
    @Override
    void describe(SchemaDigest digest, InputFormat format) {
      digest.with(name(), fields(format.tile()));
    }

    @Override
    public int tableStage() {
      return 1;
    }
  };

  /**
   * この機能が足した埋め込みの列を、推論の重みの束の組の表に入れる段を返す。同じ段の機能の列は一緒に組に入れ、後の段の機能の列は、前の段までの
   * 列を全て入れた後に入れる。そのため、後の段の機能を足しても、前の段までの列の組は変わらない。
   *
   * @return 段（0 以上）
   */
  public int tableStage() {
    return 0;
  }

  /** この機能が足したフィールドの名前・書き方・語彙・繰り返しを、宣言の順に並べる。 */
  <E extends Enum<E> & FieldSpec.BoundedField> String fields(TokenLayout<E> layout) {
    StringBuilder fields = new StringBuilder();
    for (E field : layout.fields()) {
      if (field.feature() != this) continue;
      FieldSpec spec = layout.spec(field);
      fields.append(field).append(':').append(spec.describe()).append(',');
    }
    return fields.toString();
  }

  abstract void describe(SchemaDigest digest, InputFormat format);
}
