package com.epsilon.prism.input;

import com.epsilon.agent.observe.codec.SchemaDigest;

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
  };

  /** この機能が足したフィールドの名前・書き方・語彙・繰り返しを、宣言の順に並べる。 */
  <E extends Enum<E> & FieldSpec.BoundedField> String fields(TokenLayout<E> layout) {
    StringBuilder fields = new StringBuilder();
    for (E field : layout.fields()) {
      if (field.feature() != this) continue;
      FieldSpec spec = layout.spec(field);
      fields.append(field).append(':').append(spec.coding()).append(':');
      fields.append(spec.vocabulary()).append('x').append(spec.repeats()).append(',');
    }
    return fields.toString();
  }

  abstract void describe(SchemaDigest digest, InputFormat format);
}
