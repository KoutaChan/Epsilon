package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.rules.VariantScoped;
import com.epsilon.mahjong.rules.Vocabulary;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.TileTokens;
import java.util.List;

/**
 * 盤の入口の段が、牌の状態と並べて読む事実。学習しない値で、牌ごとに次の順に並ぶ。
 *
 * <pre>
 * 手牌の枚数 ≥ 1, 2, 3, 4   見えていない枚数 ≥ 1, 2, 3, 4   ドラの枚数 / 4   手牌の赤   緑一色の牌
 * 席ごとの、副露の種類（{@link Meld}）ごとの数。抜きドラは 4 で割る
 * </pre>
 */
public final class BoardFacts {

  /** 事実を作るときに読む、牌のフィールド。 */
  public static final List<TileField> FIELDS =
      List.of(
          TileField.HAND,
          TileField.UNSEEN,
          TileField.DORA,
          TileField.HAND_AKA,
          TileField.GREEN,
          TileField.MELDS);

  /** 副露の事実より前にある、事実の数。 */
  private static final int OWN = 11;

  /** 席ごとに事実にする副露。番号は、入力の副露のフィールドのビットの位置でもある。 */
  private enum Meld implements VariantScoped {
    CHI(RuleFlag.CHI),
    PON(null),
    KAN(null),
    /** 抜いた牌。数は 0〜4 で、一番上のビットから続けて持つ。 */
    NUKI(RuleFlag.NUKI);

    private final RuleFlag required;

    Meld(RuleFlag required) {
      this.required = required;
    }

    @Override
    public RuleFlag requires() {
      return required;
    }

    static List<Meld> of(Variant variant) {
      return Vocabulary.of(Meld.class, variant).constants();
    }
  }

  private BoardFacts() {}

  /** 牌ごとの事実の数。 */
  public static int count(Variant variant) {
    return OWN + variant.seats() * Meld.of(variant).size();
  }

  /** 事実にする副露の、入力のフィールドのビット。 */
  public static int meldBits(Variant variant) {
    int bits = 0;
    for (Meld meld : Meld.of(variant)) bits |= 1 << meld.ordinal();
    return bits;
  }

  /** 抜きドラの牌だけが 1 の印 [牌]。抜きドラの無いルールでは null。 */
  static float[] nukiDora(TileTokens tokens) {
    if (tokens.nukiDoraToken() < 0) return null;
    float[] marks = new float[tokens.count()];
    marks[tokens.nukiDoraToken()] = 1;
    return marks;
  }

  /** 事実を作る [行, 牌, 事実]（計算の型）。 */
  static NDArray of(Context context, NetworkInputs inputs) {
    NDArray fields = inputs.get(Tensor.TILE_CATEGORY);
    return context.scoped(scope -> scope.toCompute(facts(inputs, scope.toFloat(fields))), fields);
  }

  private static NDArray facts(NetworkInputs inputs, NDArray fields) {
    InputFormat format = inputs.format();
    int tiles = format.tiles();
    NDList facts = new NDList();
    for (TileField field : List.of(TileField.HAND, TileField.UNSEEN)) {
      NDArray count = column(fields, format, field, 0);
      for (int n = 1; n <= 4; n++) facts.add(count.gte(n).toType(DataType.FLOAT32, false));
    }
    NDArray dora = column(fields, format, TileField.DORA, 0);
    NDArray nukiDora = inputs.index().nukiDora();
    if (nukiDora != null) dora = dora.reshape(-1, tiles).sub(nukiDora).reshape(-1, 1);
    facts.add(dora.div(4));
    facts.add(column(fields, format, TileField.HAND_AKA, 0));
    facts.add(column(fields, format, TileField.GREEN, 0));
    for (int seat = 0; seat < format.seats(); seat++) {
      NDArray melds = column(fields, format, TileField.MELDS, seat);
      for (Meld meld : Meld.of(format.variant())) {
        NDArray bits = melds.div(1 << meld.ordinal()).floor();
        facts.add(meld == Meld.NUKI ? bits.div(4) : bits.mod(2));
      }
    }
    return NDArrays.concat(facts, 1).reshape(-1, tiles, facts.size());
  }

  private static NDArray column(NDArray fields, InputFormat format, TileField field, int seat) {
    int column = format.tile().column(field, seat);
    return fields.get(new NDIndex(":, {}:{}", column, column + 1));
  }
}
