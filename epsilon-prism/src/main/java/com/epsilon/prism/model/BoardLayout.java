package com.epsilon.prism.model;

import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.rules.VariantScoped;
import com.epsilon.mahjong.rules.Vocabulary;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.TileTokens;

/** 盤の各段の近傍と重みの配置を宣言する。 */
public final class BoardLayout {
  public static final int CHANNELS = 64;
  public static final int MELD_CHANNEL = 11;

  /** 席ごとの副露を生値にする順。ordinal は MELDS のビット位置でもある。 */
  public enum Meld implements VariantScoped {
    CHI(RuleFlag.CHI),
    PON(null),
    KAN(null),
    NUKI(RuleFlag.NUKI);

    private final RuleFlag required;

    Meld(RuleFlag required) {
      this.required = required;
    }

    @Override
    public RuleFlag requires() {
      return required;
    }
  }

  public static int rawChannels(Variant variant) {
    return MELD_CHANNEL + variant.seats() * Vocabulary.of(Meld.class, variant).size();
  }

  public static int meldKinds(Variant variant) {
    int bits = 0;
    for (Meld kind : Vocabulary.of(Meld.class, variant).constants()) bits |= 1 << kind.ordinal();
    return bits;
  }

  /** 埋め込みの直後に置く段数と、幹の各層の後にも置くかを決める。 */
  public record Stages(int atEntry, boolean afterEachLayer) {
    public int total(int depth) {
      return atEntry + (afterEachLayer ? depth : 0);
    }
  }

  public static final Stages STAGES = new Stages(2, true);

  /** 牌の近傍の組。ordinal は所属ビットの位置で、混ぜる重みが組を読む順でもある。 */
  public enum Group {
    SELF,
    LEFT_ONE,
    RIGHT_ONE,
    LEFT_TWO,
    RIGHT_TWO,
    OTHER_SUITS_SAME_RANK,
    WHOLE_SUIT,
    HONOR_FAMILY,
    ALL,
    LEFT_THREE,
    RIGHT_THREE;

    private int bit() {
      return 1 << ordinal();
    }
  }

  /** 盤の段が和を取る近傍の組の数（{@link Group} の全て）。 */
  public static final int GROUPS = Group.values().length;

  /** 全ての組の所属ビットを、問い・キーの順に並べる。 */
  public static int[] memberships(TileTokens tokens) {
    int tiles = tokens.count();
    int[] result = new int[tiles * tiles];
    for (int query = 0; query < tiles; query++) {
      int q = tokens.kind(query);
      var suit = Tiles.Group.of(q);
      for (int key = 0; key < tiles; key++) {
        int k = tokens.kind(key);
        var other = Tiles.Group.of(k);
        int bits = Group.ALL.bit();
        if (q == k) bits |= Group.SELF.bit();
        if (suit == other) {
          if (suit.suited()) {
            bits |= Group.WHOLE_SUIT.bit();
            bits |=
                switch (k - q) {
                  case -3 -> Group.LEFT_THREE.bit();
                  case -2 -> Group.LEFT_TWO.bit();
                  case -1 -> Group.LEFT_ONE.bit();
                  case 1 -> Group.RIGHT_ONE.bit();
                  case 2 -> Group.RIGHT_TWO.bit();
                  case 3 -> Group.RIGHT_THREE.bit();
                  default -> 0;
                };
          } else {
            bits |= Group.HONOR_FAMILY.bit();
          }
        } else if (suit.suited() && other.suited() && Tiles.number(q) == Tiles.number(k)) {
          bits |= Group.OTHER_SUITS_SAME_RANK.bit();
        }
        result[query * tiles + key] = bits;
      }
    }
    return result;
  }

  public enum Weight {
    NORM("norm"),
    DOWN("down"),
    MIX("mix"),
    UP("up");
    public final String parameter;

    Weight(String parameter) {
      this.parameter = parameter;
    }

    /** 行優先の重みの次元を返す。 */
    public long[] dimensions(int hidden, int stage, Variant variant) {
      return switch (this) {
        case NORM -> new long[] {hidden};
        case DOWN ->
            new long[] {CHANNELS - (stage < STAGES.atEntry() ? rawChannels(variant) : 0), hidden};
        case MIX -> new long[] {CHANNELS, GROUPS * CHANNELS};
        case UP -> new long[] {hidden, CHANNELS};
      };
    }
  }

  private BoardLayout() {}
}
