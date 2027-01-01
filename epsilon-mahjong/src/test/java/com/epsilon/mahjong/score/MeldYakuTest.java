package com.epsilon.mahjong.score;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.action.Meld.AkaSource;
import com.epsilon.mahjong.action.Meld.RelativeSource;
import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.rules.Vocabulary;
import com.epsilon.mahjong.score.WinContext.Source;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.mahjong.util.AllocationProbe;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/**
 * 役牌の翻と、公開した面子から見てまだ作れる役（{@link MeldYaku}）を、和了の採点（{@link HandScorer}）で確かめる。まだ作れる役は、面子の組ごとに
 * 残りの面子と雀頭を全て並べて採点した結果と比べる。
 */
public class MeldYakuTest {
  private static final Logger log = LoggerFactory.getLogger(MeldYakuTest.class);

  /** 役牌の役の集合。 */
  private static final long YAKUHAI =
      ScoringYaku.YAKUHAI_HAKU.bit()
          | ScoringYaku.YAKUHAI_HATSU.bit()
          | ScoringYaku.YAKUHAI_CHUN.bit()
          | ScoringYaku.YAKUHAI_SEAT.bit()
          | ScoringYaku.YAKUHAI_ROUND.bit();

  private static final AkaSource NONE = AkaSource.NONE;

  /** 面子の数ごとの、乱数で作る面子の組の数（面子 1 つの組は残りの手が多いので少なくする）。 */
  private static final int[] SAMPLES = {0, 24, 400, 1_500, 5_000};

  @DataProvider
  public Object[][] variants() {
    return new Object[][] {{Variant.TENHOU_4P}, {Variant.TENHOU_3P}};
  }

  /**
   * 役牌の翻は、三元牌が 1、自風と場風が 1 ずつで連風牌が 2、ほかは 0（三人打ちの北を含む）。その牌の暗刻を持つ和了の、役牌の役の翻と同じになる。
   */
  @Test(dataProvider = "variants")
  public void yakuhaiHanFollowsTheScoringOfATriplet(Variant variant) {
    HandScorer scorer = new HandScorer();
    WinScore score = new WinScore();
    WinContext context = new WinContext(variant);
    int[] rest = {Tiles.P1, Tiles.P2, Tiles.P3, Tiles.P4, Tiles.P5, Tiles.P6};
    int[] restSou = {Tiles.S7, Tiles.S8, Tiles.S9, Tiles.S2};
    int lastRoundWind = variant.roundWind(variant.finalRound());
    int doubles = 0;
    for (int seatWind = Tiles.TON; seatWind < Tiles.TON + variant.seats(); seatWind++) {
      for (int roundWind = Tiles.TON; roundWind <= lastRoundWind; roundWind++) {
        for (int kind = 0; kind < Tiles.KINDS; kind++) {
          if (!Tiles.contains(variant.tiles().kinds(), kind)) {
            continue;
          }
          Tiles.Group group = Tiles.Group.of(kind);
          int expected =
              switch (group) {
                case DRAGON -> 1;
                case WIND -> (kind == seatWind ? 1 : 0) + (kind == roundWind ? 1 : 0);
                default -> 0;
              };
          String where = variant + " kind " + kind + " seat " + seatWind + " round " + roundWind;
          assertEquals(SetYaku.yakuhaiHan(kind, seatWind, roundWind), expected, where);
          doubles += expected == 2 ? 1 : 0;
          if (group.suited()) {
            continue;
          }
          context.clear();
          context.setWinds(seatWind, roundWind);
          context.setRiichi(RiichiState.RIICHI, false);
          for (int copy = 0; copy < 3; copy++) {
            context.hand().add(kind);
          }
          for (int tile : rest) {
            context.hand().add(tile);
          }
          for (int tile : restSou) {
            context.hand().add(tile);
          }
          context.setWin(Tiles.S2, Source.RON);
          assertTrue(scorer.score(context, score), where);
          assertEquals(SetYaku.han(score.yaku() & YAKUHAI, false), expected, where);
        }
      }
    }
    assertEquals(doubles, lastRoundWind - Tiles.TON + 1, variant + " double winds");
    if (variant.seats() == 3) {
      for (int wind = Tiles.TON; wind < Tiles.TON + 3; wind++) {
        assertEquals(SetYaku.yakuhaiHan(Tiles.PEI, wind, wind), 0, "north in " + variant);
      }
    }
  }

  /** 面子が無ければ、どの役も作れる。 */
  @Test(dataProvider = "variants")
  public void everyYakuIsPossibleWithoutMelds(Variant variant) {
    MeldSets sets = new MeldSets(variant);
    for (MeldYaku yaku : MeldYaku.values()) {
      assertTrue(sets.possible(yaku), variant + " " + yaku);
    }
    assertEquals(sets.possible(), (1L << MeldYaku.values().length) - 1);
  }

  /** 対々和は、チーの無いルールの語彙に入らない。 */
  @Test
  public void toitoiIsOutOfTheVocabularyWithoutChi() {
    for (Variant variant : Variant.values()) {
      assertEquals(
          Vocabulary.of(MeldYaku.class, variant).contains(MeldYaku.TOITOI),
          variant.has(RuleFlag.CHI),
          variant.toString());
    }
  }

  /**
   * 公開した面子の組ごとに、残りの面子と雀頭を全て並べて採点し、その役が出る並べ方があるかを判定と比べる。組は、乱数で作るもの（1 色・同じ数・么九に
   * 寄せたものを含む）と、牌が尽きる境目を手で選んだもの。役のある並べ方が全て役満になる組（槓子 4 つ・三元牌の刻子 3 つ・風牌の刻子 4 つ）は、
   * ほかの役が採点に出ないので除く。
   */
  @Test(dataProvider = "variants", timeOut = 900_000)
  public void possibleYakuMatchEveryCompletion(Variant variant) {
    Completions completions = new Completions(variant);
    MeldSets sets = new MeldSets(variant);
    Vocabulary<MeldYaku> vocabulary = Vocabulary.of(MeldYaku.class, variant);
    int[][] outcomes = new int[MeldYaku.values().length][2];
    int[] byCount = new int[Variant.MAX_MELDS + 1];
    int checked = 0;
    int yakumanOnly = 0;
    long start = System.nanoTime();
    for (Meld[] combo : combos(variant)) {
      long expected = completions.possible(combo);
      if (expected < 0) {
        assertTrue(forcesYakuman(combo), variant + " yakuman only " + Arrays.toString(combo));
        yakumanOnly++;
        continue;
      }
      sets.clear();
      for (Meld meld : combo) {
        sets.add(meld);
      }
      for (MeldYaku yaku : MeldYaku.values()) {
        boolean possible = (expected >>> yaku.ordinal() & 1) != 0;
        assertEquals(
            sets.possible(yaku), possible, variant + " " + yaku + " " + Arrays.toString(combo));
        outcomes[yaku.ordinal()][possible ? 1 : 0]++;
      }
      assertEquals(sets.possible(), expected, variant + " " + Arrays.toString(combo));
      byCount[combo.length]++;
      checked++;
    }
    StringBuilder line = new StringBuilder();
    for (MeldYaku yaku : MeldYaku.values()) {
      line.append(' ').append(yaku).append('=').append(outcomes[yaku.ordinal()][1]);
      line.append('/').append(outcomes[yaku.ordinal()][0]);
    }
    log.info(
        String.format(
            Locale.ROOT,
            "MeldYaku %s combos=%d byMelds=%s yakumanOnly=%d completions=%d seconds=%.1f"
                + " possible/impossible:%s",
            variant,
            checked,
            Arrays.toString(byCount),
            yakumanOnly,
            completions.scored,
            (System.nanoTime() - start) / 1e9,
            line));
    for (MeldYaku yaku : vocabulary.constants()) {
      assertTrue(outcomes[yaku.ordinal()][0] > 0, variant + " impossible " + yaku);
      assertTrue(outcomes[yaku.ordinal()][1] > 0, variant + " possible " + yaku);
    }
  }

  /** どの並べ方も役満になる面子の組（槓子 4 つ・三元牌の刻子 3 つ・風牌の刻子 4 つ）なら true。 */
  private static boolean forcesYakuman(Meld[] combo) {
    int kans = 0;
    int dragons = 0;
    int winds = 0;
    for (Meld meld : combo) {
      kans += meld.type().kan() ? 1 : 0;
      if (meld.type() != Meld.Type.CHI) {
        dragons += Tiles.Group.of(meld.base()) == Tiles.Group.DRAGON ? 1 : 0;
        winds += Tiles.Group.of(meld.base()) == Tiles.Group.WIND ? 1 : 0;
      }
    }
    return kans == Variant.MAX_MELDS || dragons == 3 || winds == Variant.MAX_MELDS;
  }

  /** 判定は、面子を入れ直して何度呼んでもメモリを確保しない。 */
  @Test(dataProvider = "variants")
  public void judgingAllocatesNothingOnceWarm(Variant variant) {
    List<Meld[]> combos = combos(variant).subList(0, 64);
    MeldSets sets = new MeldSets(variant);
    AllocationProbe.assertNoAllocation(
        20_000,
        100_000,
        rounds -> {
          long checksum = 0;
          for (int round = 0; round < rounds; round++) {
            sets.clear();
            for (Meld meld : combos.get(round & 63)) {
              sets.add(meld);
            }
            checksum += sets.possible() + sets.yakuhaiHan(Tiles.NAN, Tiles.TON);
          }
          return checksum;
        });
  }

  /** 面子の組の一覧（手で選んだ境目と、乱数で作る組）。 */
  private static List<Meld[]> combos(Variant variant) {
    List<Meld[]> combos = new ArrayList<>(edges(variant));
    List<Meld> pool = pool(variant);
    Random random = new Random(20261205L + variant.ordinal());
    for (int melds = 1; melds <= Variant.MAX_MELDS; melds++) {
      for (int made = 0; made < SAMPLES[melds]; ) {
        Meld[] combo = draw(random, pool, melds);
        if (combo != null) {
          combos.add(combo);
          made++;
        }
      }
    }
    return combos;
  }

  /** そのルールで作れる面子（チー・ポン・大明槓・暗槓）。 */
  private static List<Meld> pool(Variant variant) {
    List<Meld> pool = new ArrayList<>();
    long kinds = variant.meldableKinds();
    for (int kind = 0; kind < Tiles.KINDS; kind++) {
      if (!Tiles.contains(kinds, kind)) {
        continue;
      }
      if (variant.has(RuleFlag.CHI)
          && Tiles.contains(SetYaku.RUN_STARTS, kind)
          && Tiles.contains(kinds, kind + 1)
          && Tiles.contains(kinds, kind + 2)) {
        pool.add(Meld.chi(kind, kind, AkaSource.NONE));
      }
      pool.add(Meld.pon(kind, RelativeSource.KAMICHA, AkaSource.NONE));
      pool.add(daiminkan(variant, kind));
      pool.add(ankan(variant, kind));
    }
    return pool;
  }

  /** 大明槓。赤のある 5 では、4 枚に赤を含む。 */
  private static Meld daiminkan(Variant variant, int kind) {
    boolean red = Tiles.contains(variant.tiles().redKinds(), kind);
    return Meld.daiminkan(
        kind, RelativeSource.KAMICHA, red ? AkaSource.CONSUMED_HAND_TILE : AkaSource.NONE);
  }

  /** 暗槓。赤のある 5 では、4 枚に赤を含む。 */
  private static Meld ankan(Variant variant, int kind) {
    return Meld.ankan(kind, Tiles.contains(variant.tiles().redKinds(), kind));
  }

  /**
   * 乱数で面子の組を作る。3 回に 1 回ずつ、全ての面子を 1 つの色と字牌から、同じ数（と么九牌）から、ルールの全ての面子から選ぶ。同じ種類が 5 枚以上に
   * なる組は null。
   */
  private static Meld[] draw(Random random, List<Meld> pool, int melds) {
    int mode = random.nextInt(3);
    int suit = random.nextInt(Tiles.NUMBER_SUITS);
    int number = random.nextInt(Tiles.SUIT_SIZE);
    List<Meld> from = new ArrayList<>();
    for (Meld meld : pool) {
      Tiles.Group group = Tiles.Group.of(meld.base());
      boolean keep =
          switch (mode) {
            case 0 -> !group.suited() || group.ordinal() == suit;
            case 1 ->
                (group.suited() && Tiles.number(meld.base()) % 3 == number % 3)
                    || (meld.kinds() & Tiles.TERMINALS_AND_HONORS) != 0;
            default -> true;
          };
      if (keep) {
        from.add(meld);
      }
    }
    Meld[] combo = new Meld[melds];
    int[] copies = new int[Tiles.KINDS];
    for (int i = 0; i < melds; i++) {
      combo[i] = from.get(random.nextInt(from.size()));
      if (!Completions.take(copies, combo[i])) {
        return null;
      }
    }
    return combo;
  }

  /** 牌が尽きる境目と、役満しか出ない組を、手で選んだもの。 */
  private static List<Meld[]> edges(Variant variant) {
    List<Meld[]> edges = new ArrayList<>();
    if (variant.has(RuleFlag.CHI)) {
      edges.add(melds(chi(Tiles.P1), daiminkan(variant, Tiles.P5)));
      edges.add(melds(chi(Tiles.P1), Meld.pon(Tiles.P5, RelativeSource.KAMICHA, NONE)));
      edges.add(melds(chi(Tiles.P1), chi(Tiles.P4), ankan(variant, Tiles.P8)));
      edges.add(
          melds(chi(Tiles.P1), chi(Tiles.P4), Meld.pon(Tiles.P8, RelativeSource.KAMICHA, NONE)));
      edges.add(melds(chi(Tiles.M1), chi(Tiles.P1), ankan(variant, Tiles.S2)));
      edges.add(
          melds(chi(Tiles.M1), chi(Tiles.P1), Meld.pon(Tiles.S2, RelativeSource.KAMICHA, NONE)));
      edges.add(
          melds(chi(Tiles.M7), chi(Tiles.M7), Meld.pon(Tiles.TON, RelativeSource.KAMICHA, NONE)));
      edges.add(melds(chi(Tiles.P1), chi(Tiles.P4), chi(Tiles.P7), chi(Tiles.P7)));
      edges.add(melds(chi(Tiles.M2)));
      edges.add(
          melds(
              ankan(variant, Tiles.M1),
              ankan(variant, Tiles.M9),
              ankan(variant, Tiles.P1),
              ankan(variant, Tiles.P9)));
      edges.add(
          melds(ankan(variant, Tiles.M1), ankan(variant, Tiles.M9), ankan(variant, Tiles.P1)));
    }
    edges.add(melds(ankan(variant, Tiles.P1), ankan(variant, Tiles.P9), ankan(variant, Tiles.S1)));
    edges.add(
        melds(
            ankan(variant, Tiles.P1),
            ankan(variant, Tiles.P9),
            ankan(variant, Tiles.S1),
            ankan(variant, Tiles.S9)));
    edges.add(
        melds(
            Meld.pon(Tiles.M1, RelativeSource.KAMICHA, NONE),
            Meld.pon(Tiles.P1, RelativeSource.KAMICHA, NONE)));
    edges.add(
        melds(
            Meld.pon(Tiles.M1, RelativeSource.KAMICHA, NONE),
            Meld.pon(Tiles.M9, RelativeSource.KAMICHA, NONE)));
    edges.add(
        melds(Meld.pon(Tiles.P5, RelativeSource.KAMICHA, NONE), daiminkan(variant, Tiles.P4)));
    edges.add(melds(ankan(variant, Tiles.S5)));
    edges.add(
        melds(
            Meld.pon(Tiles.HAKU, RelativeSource.KAMICHA, NONE),
            Meld.pon(Tiles.HATSU, RelativeSource.KAMICHA, NONE),
            Meld.pon(Tiles.CHUN, RelativeSource.KAMICHA, NONE)));
    return edges;
  }

  private static Meld chi(int base) {
    return Meld.chi(base, base, NONE);
  }

  private static Meld[] melds(Meld... melds) {
    return melds;
  }

  /** 公開した面子に、残りの面子と雀頭を全て並べて採点する。 */
  private static final class Completions {
    private final Variant variant;
    private final HandScorer scorer = new HandScorer();
    private final WinScore score = new WinScore();
    private final WinContext context;

    /** 並べる面子（順子は先頭の種類、刻子は種類 + {@link Tiles#KINDS}）。 */
    private final int[] options;

    private final int[] copies = new int[Tiles.KINDS];
    private final int[] chosen = new int[Variant.MAX_MELDS];
    private Meld[] melds;
    private long found;
    private boolean regular;
    private boolean yakuman;
    private long scored;

    Completions(Variant variant) {
      this.variant = variant;
      context = new WinContext(variant);
      long kinds = variant.tiles().kinds();
      List<Integer> sets = new ArrayList<>();
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        if (Tiles.contains(SetYaku.RUN_STARTS, kind)
            && Tiles.contains(kinds, kind)
            && Tiles.contains(kinds, kind + 1)
            && Tiles.contains(kinds, kind + 2)) {
          sets.add(kind);
        }
      }
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        if (Tiles.contains(kinds, kind)) {
          sets.add(Tiles.KINDS + kind);
        }
      }
      options = sets.stream().mapToInt(Integer::intValue).toArray();
    }

    /** 面子の牌を数に足す。同じ種類が 5 枚以上になれば false。 */
    static boolean take(int[] copies, Meld meld) {
      boolean fits = true;
      for (int i = 0; i < meld.size(); i++) {
        fits &= ++copies[meld.tile(i)] <= Tiles.COPIES;
      }
      return fits;
    }

    /**
     * 役の出る並べ方があるまだ作れる役の集合を返す（k 番目のビットが ordinal k の役）。役のある並べ方が全て役満なら −1。
     */
    long possible(Meld[] melds) {
      this.melds = melds;
      Arrays.fill(copies, 0);
      for (Meld meld : melds) {
        assertTrue(take(copies, meld), Arrays.toString(melds));
      }
      found = 0;
      regular = false;
      yakuman = false;
      place(0, 0, Variant.MAX_MELDS - melds.length);
      return yakuman && !regular ? -1 : found;
    }

    private void place(int depth, int from, int sets) {
      if (found == (1L << MeldYaku.values().length) - 1) {
        return;
      }
      if (depth == sets) {
        for (int pair = 0; pair < Tiles.KINDS; pair++) {
          if (Tiles.contains(variant.tiles().kinds(), pair) && copies[pair] + 2 <= Tiles.COPIES) {
            score(sets, pair);
          }
        }
        return;
      }
      for (int option = from; option < options.length; option++) {
        if (add(options[option], 1)) {
          chosen[depth] = options[option];
          place(depth + 1, option, sets);
        }
        add(options[option], -1);
      }
    }

    /** 面子の牌を数に足す（引くときは −1）。足した後に 4 枚以内なら true。 */
    private boolean add(int set, int sign) {
      boolean fits = true;
      for (int i = 0; i < 3; i++) {
        int kind = set < Tiles.KINDS ? set + i : set - Tiles.KINDS;
        copies[kind] += sign;
        fits &= copies[kind] <= Tiles.COPIES;
      }
      return fits;
    }

    /**
     * 並べ方を採点する。和了牌は、手の中の最後の面子の最小の牌（双碰なら、ロンで刻子は明刻になる）か、面子が全て公開なら雀頭で、ロンにする。
     */
    private void score(int sets, int pair) {
      context.clear();
      context.setWinds(Tiles.NAN, Tiles.TON);
      for (Meld meld : melds) {
        context.hand().addMeld();
        context.addMeld(meld);
      }
      for (int depth = 0; depth < sets; depth++) {
        int set = chosen[depth];
        for (int i = 0; i < 3; i++) {
          context.hand().add(set < Tiles.KINDS ? set + i : set - Tiles.KINDS);
        }
      }
      context.hand().add(pair);
      context.hand().add(pair);
      int last = sets == 0 ? pair : chosen[sets - 1] % Tiles.KINDS;
      context.setWin(last, Source.RON);
      scored++;
      if (!scorer.score(context, score)) {
        return;
      }
      if (score.yakuman() > 0) {
        yakuman = true;
        return;
      }
      regular = true;
      for (MeldYaku yaku : MeldYaku.values()) {
        if ((score.yaku() & yaku.yaku()) != 0) {
          found |= 1L << yaku.ordinal();
        }
      }
    }
  }
}
