package com.epsilon.prism.input;

import com.epsilon.agent.facts.SeatFacts;
import com.epsilon.agent.facts.TileCounts;
import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.MeldSets;
import com.epsilon.mahjong.score.MeldYaku;
import com.epsilon.mahjong.tile.Tiles;
import java.util.Arrays;
import java.util.Objects;

/**
 * 席ごとの公開の事実のうち、PRISM の入力だけが使うもの（副露の色・公開の役牌の翻・副露のドラ・断么・対々・流し満貫・まだ作れる役）。順位・槓の
 * 数・門前と今の面子は {@link SeatFacts} から読む。役の判定は、席の面子をまとめた {@link MeldSets} に尋ねる。判断ごとに 1 回読み込み、
 * そのときメモリを確保しない。席は観測者から見た相対席。
 *
 * <p>まだ作れる役は面子だけで決まるので、席の面子が前に作ったときと同じ（数と面子の番号が同じ）なら作り直さない。
 *
 * <p>副露の色は物理の色で持ち、書くときに正規化した色に置き換える。{@link #openSuit} の値は、副露がないか色が混ざれば {@link #MIXED}、
 * 字牌だけなら {@link #HONORS}、1 つの色と字牌だけならその物理の色の番号。
 */
public final class PublicSeatFacts {

  /** 副露がないか、2 つ以上の色が混ざっている。 */
  public static final int MIXED = -1;

  /** 副露が字牌だけ。 */
  public static final int HONORS = Tiles.NUMBER_SUITS;

  private final MeldSets sets;
  private final int[] yakuhaiHan;
  private final int[] openSuit;
  private final int[] openDora;
  private final boolean[] tanyao;
  private final boolean[] triplets;
  private int nagashiSeats;

  /** 席ごとのまだ作れる役の集合（ordinal のビット）。 */
  private final long[] possible;

  /** {@link #possible} を作ったときの、席ごとの面子の番号と数。まだ作れる役を求めないなら null。 */
  private final int[][] possibleMelds;

  private final int[] possibleMeldCounts;

  /**
   * 席の数だけの配列を確保して作る。
   *
   * @param variant ルール（席の数と、使う牌の種類を決める）
   * @param possibleYaku まだ作れる役を求めるなら true
   */
  public PublicSeatFacts(Variant variant, boolean possibleYaku) {
    int seats = variant.seats();
    sets = new MeldSets(variant);
    yakuhaiHan = new int[seats];
    openSuit = new int[seats];
    openDora = new int[seats];
    tanyao = new boolean[seats];
    triplets = new boolean[seats];
    possible = new long[seats];
    Arrays.fill(possible, sets.possible());
    possibleMelds = possibleYaku ? new int[seats][Variant.MAX_MELDS] : null;
    possibleMeldCounts = possibleYaku ? new int[seats] : null;
  }

  /**
   * 判断の記録から、席ごとの事実を読み込む。前の判断の値は上書きする。
   *
   * @param o 判断の記録
   * @param events 判断の記録にある、公開されたイベント
   * @param seats 席ごとの公開情報（今の面子を読む）
   * @param tiles 種類ごとの枚数（ドラの重みを読む）
   */
  public void load(Observation o, EventTable events, SeatFacts seats, TileCounts tiles) {
    int roundWind = o.roundWindTile();
    for (int seat = 0; seat < openSuit.length; seat++) {
      loadMelds(seat, seats, tiles, seatWindTile(o, seat), roundWind);
    }
    nagashiSeats = events.nagashiSeats();
  }

  private void loadMelds(int seat, SeatFacts seats, TileCounts tiles, int seatWind, int roundWind) {
    int melds = seats.meldCount(seat);
    int suits = 0;
    int dora = 0;
    boolean honors = false;
    boolean changed = possibleMelds != null && melds != possibleMeldCounts[seat];
    sets.clear();
    for (int index = 0; index < melds; index++) {
      Meld meld = seats.meld(seat, index);
      sets.add(meld);
      if (possibleMelds != null) {
        changed |= possibleMelds[seat][index] != meld.id();
        possibleMelds[seat][index] = meld.id();
      }
      int base = meld.base();
      Tiles.Group group = Tiles.Group.of(base);
      if (group.suited()) {
        suits |= 1 << group.ordinal();
      } else {
        honors = true;
      }
      for (int tile = 0, size = meld.size(); tile < size; tile++) {
        dora += tiles.dora(meld.tile(tile));
      }
      dora += meld.red() ? 1 : 0;
    }
    yakuhaiHan[seat] = sets.yakuhaiHan(seatWind, roundWind);
    openDora[seat] = dora;
    tanyao[seat] = melds > 0 && sets.possible(MeldYaku.TANYAO);
    triplets[seat] = melds > 0 && sets.possible(MeldYaku.TOITOI);
    if (changed) {
      possible[seat] = sets.possible();
      possibleMeldCounts[seat] = melds;
    }
    if (melds == 0 || Integer.bitCount(suits) > 1) {
      openSuit[seat] = MIXED;
    } else {
      openSuit[seat] = suits == 0 && honors ? HONORS : Integer.numberOfTrailingZeros(suits);
    }
  }

  /** 相対席の自風の種類（親が東）。 */
  public static int seatWindTile(Observation o, int seat) {
    return Tiles.TON + Math.floorMod(seat - o.dealer(), o.variant().seats());
  }

  /** 公開の役牌の刻子・槓子の翻の和。 */
  public int yakuhaiHan(int seat) {
    return yakuhaiHan[seat];
  }

  /** 副露の色（{@link #MIXED}、{@link #HONORS}、または物理の色の番号）。 */
  public int openSuit(int seat) {
    return openSuit[seat];
  }

  /** 副露のドラ（表ドラと赤）。 */
  public int openDora(int seat) {
    return openDora[seat];
  }

  /** 副露があり、どれも断么と両立する。 */
  public boolean tanyao(int seat) {
    return tanyao[seat];
  }

  /** 副露があり、全て刻子か槓子。 */
  public boolean triplets(int seat) {
    return triplets[seat];
  }

  /**
   * 公開した面子から見て、役がまだ作れるかを返す。まだ作れる役を求める形で作ったときだけ使う。
   *
   * @param seat 相対席
   * @param yaku 役
   * @return まだ作れるなら true
   */
  public boolean possible(int seat, MeldYaku yaku) {
    return (possible[seat] >>> yaku.ordinal() & 1) != 0;
  }

  /** 流し満貫の形が残っている（打牌が全て么九牌で、鳴かれていない）。 */
  public boolean nagashi(int seat) {
    return (nagashiSeats & (1 << Objects.checkIndex(seat, openSuit.length))) != 0;
  }
}
