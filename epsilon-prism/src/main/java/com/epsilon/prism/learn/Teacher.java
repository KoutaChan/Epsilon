package com.epsilon.prism.learn;

import com.epsilon.agent.observe.Observation;
import com.epsilon.prism.core.AgariOrder;
import com.epsilon.prism.core.DecisionClass;
import com.epsilon.prism.luck.LedgerCorrection;
import com.epsilon.prism.luck.LedgerOutcome;
import com.epsilon.prism.luck.LuckSettlement;
import com.epsilon.prism.rows.Row;
import java.io.IOException;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.Executors;
import java.util.function.IntFunction;

/**
 * 生徒に渡す教師の作り方。運の精算の補正があれば、行の教師の値を Ỹ = Y − β_c·L にする（{@link LedgerCorrection#values}）。
 * アンカーがあれば、その後で測った手の値を (1 − w)·Ỹ + w·s_アンカー にする（{@link #anchored}）。系譜では、アンカーは学習する
 * ネットワークを凍結した θ_t で、w = 1 − K′、補助のヘッドの項のゲインは K′ にする。refit（replay）は {@link #RAW} を使う。
 *
 * <p>アンカーの s は、学習の前に全ての行の分を計算してホストに置く（{@link AnchorScores}）。符号化のスレッドが行のストアの番号で引いて
 * 混ぜるので、学習のレーンはアンカーを持たない。
 *
 * <p>残りの手を確率で測ったラベル行（{@link Row#thinned}）では、候補の全ての手に教師を入れる（{@link #reweighted}）。確率で測った手は
 * 打った手との差を確率で割り戻し、測らなかった手には打った手の差を入れるので、損失の勾配の期待値は全ての手を測った行と同じになる。
 * 割り戻しはアンカーの s を基準にするので、アンカーの無い教師では測った手だけに教師を入れる。
 *
 * <p>蒸留（{@link #distill}）では、固定のネットワークの s をアンカーにして、全ての行で、同値な打牌の組ごとに代表の手の全てに教師を入れる
 * （{@link Unmeasured#ANCHOR}）。行ごとに、その行のコホートの補正とアンカーの重みを使う（{@link Cohort}）。
 *
 * @param correction 運の精算の補正（null なら生の Y を使う）
 * @param anchor 学習に使う全ての行のアンカーの s（null ならアンカーなし）
 * @param anchorWeight アンカーの重み w（[0, 1)。アンカーがなければ 0）
 * @param gain 補助のヘッドの項に掛けるゲイン K′（(0, 1]）
 * @param cohorts 行のストアの番号から、その行のコホートの補正とアンカーの重みを返す（null なら全ての行に {@code correction} と
 *     {@code anchorWeight} を使う。null を返した行も同じ）
 * @param agariOrder 証明できる和了の順序を教師に反映するか（null は {@link AgariOrder.Mode#LEGACY}）
 * @param unmeasured 測らなかった手の教師（null は {@link Unmeasured#NONE}）
 */
public record Teacher(
    LedgerCorrection correction,
    AnchorScores anchor,
    double anchorWeight,
    float gain,
    IntFunction<Cohort> cohorts,
    AgariOrder.Mode agariOrder,
    Unmeasured unmeasured) {

  /** 測らなかった手の教師。 */
  public enum Unmeasured {
    /** 入れない（NaN のまま）。残りの手を確率で測った行だけは、アンカーがあれば割り戻して全ての手に入れる（{@link #reweighted}）。 */
    NONE,
    /**
     * 全ての行で、同値な打牌の組ごとに代表の手 1 つに入れる。測った手は全て必ず測る手として {@link #reweighted} に渡すので、測った手は
     * (1 − w)·Ỹ + w·s（{@link #anchored} と同じ式）、測らなかった手は s − K′·(s_p − Ỹ_p)（p は打った手）になる。損失は行の中の差で
     * 効くので、測らなかった手どうしの差はアンカーの差のまま、測った手どうしの差は全ての手を測った教師のままになる。アンカーと O が要る。
     */
    ANCHOR
  }

  /**
   * コホートの教師の値。
   *
   * @param correction 運の精算の補正（null なら生の Y を使う）
   * @param anchorWeight アンカーの重み w（[0, 1)）
   */
  public record Cohort(LedgerCorrection correction, double anchorWeight) {

    /**
     * 値を確かめる。
     *
     * @throws IllegalArgumentException アンカーの重みが範囲の外のとき
     */
    public Cohort {
      if (!(anchorWeight >= 0 && anchorWeight < 1)) {
        throw new IllegalArgumentException("anchor weight must be in [0, 1): " + anchorWeight);
      }
    }
  }

  /**
   * 行ごとの補正と和了の順序を決めた教師を作る。
   *
   * @param correction 運の精算の補正（null なら生の Y を使う）
   * @param anchor 学習に使う全ての行のアンカーの s（null ならアンカーなし）
   * @param anchorWeight アンカーの重み w（[0, 1)。アンカーがなければ 0）
   * @param gain 補助のヘッドの項に掛けるゲイン K′（(0, 1]）
   * @param cohorts 行ごとのコホートの補正とアンカーの重み
   * @param agariOrder 証明できる和了の順序を教師に反映するか
   */
  public Teacher(
      LedgerCorrection correction,
      AnchorScores anchor,
      double anchorWeight,
      float gain,
      IntFunction<Cohort> cohorts,
      AgariOrder.Mode agariOrder) {
    this(correction, anchor, anchorWeight, gain, cohorts, agariOrder, Unmeasured.NONE);
  }

  /**
   * 全ての行に同じ補正を使う教師を作る。和了の順序制約は掛けない。
   *
   * @param correction 運の精算の補正（null なら生の Y を使う）
   * @param anchor 学習に使う全ての行のアンカーの s（null ならアンカーなし）
   * @param anchorWeight アンカーの重み w（[0, 1)。アンカーがなければ 0）
   * @param gain 補助のヘッドの項に掛けるゲイン K′（(0, 1]）
   */
  public Teacher(
      LedgerCorrection correction, AnchorScores anchor, double anchorWeight, float gain) {
    this(correction, anchor, anchorWeight, gain, null, AgariOrder.Mode.LEGACY);
  }

  /** 生の Y を使い、アンカーなし、ゲイン 1 の教師（replay の学習に使う）。 */
  public static final Teacher RAW = new Teacher(null, null, 0, 1f);

  /** {@link #reweighted} で、値のある手を全て必ず測る手にするビット列。 */
  private static final int EVERY_MEASURED = -1;

  /**
   * 固定のネットワークの s をアンカーにして、全ての行の全ての手を教える教師（{@link Unmeasured#ANCHOR}）を作る。行ごとに、その行の
   * コホートの補正とアンカーの重みを使う。生徒の学ぶ信号はアンカーの s そのものなので、補助のヘッドの項のゲインは 1。
   *
   * @param anchor 学習に使う全ての行の、固定のネットワークの s
   * @param cohorts 行のストアの番号から、その行のコホートの補正とアンカーの重みを返す
   * @param agariOrder 証明できる和了の順序を教師に反映するか
   * @return 教師
   */
  public static Teacher distill(
      AnchorScores anchor, IntFunction<Cohort> cohorts, AgariOrder.Mode agariOrder) {
    Objects.requireNonNull(cohorts, "cohorts");
    return new Teacher(null, anchor, 0, 1f, cohorts, agariOrder, Unmeasured.ANCHOR);
  }

  /**
   * 値の組み合わせを確かめる。
   *
   * @throws IllegalArgumentException アンカーの重みかゲインが範囲の外のとき、またはアンカーの s がないのにアンカーの重みが正のときか
   *     測らなかった手にアンカーの s を入れるとき
   */
  public Teacher {
    if (!(anchorWeight >= 0 && anchorWeight < 1)) {
      throw new IllegalArgumentException("anchor weight must be in [0, 1): " + anchorWeight);
    }
    if (anchorWeight > 0 && anchor == null) {
      throw new IllegalArgumentException("an anchor weight needs anchor scores");
    }
    if (!(gain > 0 && gain <= 1)) {
      throw new IllegalArgumentException("gain must be in (0, 1]: " + gain);
    }
    if (agariOrder == null) {
      agariOrder = AgariOrder.Mode.LEGACY;
    }
    if (unmeasured == null) {
      unmeasured = Unmeasured.NONE;
    }
    if (unmeasured == Unmeasured.ANCHOR && anchor == null) {
      throw new IllegalArgumentException("teaching the unmeasured actions needs anchor scores");
    }
  }

  /** 和了の順序モードを変えた教師を返す。 */
  public Teacher withAgariOrder(AgariOrder.Mode mode) {
    return new Teacher(correction, anchor, anchorWeight, gain, cohorts, mode, unmeasured);
  }

  /**
   * 行の教師の値を返す。補正した値に、アンカーがあればアンカーの s を混ぜる。補正が無いときや、帳簿が無くて補正しない行では、値は行の
   * 配列そのものになる。そのときは行の配列を書き換えず、新しい配列に混ぜる。補正で新しく作った配列なら、その上に混ぜる。
   *
   * @param row 行
   * @param id 行のストアの番号（アンカーの s を引くのに使う）
   * @param o 行の O（同値な打牌の組を読む。残りの手を確率で測った行と {@link Unmeasured#ANCHOR} の教師の行で使い、ほかは null でよい）
   * @return 合法手ごとの教師（測らない手は NaN）
   * @throws IllegalArgumentException アンカーの s にこの行がないとき、または手の数が行と違うとき
   * @throws IllegalStateException {@link AgariOrder.Mode#CERTIFIED} で証明結果なしに呼ばれたとき
   */
  float[] values(Row row, int id, Observation o) {
    if (agariOrder == AgariOrder.Mode.CERTIFIED) {
      throw new IllegalStateException("Certified agari order requires a row certification");
    }
    float[] raw = row.values();
    Cohort cohort = cohorts == null ? null : cohorts.apply(id);
    double weight = cohort == null ? anchorWeight : cohort.anchorWeight();
    float[] values = corrected(row, cohort);
    if (row.thinned()) return thinned(row, id, o, values, weight);
    return mixed(row, id, o, raw, values, weight);
  }

  /** {@link #values(Row, int, Observation)} で、O を読まない行の教師を返す。 */
  float[] values(Row row, int id) {
    return values(row, id, (Observation) null);
  }

  /**
   * 行の教師の値を返す。{@link AgariOrder.Mode#CERTIFIED} で証明辺がある行は、終局和了の枝の値を帳簿補正なし（生のラベルそのまま、
   * C_win = 0）にし、アンカーを混ぜた後に証明辺に反していれば星型 DAG へ二乗距離射影を 1 回だけ掛ける。証明辺の無い行は従来と
   * ビット単位で同じ。
   *
   * @param row 行
   * @param id 行のストアの番号（アンカーの s を引くのに使う）
   * @param o 行の O（{@link #values(Row, int, Observation)} と同じ）
   * @param certification その行の和了の証明結果（null は証明辺なしと同じ）
   * @return 合法手ごとの教師（測らない手は NaN）
   * @throws IllegalArgumentException アンカーの s にこの行がないとき、手の数が行と違うとき、または証明辺のある行が残りの手を確率で
   *     測った行のとき
   */
  public float[] values(Row row, int id, Observation o, AgariOrder.Certification certification) {
    float[] raw = row.values();
    Cohort cohort = cohorts == null ? null : cohorts.apply(id);
    double weight = cohort == null ? anchorWeight : cohort.anchorWeight();
    float[] values = corrected(row, cohort);
    if (agariOrder == AgariOrder.Mode.LEGACY || certification == null || !certification.hasEdge()) {
      if (row.thinned()) return thinned(row, id, o, values, weight);
      return mixed(row, id, o, raw, values, weight);
    }
    if (row.thinned()) {
      throw new IllegalArgumentException("A row with a certified win measures every candidate");
    }
    int winAction = certification.action();
    if (!Float.isNaN(raw[winAction])
        && Float.floatToRawIntBits(values[winAction]) != Float.floatToRawIntBits(raw[winAction])) {
      if (values == raw) {
        values = raw.clone();
      }
      values[winAction] = raw[winAction];
    }
    values = mixed(row, id, o, raw, values, weight);
    if (AgariOrder.violates(values, winAction, certification.top())) {
      if (values == raw) {
        values = raw.clone();
      }
      AgariOrder.project(values, winAction, certification.top());
    }
    return values;
  }

  /** {@link #values(Row, int, Observation, AgariOrder.Certification)} で、O を読まない行の教師を返す。 */
  public float[] values(Row row, int id, AgariOrder.Certification certification) {
    return values(row, id, null, certification);
  }

  /** 行の Y に、コホートの補正（コホートが無ければ教師の補正）を掛けた値。補正しない行では行の配列そのもの。 */
  private float[] corrected(Row row, Cohort cohort) {
    LedgerCorrection selected = cohort == null ? correction : cohort.correction();
    return selected == null ? row.values() : selected.values(row);
  }

  /**
   * 残りの手を確率で測った行でない行の教師を返す。測った手にアンカーを混ぜ、{@link Unmeasured#ANCHOR} なら測らなかった手にも教師を
   * 入れる。
   *
   * @param raw 行の Y
   * @param values 補正した Y（補正しなければ {@code raw} そのもの）
   * @param weight 行のアンカーの重み
   * @throws IllegalStateException アンカーの重みが正なのにアンカーの s が無いとき
   */
  private float[] mixed(
      Row row, int id, Observation o, float[] raw, float[] values, double weight) {
    if (unmeasured == Unmeasured.ANCHOR) return everyAction(row, id, o, values, weight);
    if (weight == 0) return values;
    if (anchor == null) {
      throw new IllegalStateException("anchor weight " + weight + " needs anchor scores");
    }
    return anchored(
        values, anchor.scores(id), weight, values == raw ? new float[raw.length] : values);
  }

  /**
   * 残りの手を確率で測った行の教師を返す。アンカーの s があれば候補の全ての手に教師を入れ（{@link #reweighted}）、無ければ補正した値を
   * そのまま返す（測った手だけに教師が入る）。
   *
   * @param values 補正した Y
   * @param weight 行のアンカーの重み
   * @throws IllegalArgumentException アンカーの s があるのに行の O が無いとき
   */
  private float[] thinned(Row row, int id, Observation o, float[] values, double weight) {
    if (anchor == null) return values;
    if (o == null) {
      throw new IllegalArgumentException("A thinned row needs its observation");
    }
    return reweighted(
        values,
        anchor.scores(id),
        weight,
        row.played(),
        row.support(),
        row.propensity(),
        representatives(o, values.length));
  }

  /**
   * {@link Unmeasured#ANCHOR} の教師を返す。測った手を全て必ず測る手として {@link #reweighted} に渡す。
   *
   * @param values 補正した Y
   * @param weight 行のアンカーの重み
   * @throws IllegalArgumentException 行の O が無いとき、または打った手に値が無いとき
   */
  private float[] everyAction(Row row, int id, Observation o, float[] values, double weight) {
    if (o == null) {
      throw new IllegalArgumentException("A row taught on every action needs its observation");
    }
    return reweighted(
        values,
        anchor.scores(id),
        weight,
        row.played(),
        EVERY_MEASURED,
        1,
        representatives(o, values.length));
  }

  /** 合法手ごとの、同値な打牌の組の代表の位置。 */
  private static int[] representatives(Observation o, int actions) {
    int[] representatives = new int[actions];
    for (int a = 0; a < actions; a++) representatives[a] = o.representative(a);
    return representatives;
  }

  /** 学習に使う主経路の和了判断で、同じアンカーが選んだ対抗手との教師差を記録する。 */
  public static LedgerOutcome auditWins(
      LuckSettlement settlement,
      LedgerOutcome outcome,
      CohortStore store,
      int[] selected,
      AnchorScores anchor)
      throws IOException {
    if (outcome.calibration() == null
        && (outcome.roots() == null || outcome.roots().model() == null)) return outcome;
    int[] finals = winRows(store, selected);
    Row[] read;
    try (var readers = Executors.newFixedThreadPool(2)) {
      read = store.read(finals, readers, 2);
    }
    var scores = anchor == null ? null : Arrays.stream(finals).mapToObj(anchor::scores).toList();
    return settlement.gates(outcome, Arrays.asList(read), scores);
  }

  /** 選んだ行から、主経路の終盤の和了判断を取り出す。 */
  public static int[] winRows(CohortStore store, int[] selected) {
    return Arrays.stream(selected)
        .filter(
            id -> {
              var index = store.index(id);
              return index.source() == Row.Source.MAIN
                  && index.decisionClass() == DecisionClass.FINAL_END;
            })
        .toArray();
  }

  boolean anchored() {
    return anchorWeight > 0;
  }

  /**
   * アンカーを混ぜた目標を書く。測った手（値が NaN でない手）は (1 − w)·Y + w·s_アンカー にし、測らない手は NaN のままにする。
   * 行ごとの定数は損失に効かないので、中心化はしない。手ごとに Y を読んでから書くので、書く先は Y の配列でもよい。
   *
   * @param values 合法手ごとのラベル Y（測らない手は NaN）
   * @param anchor 合法手ごとのアンカーの s
   * @param weight アンカーの重み w
   * @param mixed 合法手ごとの教師を書く先（長さは手の数）
   * @return 書いた配列
   * @throws IllegalArgumentException アンカーの s の手の数が行と違うとき
   */
  static float[] anchored(float[] values, float[] anchor, double weight, float[] mixed) {
    if (anchor.length != values.length) {
      throw new IllegalArgumentException(
          "Anchor scored " + anchor.length + " actions for a row of " + values.length);
    }
    for (int a = 0; a < values.length; a++) {
      mixed[a] =
          Float.isNaN(values[a])
              ? Float.NaN
              : (float) ((1 - weight) * values[a] + weight * anchor[a]);
    }
    return mixed;
  }

  /**
   * 残りの手を確率で測った行の教師を、新しい配列に書いて返す。δ_a = s_a − Y_a、p を打った手、K′ = 1 − w として、
   *
   * <pre>
   * 必ず測る手          T_a = (1 − w)·Y_a + w·s_a           （{@link #anchored} と同じ式）
   * 確率 q で測った手    T_a = s_a − K′·[δ_p + (δ_a − δ_p)/q]
   * 測らなかった手      T_a = s_a − K′·δ_p
   * </pre>
   *
   * 測らなかった手は、同値な打牌の組ごとに代表の手 1 つに教師を入れ、組のほかの手は NaN のままにする。手を測るかは結果に依らない乱数で
   * 決まり、測る確率が q なので、(s_a − T_a) − (s_p − T_p) の期待値は、全ての手を測ったときの K′·(δ_a − δ_p) と同じになる。
   *
   * @param values 合法手ごとの Y（測らない手は NaN）
   * @param anchor 合法手ごとのアンカーの s
   * @param weight アンカーの重み w
   * @param played 打った手の位置
   * @param always 必ず測る手（合法手の位置ごとのビット）
   * @param rest 残りの手を測った確率 q
   * @param representatives 合法手ごとの、同値な打牌の組の代表の位置
   * @return 合法手ごとの教師
   * @throws IllegalArgumentException アンカーの s の手の数が行と違うとき、または打った手に値が無いとき
   */
  static float[] reweighted(
      float[] values,
      float[] anchor,
      double weight,
      int played,
      int always,
      double rest,
      int[] representatives) {
    if (anchor.length != values.length) {
      throw new IllegalArgumentException(
          "Anchor scored " + anchor.length + " actions for a row of " + values.length);
    }
    if (Float.isNaN(values[played])) {
      throw new IllegalArgumentException("The played action " + played + " has no value");
    }
    double gain = 1 - weight;
    double playedError = (double) anchor[played] - values[played];
    float[] mixed = new float[values.length];
    boolean[] measured = new boolean[values.length];
    for (int a = 0; a < values.length; a++) {
      if (Float.isNaN(values[a])) {
        mixed[a] = Float.NaN;
        continue;
      }
      measured[representatives[a]] = true;
      if ((always >>> a & 1) != 0) {
        mixed[a] = (float) ((1 - weight) * values[a] + weight * anchor[a]);
      } else {
        double error = (double) anchor[a] - values[a];
        mixed[a] = (float) (anchor[a] - gain * (playedError + (error - playedError) / rest));
      }
    }
    for (int a = 0; a < values.length; a++) {
      if (representatives[a] == a && !measured[a]) {
        mixed[a] = (float) (anchor[a] - gain * playedError);
      }
    }
    return mixed;
  }
}
