package com.epsilon.prism.learn;

import com.epsilon.agent.observe.Observation;
import com.epsilon.prism.ObservedDecisions;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.auxiliary.OutcomeCodec;
import com.epsilon.prism.core.AgariOrder;
import com.epsilon.prism.core.DecisionClass;
import com.epsilon.prism.luck.LedgerCell;
import com.epsilon.prism.luck.LedgerColumn;
import com.epsilon.prism.luck.LedgerCorrection;
import com.epsilon.prism.model.PrismLoss;
import com.epsilon.prism.rows.Row;
import com.sun.management.ThreadMXBean;
import java.lang.management.ManagementFactory;
import java.lang.reflect.Constructor;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.SplittableRandom;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.testng.Assert;
import org.testng.SkipException;
import org.testng.annotations.Test;

/**
 * 教師の値（{@link Teacher#values}）のテスト。アンカーを混ぜた目標は、測った手では (1 − w)·Y + w·s_アンカー で、測っていない手は NaN の
 * まま。重みが 0 なら Y そのもの。長さが違えば IllegalArgumentException を投げる。補正とアンカーの 4 つの組み合わせのどれでも、教師の値は
 * 配列を 2 つ確保するやり方（補正した配列と、混ぜた別の配列）とビット単位で一致し、行の配列は書き換えない。補正とアンカーの両方がある行では、
 * そのやり方より配列を 1 つ少なく確保する。
 *
 * <p>残りの手を確率で測った行（{@link Row#thinned}）では、必ず測る手の教師はアンカーを混ぜた目標とビット単位で同じで、確率で測った手と
 * 測らなかった手にも教師が入る。手を測るかの乱数の全ての出方で平均すると、打った手との差も、損失の s への勾配も、全ての手を測った教師と
 * 一致する。
 *
 * <p>蒸留の教師（{@link Teacher#distill}）は、行ごとにそのコホートの補正と重みを使い、測らなかった組にも打った手の差でそろえた教師を入れる。
 */
public class TeacherTest {
  private static final Logger log = LoggerFactory.getLogger(TeacherTest.class);

  private static final int F = LedgerColumn.COUNT;

  /** 行の合法手の数。 */
  private static final int ACTIONS = 24;

  /** 行の数（アンカーの s が 1 つの区間に収まる数）。 */
  private static final int ROWS = 512;

  private static final double WEIGHT = 0.3;

  /** アンカーの s のバッファの 1 区間の行の数（{@link AnchorScores} と同じ）。 */
  private static final int SLICE = 1024;

  @Test
  public void anchorMixesMeasuredActionsOnly() {
    float[] values = {0.1f, Float.NaN, 0.3f};
    float[] anchor = {1f, 2f, 3f};
    float[] mixed = Teacher.anchored(values, anchor, 0.5, new float[3]);
    Assert.assertEquals(mixed[0], 0.55f, 1e-6f);
    Assert.assertTrue(Float.isNaN(mixed[1]));
    Assert.assertEquals(mixed[2], 1.65f, 1e-6f);
    Assert.assertEquals(Teacher.anchored(values, anchor, 0, new float[3])[2], 0.3f, 0f);
    Assert.assertThrows(
        IllegalArgumentException.class,
        () -> Teacher.anchored(values, new float[] {1f}, 0.5, new float[3]));
  }

  /** 書き込む先が Y の配列そのものでも、別の配列に書いたときとビット単位で同じ値になる。 */
  @Test
  public void anchorMayMixIntoTheValuesItReads() {
    var random = new SplittableRandom(3);
    for (int trial = 0; trial < 1_000; trial++) {
      float[] values = new float[ACTIONS], anchor = new float[ACTIONS];
      for (int a = 0; a < ACTIONS; a++) {
        values[a] = random.nextInt(5) == 0 ? Float.NaN : (float) random.nextGaussian();
        anchor[a] = (float) random.nextGaussian();
      }
      float[] apart = Teacher.anchored(values, anchor, WEIGHT, new float[ACTIONS]);
      float[] inPlace = values.clone();
      Assert.assertSame(Teacher.anchored(inPlace, anchor, WEIGHT, inPlace), inPlace);
      assertBitwise(inPlace, apart, "trial " + trial);
    }
  }

  /**
   * 補正なし・補正だけ・アンカーだけ・両方の教師で、帳簿のある行でも無い行でも、教師の値は配列を 2 つ確保するやり方の値とビット単位で一致する。
   * 行の配列は変わらない。アンカーを混ぜた値と、帳簿のある行で補正した値は、行の配列とは別の配列で返る。
   */
  @Test
  public void teacherValuesKeepTheFormerBitsAndLeaveTheRowAlone()
      throws ReflectiveOperationException {
    Fixture fixture = new Fixture(11);
    for (Teacher teacher : fixture.teachers()) {
      for (int id = 0; id < ROWS; id++) {
        Row row = fixture.rows[id];
        float[] before = row.values().clone();
        float[] got = teacher.values(row, id);
        float[] expected = fixture.former(teacher, row, id);
        String where =
            "correction "
                + (teacher.correction() != null)
                + " anchor "
                + teacher.anchored()
                + " row "
                + id;
        assertBitwise(got, expected, where);
        assertBitwise(row.values(), before, where + " row values");
        boolean ledger = row.ledgerFeatures() == F;
        if (teacher.anchored() || (teacher.correction() != null && ledger)) {
          Assert.assertNotSame(got, row.values(), where);
        } else {
          Assert.assertSame(got, row.values(), where);
        }
      }
    }
  }

  /**
   * 補正とアンカーの両方がある教師（帳簿の補正を使う系譜の教師）では、帳簿のある行の教師の値は、配列を 2 つ確保するやり方より、行あたり
   * ちょうど配列 1 つ分（float × 合法手の数と、配列のヘッダー）少なく確保する。確保の量は ThreadMXBean で数え、JIT のウォームアップの後の
   * 3 回の最小を比べる。
   */
  @Test
  public void aCorrectedAndAnchoredRowAllocatesOneArrayLess() throws ReflectiveOperationException {
    ThreadMXBean threads = (ThreadMXBean) ManagementFactory.getThreadMXBean();
    if (!threads.isThreadAllocatedMemorySupported() || !threads.isThreadAllocatedMemoryEnabled()) {
      throw new SkipException("Thread allocation counting is not available");
    }
    Fixture fixture = new Fixture(29);
    Teacher teacher = new Teacher(fixture.correction, fixture.anchor, WEIGHT, 1f);
    // 補正が行を包む小さいオブジェクトを JIT が消せるのは、帳簿の区分のクラスが読み込まれた後だけ。2 つのやり方のコンパイルが読み込みの
    // 前後に分かれると片方だけがそのオブジェクトを確保するので、数える前に読み込んでおく
    Class.forName(LedgerCell.class.getName());
    long[] best = {Long.MAX_VALUE, Long.MAX_VALUE};
    int sink = 0;
    for (int round = 0; round < 300; round++) {
      boolean measure = round >= 297;
      for (int path = 0; path < 2; path++) {
        long before = threads.getCurrentThreadAllocatedBytes();
        for (int id = 0; id < ROWS; id++) {
          Row row = fixture.rows[id];
          float[] values = path == 0 ? teacher.values(row, id) : fixture.former(teacher, row, id);
          sink += Float.floatToRawIntBits(values[id % ACTIONS]);
        }
        long allocated = threads.getCurrentThreadAllocatedBytes() - before;
        if (measure) best[path] = Math.min(best[path], allocated);
      }
    }
    // 帳簿の無い行では補正が行の配列を返すので、2 つのやり方の確保は同じ。差は帳簿のある行の数で割る
    int ledgerRows = fixture.ledgerRows();
    double now = (double) best[0] / ROWS, former = (double) best[1] / ROWS;
    double saved = (double) (best[1] - best[0]) / ledgerRows;
    log.info(
        String.format(
            Locale.ROOT,
            "TEACHER allocation per row: now %.1f B, former %.1f B, saved %.1f B per ledger row (%d"
                + " of %d), %d actions (sink %d)",
            now,
            former,
            saved,
            ledgerRows,
            ROWS,
            ACTIONS,
            sink));
    double array = Float.BYTES * ACTIONS;
    Assert.assertTrue(
        saved >= array && saved <= array + 32,
        "saved " + saved + " now " + now + " former " + former);
  }

  /**
   * 残りの手を確率で測った行の教師。必ず測る手は {@link Teacher#anchored} とビット単位で同じ。確率で測った手は打った手との差を確率で割り、
   * 測らなかった組は代表の手だけに打った手の差を入れる。測った組のほかの手は NaN のまま。打った手に値が無ければ例外。
   */
  @Test
  public void reweightedTeacherKeepsAlwaysBitsAndTeachesEveryCandidate() {
    var random = new SplittableRandom(17);
    for (int trial = 0; trial < 500; trial++) {
      int n = 4 + random.nextInt(10);
      // 位置 0 と 1 を同値な打牌にする（代表は 0）。ほかは自分が代表
      int[] representatives = new int[n];
      for (int a = 0; a < n; a++) representatives[a] = a == 1 ? 0 : a;
      float[] full = new float[n], anchor = new float[n];
      for (int a = 0; a < n; a++) {
        full[a] = (float) (random.nextGaussian() * 0.02);
        anchor[a] = a == 1 ? anchor[0] : (float) (random.nextGaussian() * 0.02);
      }
      // 同値な組は、切る方（位置 1）だけを測る
      int played = 1 + random.nextInt(n - 1);
      int always = 1 << played;
      float[] values = full.clone();
      values[0] = Float.NaN;
      double rest = 0.1 + 0.8 * random.nextDouble();
      for (int a = 1; a < n; a++) {
        if (a == played) continue;
        switch (random.nextInt(3)) {
          case 0 -> always |= 1 << a;
          case 1 -> values[a] = Float.NaN;
          default -> {}
        }
      }
      float[] before = values.clone();
      float[] got =
          Teacher.reweighted(values, anchor, WEIGHT, played, always, rest, representatives);
      assertBitwise(values, before, "values untouched trial " + trial);
      float[] mixed = Teacher.anchored(values, anchor, WEIGHT, new float[n]);
      double gain = 1 - WEIGHT;
      double playedError = (double) anchor[played] - values[played];
      for (int a = 0; a < n; a++) {
        String where = "trial " + trial + " action " + a;
        if ((always >>> a & 1) != 0) {
          Assert.assertEquals(
              Float.floatToRawIntBits(got[a]), Float.floatToRawIntBits(mixed[a]), where);
        } else if (!Float.isNaN(values[a])) {
          double error = (double) anchor[a] - values[a];
          Assert.assertEquals(
              got[a],
              (float) (anchor[a] - gain * (playedError + (error - playedError) / rest)),
              0f,
              where);
        } else if (a == 0) {
          // 組の切る方（位置 1）を測っていれば代表は NaN のまま、測っていなければ代表に入る
          if (Float.isNaN(values[1])) {
            Assert.assertEquals(got[a], (float) (anchor[a] - gain * playedError), 0f, where);
          } else {
            Assert.assertTrue(Float.isNaN(got[a]), where);
          }
        } else if (a == 1) {
          Assert.assertTrue(Float.isNaN(got[a]), where);
        } else {
          Assert.assertEquals(got[a], (float) (anchor[a] - gain * playedError), 0f, where);
        }
      }
      values[played] = Float.NaN;
      int alwaysBits = always;
      Assert.assertThrows(
          IllegalArgumentException.class,
          () ->
              Teacher.reweighted(
                  values, anchor, WEIGHT, played, alwaysBits, rest, representatives));
    }
  }

  /**
   * 手を測るかの乱数の全ての出方を、確率の重みで平均する。打った手との差 (s_a − T_a) − (s_p − T_p) の平均は、全ての手を測った教師の
   * K′·(δ_a − δ_p) と一致する。損失の s への勾配（生徒の s がアンカーから離れていても）の平均も、全ての手を測った教師の勾配と一致する。
   */
  @Test
  public void reweightedTeacherIsUnbiasedOverEveryCoin() {
    var random = new SplittableRandom(23);
    for (int trial = 0; trial < 60; trial++) {
      int n = 5 + random.nextInt(6);
      int[] representatives = new int[n];
      float[] full = new float[n], anchor = new float[n], student = new float[n];
      for (int a = 0; a < n; a++) {
        representatives[a] = a;
        full[a] = (float) (random.nextGaussian() * 0.02);
        anchor[a] = (float) (random.nextGaussian() * 0.02);
        student[a] = anchor[a] + (float) (random.nextGaussian() * 0.005);
      }
      int played = random.nextInt(n);
      int always = 1 << played;
      List<Integer> rest = new ArrayList<>();
      for (int a = 0; a < n; a++) {
        if (a == played) continue;
        if (rest.size() < 7 && random.nextInt(3) != 0) rest.add(a);
        else always |= 1 << a;
      }
      double q = 0.1 + 0.8 * random.nextDouble();
      double lambda = trial % 2 == 0 ? 0.01 : 0.02;
      double[] expectedDifference = new double[n];
      double[] expectedGradient = new double[n];
      double[] gradient = new double[n];
      double total = 0;
      for (int coins = 0; coins < 1 << rest.size(); coins++) {
        float[] values = full.clone();
        double probability = 1;
        for (int i = 0; i < rest.size(); i++) {
          boolean hit = (coins >>> i & 1) != 0;
          probability *= hit ? q : 1 - q;
          if (!hit) values[rest.get(i)] = Float.NaN;
        }
        float[] teacher =
            Teacher.reweighted(values, anchor, WEIGHT, played, always, q, representatives);
        double[] targets = new double[n];
        for (int a = 0; a < n; a++) {
          Assert.assertFalse(Float.isNaN(teacher[a]), "trial " + trial + " action " + a);
          targets[a] = teacher[a];
          expectedDifference[a] +=
              probability
                  * (((double) anchor[a] - teacher[a])
                      - ((double) anchor[played] - teacher[played]));
        }
        PrismLoss.gradient(student, targets, lambda, gradient);
        for (int a = 0; a < n; a++) expectedGradient[a] += probability * gradient[a];
        total += probability;
      }
      Assert.assertEquals(total, 1.0, 1e-12);
      double gain = 1 - WEIGHT;
      double playedError = (double) anchor[played] - full[played];
      double[] targets = new double[n];
      for (int a = 0; a < n; a++) {
        targets[a] = (1 - WEIGHT) * full[a] + WEIGHT * anchor[a];
        Assert.assertEquals(
            expectedDifference[a],
            gain * (((double) anchor[a] - full[a]) - playedError),
            1e-7,
            "trial " + trial + " action " + a);
      }
      PrismLoss.gradient(student, targets, lambda, gradient);
      double scale = 0;
      for (double g : gradient) scale = Math.max(scale, Math.abs(g));
      for (int a = 0; a < n; a++)
        Assert.assertEquals(
            expectedGradient[a],
            gradient[a],
            1e-5 * scale + 1e-6,
            "gradient trial " + trial + " action " + a);
    }
  }

  /** 損失の s への勾配（{@link PrismLoss#gradient}）は、損失の値（{@link PrismLoss#value}）の差分と一致し、測っていない手では 0。 */
  @Test
  public void lossGradientMatchesFiniteDifferences() {
    var random = new SplittableRandom(31);
    for (int trial = 0; trial < 200; trial++) {
      int n = 2 + random.nextInt(10);
      float[] scores = new float[n], targets = new float[n];
      double[] doubles = new double[n];
      for (int a = 0; a < n; a++) {
        scores[a] = (float) (random.nextGaussian() * 0.03);
        targets[a] = a > 1 && random.nextInt(4) == 0 ? Float.NaN : (float) random.nextGaussian();
        doubles[a] = targets[a];
      }
      double lambda = 0.02 + 0.05 * random.nextDouble();
      double[] gradient = new double[n];
      PrismLoss.gradient(scores, doubles, lambda, gradient);
      float step = 5e-4f;
      for (int a = 0; a < n; a++) {
        if (Float.isNaN(targets[a])) {
          Assert.assertEquals(gradient[a], 0.0, "trial " + trial + " action " + a);
          continue;
        }
        float[] up = scores.clone(), down = scores.clone();
        up[a] += step;
        down[a] -= step;
        double numeric =
            (PrismLoss.value(up, targets, lambda) - PrismLoss.value(down, targets, lambda))
                / ((double) up[a] - down[a]);
        Assert.assertEquals(
            gradient[a],
            numeric,
            2e-2 * (1 + Math.abs(numeric)),
            "trial " + trial + " action " + a);
      }
    }
  }

  /**
   * 行を通した教師。候補の全ての手を測った行（傾向が NaN の、前からある形の行）の教師は、O を渡しても渡さなくてもビット単位で同じ。
   * 残りの手を確率で測った行は、O から同値な打牌の組を読んで {@link Teacher#reweighted} の値になり、行の配列は変わらない。アンカーの無い
   * 教師では、補正した値がそのまま返り、測った手だけに教師が入る。O を渡さない呼び出しと、証明辺のある呼び出しは例外。
   */
  @Test
  public void thinnedRowsTakeTheReweightedTeacherAndFullRowsKeepTheirBits()
      throws ReflectiveOperationException {
    Decided fixture = new Decided(47, 300, 0.25);
    Teacher anchored = new Teacher(fixture.correction, fixture.anchor, WEIGHT, 1f);
    Teacher certified = anchored.withAgariOrder(AgariOrder.Mode.CERTIFIED);
    Teacher unanchored = new Teacher(fixture.correction, null, 0, 1f);
    int thinned = 0, unmeasured = 0;
    for (int id = 0; id < fixture.full.length; id++) {
      Row full = fixture.full[id];
      Observation o = fixture.observation(id);
      Assert.assertFalse(full.thinned());
      assertBitwise(anchored.values(full, id, o), anchored.values(full, id), "full row " + id);
      assertBitwise(
          certified.values(full, id, o, AgariOrder.Certification.NONE),
          anchored.values(full, id),
          "certified full row " + id);

      Row row = fixture.thinned[id];
      Assert.assertTrue(row.thinned());
      float[] before = row.values().clone();
      float[] corrected = fixture.correction.values(row);
      int[] representatives = new int[row.actions()];
      for (int a = 0; a < row.actions(); a++) representatives[a] = o.representative(a);
      float[] expected =
          Teacher.reweighted(
              corrected,
              fixture.anchor.scores(id),
              WEIGHT,
              row.played(),
              row.support(),
              row.propensity(),
              representatives);
      float[] got = anchored.values(row, id, o);
      assertBitwise(got, expected, "thinned row " + id);
      assertBitwise(row.values(), before, "thinned row values " + id);
      assertBitwise(
          certified.values(row, id, o, AgariOrder.Certification.NONE),
          expected,
          "certified thinned row " + id);
      for (int a = 0; a < row.actions(); a++) {
        // 教師は同値な打牌の組ごとにちょうど 1 つの手に入る
        if (o.representative(a) != a) continue;
        int taught = 0;
        for (int b = 0; b < row.actions(); b++)
          if (o.representative(b) == a && !Float.isNaN(got[b])) taught++;
        Assert.assertEquals(taught, 1, "row " + id + " group " + a);
      }
      float[] everyAction = anchored.values(full, id);
      for (int a = 0; a < row.actions(); a++) {
        if (row.always(a)) {
          Assert.assertEquals(
              Float.floatToRawIntBits(got[a]),
              Float.floatToRawIntBits(everyAction[a]),
              "always action " + a + " of row " + id);
        }
        if (!Float.isNaN(full.values()[a]) && Float.isNaN(row.values()[a])) unmeasured++;
      }
      thinned++;
      assertBitwise(unanchored.values(row, id, o), corrected, "unanchored thinned row " + id);
      int index = id;
      Assert.assertThrows(IllegalArgumentException.class, () -> anchored.values(row, index));
      Assert.assertThrows(
          IllegalArgumentException.class,
          () ->
              certified.values(
                  row,
                  index,
                  o,
                  new AgariOrder.Certification(
                      row.played(), AgariOrder.Kind.CERT_TOP, 0, 0, false)));
    }
    Assert.assertTrue(thinned > 100 && unmeasured > thinned, thinned + " rows " + unmeasured);
  }

  /**
   * 蒸留の教師（{@link Teacher#distill}）は、行ごとにそのコホートの補正とアンカーの重みを使う。測った手は (1 − w)·Ỹ + w·s（アンカーの
   * 教師とビット単位で同じ）。測らなかった手は、同値な打牌の組に測った手が無ければ組の代表の手 1 つだけに s − K′·(s_p − Ỹ_p) が入り、
   * ほかは NaN のまま。全ての組を測った行は、同じ重みのアンカーの教師と同じ。残りの手を確率で測った行は、そのコホートの重みで割り戻した
   * 教師。証明辺のある行は、和了の手を生のラベルにして埋めてから 1 回だけ射影する。O の無い呼び出しは例外で、行の配列は変わらない。
   */
  @Test
  public void distillTeachesEveryGroupWithEachCohortsCorrectionAndWeight()
      throws ReflectiveOperationException {
    Decided fixture = new Decided(59, 300, 0.25);
    Teacher.Cohort[] cohorts = {
      new Teacher.Cohort(fixture.correction, 0.97), new Teacher.Cohort(null, 0.98)
    };
    Teacher distill =
        Teacher.distill(fixture.anchor, id -> cohorts[id % 2], AgariOrder.Mode.LEGACY);
    Teacher certified = distill.withAgariOrder(AgariOrder.Mode.CERTIFIED);
    Assert.assertEquals(distill.gain(), 1f);
    var random = new SplittableRandom(61);
    int filled = 0;
    for (int id = 0; id < fixture.full.length; id++) {
      Teacher.Cohort cohort = cohorts[id % 2];
      double w = cohort.anchorWeight();
      Observation o = fixture.observation(id);
      Row full = fixture.full[id];
      // 打った手のほかの測った手を、半分ほど測らなかったことにする（収集の C ∪ {played} と同じく、測らない組が残る）
      float[] values = full.values().clone();
      float[] ledger = full.ledger().clone();
      for (int a : fixture.candidates[id]) {
        if (a == full.played() || random.nextBoolean()) continue;
        values[a] = Float.NaN;
        Arrays.fill(ledger, a * F, (a + 1) * F, Float.NaN);
      }
      Row partial =
          Decided.row(
              id,
              full.decisionClass(),
              full.played(),
              values,
              full.prior(),
              0,
              Float.NaN,
              ledger,
              fixture.decisions.get(id));
      float[] before = partial.values().clone();
      float[] corrected =
          cohort.correction() == null ? partial.values() : cohort.correction().values(partial);
      float[] s = fixture.anchor.scores(id);
      double playedError = (double) s[partial.played()] - corrected[partial.played()];
      float[] got = distill.values(partial, id, o);
      for (int a = 0; a < partial.actions(); a++) {
        int group = o.representative(a);
        boolean measuredGroup = false;
        for (int b = 0; b < partial.actions(); b++)
          if (o.representative(b) == group && !Float.isNaN(corrected[b])) measuredGroup = true;
        float expected =
            !Float.isNaN(corrected[a])
                ? (float) ((1 - w) * corrected[a] + w * s[a])
                : group == a && !measuredGroup ? (float) (s[a] - (1 - w) * playedError) : Float.NaN;
        Assert.assertEquals(
            Float.floatToRawIntBits(got[a]),
            Float.floatToRawIntBits(expected),
            "row " + id + " action " + a);
        if (Float.isNaN(corrected[a]) && !Float.isNaN(expected)) filled++;
      }
      assertBitwise(partial.values(), before, "row values " + id);

      int[] representatives = new int[partial.actions()];
      for (int a = 0; a < partial.actions(); a++) representatives[a] = o.representative(a);
      var win =
          new AgariOrder.Certification(partial.played(), AgariOrder.Kind.CERT_TOP, 0, 0, false);
      float[] raw = corrected.clone();
      raw[partial.played()] = partial.values()[partial.played()];
      float[] projected = Teacher.reweighted(raw, s, w, partial.played(), -1, 1, representatives);
      if (AgariOrder.violates(projected, partial.played(), true)) {
        AgariOrder.project(projected, partial.played(), true);
      }
      assertBitwise(certified.values(partial, id, o, win), projected, "certified row " + id);

      assertBitwise(
          distill.values(full, id, o),
          new Teacher(cohort.correction(), fixture.anchor, w, 1f).values(full, id),
          "full row " + id);
      Row thinned = fixture.thinned[id];
      assertBitwise(
          distill.values(thinned, id, o),
          Teacher.reweighted(
              cohort.correction() == null ? thinned.values() : cohort.correction().values(thinned),
              s,
              w,
              thinned.played(),
              thinned.support(),
              thinned.propensity(),
              representatives),
          "thinned row " + id);
      int index = id;
      Assert.assertThrows(IllegalArgumentException.class, () -> distill.values(partial, index));
    }
    Assert.assertTrue(filled > fixture.full.length, "filled " + filled);
    Assert.assertThrows(IllegalArgumentException.class, () -> new Teacher.Cohort(null, 1));
    Assert.assertThrows(
        IllegalArgumentException.class,
        () -> Teacher.distill(null, id -> cohorts[0], AgariOrder.Mode.LEGACY));
  }

  /** 星型 DAG の閉形式射影（{@link AgariOrder#project}）が、全部分集合を調べる総当たりの最小二乗解と一致することを確かめる。 */
  @Test
  public void starProjectionMatchesBruteForceQp() {
    var random = new SplittableRandom(73);
    for (int trial = 0; trial < 500; trial++) {
      int n = 2 + random.nextInt(8);
      int win = random.nextInt(n);
      boolean top = (trial & 1) == 0;
      float[] initial = new float[n];
      for (int a = 0; a < n; a++) {
        initial[a] =
            a != win && random.nextInt(4) == 0 ? Float.NaN : (float) (random.nextGaussian() * 0.5);
      }
      if (trial % 25 == 0) {
        initial[win] = Float.NaN;
      }
      float[] closed = initial.clone();
      boolean changed = AgariOrder.project(closed, win, top);
      Assert.assertFalse(AgariOrder.violates(closed, win, top), "trial " + trial);
      if (Float.isNaN(initial[win])) {
        Assert.assertFalse(changed);
        assertBitwise(closed, initial, "nan win trial " + trial);
        continue;
      }
      double[] expected = bruteForceProject(initial, win, top);
      boolean anyViolator = AgariOrder.violates(initial, win, top);
      Assert.assertEquals(changed, anyViolator, "changed trial " + trial);
      if (!anyViolator) {
        assertBitwise(closed, initial, "feasible trial " + trial);
      } else {
        for (int a = 0; a < n; a++) {
          if (Float.isNaN(initial[a])) {
            Assert.assertTrue(Float.isNaN(closed[a]));
          } else {
            Assert.assertEquals(
                closed[a], (float) expected[a], 1e-6f, "trial " + trial + " a=" + a);
          }
        }
      }
    }
  }

  /**
   * 証明辺のある行の教師: 終局和了の枝は帳簿補正 C_win = 0（生のラベルそのまま、ダブロンの結果も含めて置き換えない）になり、アンカー混合の後に
   * 証明辺へ 1 回だけ射影する。証明辺の無い行（NONE / CERT_MID）と LEGACY モードは従来とビット同一で、元の行の配列は書き換えない。
   */
  @Test
  public void certifiedTeacherAppliesZeroWinCorrectionRawLabelAndSingleProjection()
      throws ReflectiveOperationException {
    Fixture fixture = new Fixture(41);
    Teacher legacy = new Teacher(fixture.correction, fixture.anchor, WEIGHT, 1f);
    Teacher certified = legacy.withAgariOrder(AgariOrder.Mode.CERTIFIED);

    Row row = fixture.rows[1];
    float[] before = row.values().clone();
    Assert.assertThrows(IllegalStateException.class, () -> certified.values(row, 1));

    // LEGACY は証明結果が何であっても従来とビット同一
    var topCert = new AgariOrder.Certification(0, AgariOrder.Kind.CERT_TOP, 0, 0, false);
    assertBitwise(legacy.values(row, 1, topCert), legacy.values(row, 1), "legacy ignores cert");

    // CERTIFIED でも証明辺の無い行（NONE / CERT_MID）は LEGACY とビット同一
    var midCert = new AgariOrder.Certification(0, AgariOrder.Kind.CERT_MID, 1, 1, true);
    assertBitwise(
        certified.values(row, 1, AgariOrder.Certification.NONE),
        legacy.values(row, 1),
        "certified NONE");
    assertBitwise(certified.values(row, 1, midCert), legacy.values(row, 1), "certified CERT_MID");

    // CERTIFIED + CERT_TOP / CERT_BOTTOM: C_win = 0（raw[0] を保持）, Tempo 混合, 1 回射影
    for (var cert :
        new AgariOrder.Certification[] {
          topCert, new AgariOrder.Certification(0, AgariOrder.Kind.CERT_BOTTOM, 3, 3, true)
        }) {
      float[] expected = fixture.correction.values(row);
      expected[0] = row.values()[0];
      Teacher.anchored(expected, fixture.anchor.scores(1), WEIGHT, expected);
      AgariOrder.project(expected, 0, cert.top());
      float[] got = certified.values(row, 1, cert);
      assertBitwise(got, expected, cert.kind().name());
      Assert.assertFalse(AgariOrder.violates(got, 0, cert.top()));
      assertBitwise(row.values(), before, "row values unchanged");
    }

    // 補正もアンカーも無い RAW 教師でも row.values() を書き換えない
    Teacher rawCertified = Teacher.RAW.withAgariOrder(AgariOrder.Mode.CERTIFIED);
    float[] gotRaw = rawCertified.values(row, 1, topCert);
    Assert.assertFalse(AgariOrder.violates(gotRaw, 0, true));
    assertBitwise(row.values(), before, "raw certified leaves row values alone");
  }

  /** 全ての部分集合 S ⊆ {測った他手} を試し、和了と S を平均で揃えた候補から実行可能かつ二乗距離最小の解を求める。 */
  private static double[] bruteForceProject(float[] initial, int win, boolean top) {
    int n = initial.length;
    int[] others = new int[n];
    int m = 0;
    for (int a = 0; a < n; a++) {
      if (a != win && !Float.isNaN(initial[a])) {
        others[m++] = a;
      }
    }
    double bestDist = Double.POSITIVE_INFINITY;
    double[] best = null;
    for (int mask = 0; mask < (1 << m); mask++) {
      double sum = initial[win];
      int count = 1;
      for (int i = 0; i < m; i++) {
        if ((mask & (1 << i)) != 0) {
          sum += initial[others[i]];
          count++;
        }
      }
      double mu = sum / count;
      boolean feasible = true;
      for (int i = 0; i < m; i++) {
        if ((mask & (1 << i)) == 0) {
          double v = initial[others[i]];
          if (top ? v > mu + 1e-12 : v < mu - 1e-12) {
            feasible = false;
            break;
          }
        }
      }
      if (!feasible) {
        continue;
      }
      double dist = (mu - initial[win]) * (mu - initial[win]);
      for (int i = 0; i < m; i++) {
        if ((mask & (1 << i)) != 0) {
          double d = mu - initial[others[i]];
          dist += d * d;
        }
      }
      if (dist < bestDist) {
        bestDist = dist;
        best = new double[n];
        for (int a = 0; a < n; a++) {
          best[a] = initial[a];
        }
        best[win] = mu;
        for (int i = 0; i < m; i++) {
          if ((mask & (1 << i)) != 0) {
            best[others[i]] = mu;
          }
        }
      }
    }
    Assert.assertNotNull(best);
    return best;
  }

  private static void assertBitwise(float[] actual, float[] expected, String where) {
    Assert.assertEquals(actual.length, expected.length, where);
    for (int a = 0; a < expected.length; a++) {
      Assert.assertEquals(
          Float.floatToRawIntBits(actual[a]),
          Float.floatToRawIntBits(expected[a]),
          where + " action " + a);
    }
  }

  /**
   * エンジンで打った判断から作った行。和了が合法でなく、同値な打牌をまとめて 5 組以上ある判断だけを使う。行ごとに、候補の全ての手（組ごとに
   * 番号の最も大きい手）を測った行と、同じ値で残りの手を確率で測った行を持つ。必ず測る手は打った手と、乱数で選んだ 2 組。
   */
  private static final class Decided {
    final Row[] full;
    final Row[] thinned;
    final int[][] candidates;
    final LedgerCorrection correction;
    final AnchorScores anchor;
    private final List<ObservedDecisions.Decision> decisions = new ArrayList<>();

    Decided(long seed, int count, double rest) throws ReflectiveOperationException {
      var random = new SplittableRandom(seed);
      double[][][] beta = new double[2][DecisionClass.COUNT][F];
      for (double[][] fold : beta)
        for (double[] c : fold) for (int f = 0; f < F; f++) c[f] = random.nextGaussian() * 0.002;
      correction = new LedgerCorrection.ByClass(beta);
      for (ObservedDecisions.Decision decision :
          ObservedDecisions.collect(seed, 12, TableWalk.Policy.GREEDY, 50_000)) {
        Observation o = decision.observation();
        int groups = 0;
        for (int a = 0; a < o.legalActions(); a++) if (o.representative(a) == a) groups++;
        if (o.wins() == 0 && groups >= 5 && decisions.size() < count) decisions.add(decision);
      }
      Assert.assertEquals(decisions.size(), count);
      full = new Row[count];
      thinned = new Row[count];
      candidates = new int[count][];
      int[] ids = new int[count];
      List<float[]> scores = new ArrayList<>();
      DecisionClass[] classes = {
        DecisionClass.DISCARD_EARLY, DecisionClass.DISCARD_MID, DecisionClass.THREAT
      };
      for (int id = 0; id < count; id++) {
        Observation o = decisions.get(id).observation();
        int n = o.legalActions();
        ids[id] = id;
        // 組ごとに番号の最も大きい手を測る（ツモ切りを切る収集と同じ向き）
        int[] last = new int[n];
        Arrays.fill(last, -1);
        for (int a = 0; a < n; a++) last[o.representative(a)] = a;
        int[] measured = Arrays.stream(last).filter(a -> a >= 0).sorted().toArray();
        candidates[id] = measured;
        int played = measured[random.nextInt(measured.length)];
        float[] values = new float[n], prior = new float[n], s = new float[n];
        float[] ledger = new float[n * F];
        Arrays.fill(values, Float.NaN);
        Arrays.fill(ledger, Float.NaN);
        for (int a = 0; a < n; a++) {
          int representative = o.representative(a);
          prior[a] = representative == a ? 0.01f + random.nextFloat() : prior[representative];
          s[a] = representative == a ? (float) (random.nextGaussian() * 0.01) : s[representative];
        }
        int always = 1 << played;
        for (int a : measured) {
          values[a] = (float) (random.nextGaussian() * 0.05);
          for (int f = 0; f < F; f++)
            ledger[a * F + f] =
                Float.float16ToFloat(Float.floatToFloat16((float) random.nextGaussian()));
        }
        for (int extra = 0; extra < 2; extra++)
          always |= 1 << measured[random.nextInt(measured.length)];
        float[] kept = values.clone(), keptLedger = ledger.clone();
        for (int a : measured) {
          if ((always >>> a & 1) != 0 || random.nextDouble() < rest) continue;
          kept[a] = Float.NaN;
          Arrays.fill(keptLedger, a * F, (a + 1) * F, Float.NaN);
        }
        scores.add(s);
        DecisionClass c = classes[id % classes.length];
        full[id] = row(id, c, played, values, prior, 0, Float.NaN, ledger, decisions.get(id));
        thinned[id] =
            row(id, c, played, kept, prior, always, (float) rest, keptLedger, decisions.get(id));
      }
      // アンカーの s は、区間（SLICE 行）ごとのバッファに、区間の中の開始位置と一緒に持つ
      int slices = Math.ceilDiv(count, SLICE);
      float[][] flat = new float[slices][];
      int[][] offsets = new int[slices][];
      for (int slice = 0; slice < slices; slice++) {
        int from = slice * SLICE, to = Math.min(count, from + SLICE);
        offsets[slice] = new int[to - from + 1];
        for (int id = from; id < to; id++)
          offsets[slice][id - from + 1] = offsets[slice][id - from] + scores.get(id).length;
        flat[slice] = new float[offsets[slice][to - from]];
        for (int id = from; id < to; id++)
          System.arraycopy(
              scores.get(id), 0, flat[slice], offsets[slice][id - from], scores.get(id).length);
      }
      Constructor<AnchorScores> make =
          AnchorScores.class.getDeclaredConstructor(
              int.class, int[].class, float[][].class, int[][].class);
      make.setAccessible(true);
      anchor = make.newInstance(1, ids, flat, offsets);
    }

    Observation observation(int id) {
      return decisions.get(id).observation();
    }

    private static Row row(
        int id,
        DecisionClass c,
        int played,
        float[] values,
        float[] prior,
        int support,
        float propensity,
        float[] ledger,
        ObservedDecisions.Decision decision) {
      return new Row(
          2_000L + id / 4,
          id,
          c,
          Row.Purpose.TRAIN,
          Row.Source.MAIN,
          played,
          values,
          prior,
          support,
          -1,
          Float.NaN,
          propensity,
          -1L,
          ledger,
          new long[values.length * OutcomeCodec.WORDS],
          new long[0],
          decision.words());
    }
  }

  /** テスト用に作った行（3 行に 1 行は帳簿なし）と、補正の係数とアンカーの s。 */
  private static final class Fixture {
    final Row[] rows = new Row[ROWS];
    final LedgerCorrection correction;
    final AnchorScores anchor;

    Fixture(long seed) throws ReflectiveOperationException {
      var random = new SplittableRandom(seed);
      double[][][] beta = new double[2][DecisionClass.COUNT][F];
      for (double[][] fold : beta)
        for (double[] c : fold) for (int f = 0; f < F; f++) c[f] = random.nextGaussian() * 0.3;
      correction = new LedgerCorrection.ByClass(beta);
      float[] flat = new float[ROWS * ACTIONS];
      int[] ids = new int[ROWS], starts = new int[ROWS + 1];
      DecisionClass[] classes = DecisionClass.values();
      for (int id = 0; id < ROWS; id++) {
        ids[id] = id;
        starts[id + 1] = starts[id] + ACTIONS;
        boolean ledger = id % 3 != 0;
        float[] values = new float[ACTIONS];
        float[] terms = new float[ledger ? ACTIONS * F : 0];
        for (int a = 0; a < ACTIONS; a++) {
          boolean measured = a % 5 != 4;
          values[a] = measured ? (float) random.nextGaussian() : Float.NaN;
          for (int f = 0; ledger && f < F; f++) {
            terms[a * F + f] =
                measured
                    ? Float.float16ToFloat(Float.floatToFloat16((float) random.nextGaussian()))
                    : Float.NaN;
          }
          flat[id * ACTIONS + a] = (float) random.nextGaussian();
        }
        float[] prior = new float[ACTIONS];
        Arrays.fill(prior, 1f / ACTIONS);
        rows[id] =
            new Row(
                1_000L + id / 4,
                id,
                classes[id % classes.length],
                Row.Purpose.TRAIN,
                Row.Source.MAIN,
                0,
                values,
                prior,
                0,
                -1,
                Float.NaN,
                Float.NaN,
                -1L,
                terms,
                new long[ACTIONS * OutcomeCodec.WORDS],
                new long[0],
                new long[0]);
      }
      Constructor<AnchorScores> make =
          AnchorScores.class.getDeclaredConstructor(
              int.class, int[].class, float[][].class, int[][].class);
      make.setAccessible(true);
      anchor = make.newInstance(1, ids, new float[][] {flat}, new int[][] {starts});
    }

    int ledgerRows() {
      int count = 0;
      for (Row row : rows) if (row.ledgerFeatures() == F) count++;
      return count;
    }

    Teacher[] teachers() {
      return new Teacher[] {
        Teacher.RAW,
        new Teacher(correction, null, 0, 1f),
        new Teacher(null, anchor, WEIGHT, 1f),
        new Teacher(correction, anchor, WEIGHT, 1f)
      };
    }

    /** 配列を 2 つ確保するやり方。補正した配列（補正が無ければ行の配列）に、アンカーがあれば別の新しい配列の上で混ぜる。 */
    float[] former(Teacher teacher, Row row, int id) {
      float[] values =
          teacher.correction() == null ? row.values() : teacher.correction().values(row);
      return teacher.anchored()
          ? Teacher.anchored(
              values, anchor.scores(id), teacher.anchorWeight(), new float[values.length])
          : values;
    }
  }
}
