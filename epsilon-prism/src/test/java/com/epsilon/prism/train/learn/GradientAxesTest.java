package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import com.epsilon.base.torch.Torch;
import com.epsilon.prism.train.run.StateFile;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;
import org.testng.annotations.Test;

/** 主軸の座標での更新が守る約束を、CPU の小さな行列で検査する。 */
public final class GradientAxesTest {
  private static final UpdateSettings.Adam ADAM = new UpdateSettings.Adam(.9, .998, 1.6e-7, 128);
  private static final int ROWS = 48;
  private static final int COLUMNS = 64;
  private static final int CELLS = ROWS * COLUMNS;

  /** 学習器と同じく、2 の冪の回数と、決めた間隔で主軸を求め直す。 */
  private static final int REFRESH = 128;

  /** 1 組の行列と偏りの項を、学習器と同じ手順で進める。 */
  private static final class Trainer {
    final NDManager owner;
    final GradientAxes axes;
    final NDArray weights;
    final NDArray gradients;
    GradientAxes.State columns;

    private PlainAxes kernel;
    int time;

    Trainer(NDManager owner, List<AxisLayout.Slot> slots, float[] start, float rate) {
      this(owner, slots, start, same(start.length, rate), PlainAxes::new);
    }

    Trainer(
        NDManager owner,
        List<AxisLayout.Slot> slots,
        float[] start,
        float[] rates,
        PlainAxes.Rule rule) {
      this.owner = owner;
      weights = owner.create(start);
      gradients = owner.create(new float[start.length]);
      axes =
          new GradientAxes(
              owner,
              slots,
              rates,
              state -> {
                columns = state;
                return kernel = rule.on(weights, gradients, state);
              });
    }

    private static float[] same(int count, float rate) {
      var rates = new float[count];
      Arrays.fill(rates, rate);
      return rates;
    }

    /** inputs は、行列ごとの入力の平均。 */
    void step(float[] gradient, float[] inputs) {
      time++;
      if (axes.measures()) write(inputs, axes.measured);
      write(gradient, gradients);
      axes.step(AdamStep.of(ADAM, 1, time, 1));
      if (time >= 8 && (time % REFRESH == 0 || Integer.bitCount(time) == 1)) axes.refresh();
    }

    /** 最後の歩。並びはモーメントと同じ。 */
    float[] moves() {
      return kernel.moves;
    }

    private void write(float[] values, NDArray target) {
      try (var source = owner.create(values)) {
        source.copyTo(target);
      }
    }
  }

  /** 歩を、勾配の移動平均に比例させる。どの主軸の座標で進めても、元の座標では同じ歩になる。 */
  private static final class Proportional extends PlainAxes {
    Proportional(NDArray weights, NDArray gradients, GradientAxes.State state) {
      super(weights, gradients, state);
    }

    @Override
    float move(AdamStep s, int at, float total) {
      first[at] = .5f * first[at] + .5f * total;
      return rates[at] * first[at];
    }
  }

  private static float[] normal(SplittableRandom random, int count, double scale) {
    var values = new float[count];
    for (int i = 0; i < count; i++) values[i] = (float) (scale * random.nextGaussian());
    return values;
  }

  /** 主軸は互いに直交し、元の行列を対角にする。 */
  @Test
  public void axesAreOrthonormalAndDiagonalizeTheCovariance() {
    int side = 96;
    var random = new SplittableRandom(3);
    var samples = new double[200][side];
    for (var row : samples) for (int i = 0; i < side; i++) row[i] = random.nextGaussian() / (i + 1);
    var matrix = new float[side * side];
    double trace = 0;
    for (int i = 0; i < side; i++)
      for (int j = 0; j < side; j++) {
        double sum = 0;
        for (var row : samples) sum += row[i] * row[j];
        matrix[i * side + j] = (float) sum;
        if (i == j) trace += sum;
      }
    var axes = new float[matrix.length];
    SymmetricAxes.solve(matrix, 0, side, axes);
    for (int a = 0; a < side; a++)
      for (int b = 0; b < side; b++) {
        double unit = 0;
        double value = 0;
        for (int i = 0; i < side; i++) {
          unit += axes[i * side + a] * (double) axes[i * side + b];
          double turned = 0;
          for (int j = 0; j < side; j++)
            turned += matrix[i * side + j] * (double) axes[j * side + b];
          value += axes[i * side + a] * turned;
        }
        assertEquals(unit, a == b ? 1 : 0, 1e-5, "Axes are not orthonormal");
        if (a != b) assertEquals(value, 0, 1e-5 * trace, "Axes do not diagonalize the matrix");
      }
  }

  /** 入力が平均の時の出力は、偏りの項に渡した歩の分だけ動く。重みの歩では動かない。 */
  private static void centered(NDManager owner) {
    var random = new SplittableRandom(7);
    var slot = new AxisLayout.Slot("matrix", 0, ROWS, COLUMNS, CELLS, null);
    var trainer = new Trainer(owner, List.of(slot), normal(random, CELLS + ROWS, .05), 1e-3f);
    var center = normal(random, COLUMNS, 1);
    for (int step = 1; step <= 300; step++) {
      float[] before = trainer.weights.toFloatArray();
      // どの行でも、入力の平均と同じ向きの勾配が大半を占める。
      var gradient = new float[CELLS + ROWS];
      for (int i = 0; i < ROWS; i++) {
        double line = random.nextGaussian();
        gradient[CELLS + i] = (float) line;
        for (int j = 0; j < COLUMNS; j++)
          gradient[i * COLUMNS + j] = (float) (line * center[j] + .1 * random.nextGaussian());
      }
      trainer.step(gradient, center);
      float[] after = trainer.weights.toFloatArray();
      for (int i = 0; i < ROWS; i++) {
        double moved = after[CELLS + i] - before[CELLS + i];
        for (int j = 0; j < COLUMNS; j++)
          moved += (after[i * COLUMNS + j] - before[i * COLUMNS + j]) * (double) center[j];
        assertEquals(
            moved, trainer.moves()[CELLS + i], 2e-5, "The mean output moved with the weights");
      }
    }
  }

  /**
   * 歩が勾配に比例する時は、入力の平均を引いた座標での勾配法を元の座標のまま計算した物と、同じ所へ進む。
   *
   * <p>q・k・v に分かれる行列、1 つの偏りの項を分け合う 2 つの行列、小さく分かれる幅、列の倍率、回さない重みを、途中で主軸を求め直しながら確かめる。
   */
  private static void proportional(NDManager owner) {
    var random = new SplittableRandom(15);
    int wide = 300;
    int triple = 3 * ROWS;
    int first = triple * COLUMNS;
    int second = first + ROWS * wide;
    int third = second + CELLS;
    int own = third;
    int shared = own + triple;
    int plain = shared + ROWS;
    int total = plain + 5;
    var scales = new float[COLUMNS];
    for (int j = 0; j < COLUMNS; j++) scales[j] = j % 3 == 0 ? 1 : 1f / 9;
    var slots =
        List.of(
            new AxisLayout.Slot("encoder0.qkv", 0, triple, COLUMNS, own, null),
            new AxisLayout.Slot("wide", first, ROWS, wide, shared, null),
            new AxisLayout.Slot("scaled", second, ROWS, COLUMNS, shared, scales));
    var rates = new float[total];
    Arrays.fill(rates, 0, first, .1f);
    Arrays.fill(rates, first, second, .2f);
    Arrays.fill(rates, second, third, .3f);
    Arrays.fill(rates, third, total, .4f);
    var start = normal(random, total, .05);
    var trainer = new Trainer(owner, slots, start, rates, Proportional::new);
    var weights = new double[total];
    for (int i = 0; i < total; i++) weights[i] = start[i];
    var moments = new double[total];
    // q の入力、k と v の入力、残りの 2 つの行列の入力。
    var means = new double[2 * COLUMNS + wide + COLUMNS];
    for (int step = 1; step <= 40; step++) {
      var gradient = normal(random, total, .1);
      var inputs = normal(random, means.length, .5);
      trainer.step(gradient, inputs);
      double keep = (step - 1.) / step;
      for (int j = 0; j < means.length; j++) means[j] = keep * means[j] + (1 - keep) * inputs[j];
      var moves = new double[total];
      int from = 0;
      for (var s : slots) {
        for (int i = 0; i < s.rows(); i++) {
          int line = s.offset() + i;
          int mean = from + (s == slots.get(0) && i >= ROWS ? COLUMNS : 0);
          for (int j = 0; j < s.columns(); j++) {
            int at = s.at() + i * s.columns() + j;
            double scale = s.scales() == null ? 1 : s.scales()[j];
            double g = scale * (gradient[at] - gradient[line] * means[mean + j]);
            moments[at] = .5 * moments[at] + .5 * g;
            moves[at] = scale * rates[at] * moments[at];
            moves[line] -= moves[at] * means[mean + j];
          }
        }
        from += s.inputs() * s.columns();
      }
      for (int i = own; i < total; i++) {
        moments[i] = .5 * moments[i] + .5 * gradient[i];
        moves[i] += rates[i] * moments[i];
      }
      for (int i = 0; i < total; i++) weights[i] += moves[i];
    }
    float[] result = trainer.weights.toFloatArray();
    double apart = 0;
    for (int i = 0; i < total; i++) apart = Math.max(apart, Math.abs(result[i] - weights[i]));
    assertEquals(apart, 0, 1e-4, "The turned update is not the centered gradient step");
  }

  /** 列の倍率を持つ行列は、入力に倍率を掛けて倍率なしの行列に読ませた時と、同じ関数のまま進む。 */
  private static void scaled(NDManager owner) {
    var random = new SplittableRandom(9);
    var scales = new float[COLUMNS];
    for (int j = 0; j < COLUMNS; j++) scales[j] = j < COLUMNS / 2 ? 1 : 1f / 9;
    var start = normal(random, CELLS + ROWS, .05);
    var small = start.clone();
    for (int i = 0; i < CELLS; i++) small[i] *= scales[i % COLUMNS];
    var with =
        new Trainer(
            owner,
            List.of(new AxisLayout.Slot("matrix", 0, ROWS, COLUMNS, CELLS, scales)),
            small,
            1e-3f);
    var without =
        new Trainer(
            owner,
            List.of(new AxisLayout.Slot("matrix", 0, ROWS, COLUMNS, CELLS, null)),
            start,
            1e-3f);
    float[] wide = normal(random, COLUMNS, 1);
    float[] narrow = new float[COLUMNS];
    for (int j = 0; j < COLUMNS; j++) narrow[j] = wide[j] * scales[j];
    for (int step = 1; step <= 300; step++) {
      float[] read = normal(random, CELLS + ROWS, .1);
      float[] plain = read.clone();
      for (int i = 0; i < CELLS; i++) plain[i] *= scales[i % COLUMNS];
      with.step(read, wide);
      without.step(plain, narrow);
    }
    float[] a = with.weights.toFloatArray();
    float[] b = without.weights.toFloatArray();
    double apart = 0;
    double moved = 0;
    for (int i = 0; i < a.length; i++) {
      double same = i < CELLS ? b[i] * (double) scales[i % COLUMNS] : b[i];
      double first = i < CELLS ? small[i] : start[i];
      apart += Math.pow(a[i] - same, 2);
      moved += Math.pow(same - first, 2);
    }
    assertTrue(Math.sqrt(apart / moved) < 1e-2, "Scaled coordinates changed the update");
  }

  /** 保存して作り直した更新は、続けた更新と同じ所へ進む。勾配が来なくなった行列も有限のまま。 */
  private static void restored(NDManager owner) throws IOException {
    var random = new SplittableRandom(11);
    int total = 2 * (CELLS + ROWS);
    var slots =
        List.of(
            new AxisLayout.Slot("live", 0, ROWS, COLUMNS, 2 * CELLS, null),
            new AxisLayout.Slot("quiet", CELLS, ROWS, COLUMNS, 2 * CELLS + ROWS, null));
    var one = new Trainer(owner, slots, normal(random, total, .05), 1e-3f);
    var two = one;
    for (int step = 1; step <= 4096; step++) {
      var gradient = normal(random, total, 1e-3);
      if (step > 256)
        for (int i = 0; i < total; i++)
          if (i >= CELLS && i < 2 * CELLS || i >= 2 * CELLS + ROWS) gradient[i] = 0;
      var inputs = normal(random, 2 * COLUMNS, 1);
      if (step == 200) {
        var saved = new ByteArrayOutputStream();
        one.axes.save(new DataOutputStream(saved));
        two = new Trainer(owner, slots, one.weights.toFloatArray(), 1e-3f);
        two.axes.restore(
            new DataInputStream(new ByteArrayInputStream(saved.toByteArray())), one.time);
        two.time = one.time;
      }
      one.step(gradient, inputs);
      if (two == one) continue;
      two.step(gradient, inputs);
      if (step == 300) {
        float[] a = one.weights.toFloatArray();
        float[] b = two.weights.toFloatArray();
        for (int i = 0; i < total; i++) assertEquals(b[i], a[i], 0f, "Restored axes diverged");
      }
      // 後は、来なくなった勾配だけを見る。片方で足りる。
      if (step == 300) two = one;
    }
    for (var values : List.of(one.weights, one.axes.first, one.axes.second))
      for (float v : values.toFloatArray())
        assertTrue(Float.isFinite(v), "Nonfinite value after the gradient stopped");
  }

  @Test
  public void meanOutputMovesOnlyWithBias() {
    try (var owner = Torch.cpu()) {
      centered(owner);
    }
  }

  @Test
  public void proportionalStepsAgreeInBothCoordinateSystems() {
    try (var owner = Torch.cpu()) {
      proportional(owner);
    }
  }

  @Test
  public void scaledColumnsAdvanceInUnscaledCoordinates() {
    try (var owner = Torch.cpu()) {
      scaled(owner);
    }
  }

  @Test
  public void resumingPreservesUpdatesEvenWhenGradientsStop() throws IOException {
    try (var owner = Torch.cpu()) {
      restored(owner);
    }
  }

  @Test
  public void rejectsDamagedColumns() throws IOException {
    try (var owner = Torch.cpu()) {
      var column = owner.zeros(new Shape(1));
      for (float[] invalid :
          List.of(
              new float[2],
              new float[] {Float.NaN},
              new float[] {Float.POSITIVE_INFINITY},
              new float[] {-1})) {
        var saved = new ByteArrayOutputStream();
        var out = new DataOutputStream(saved);
        StateFile.writeFloats(out, invalid);
        var in = new DataInputStream(new ByteArrayInputStream(saved.toByteArray()));
        expectThrows(IOException.class, () -> StateColumn.SECOND_MOMENT.read(in, column));
      }
    }
  }
}
