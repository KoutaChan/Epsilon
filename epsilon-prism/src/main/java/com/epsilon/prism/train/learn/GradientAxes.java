package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.Shape;
import com.epsilon.prism.train.learn.AxisLayout.Block;
import com.epsilon.prism.train.learn.AxisLayout.Slot;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;
import java.util.stream.Stream;

/**
 * 行列の勾配を、その二乗平均の主軸へ回した座標に写し、その座標で決めた歩を元の座標へ戻す。
 *
 * <p>重みごとに歩幅をそろえる Adam は、似た入力が並ぶ行列では強い向きばかりを速く進める。主軸の座標で歩幅をそろえると、弱い向きも同じ速さで進む。
 * 主軸は、出力の側と入力の側で別々に求める。一辺が {@link AxisLayout} の上限を超える行列は、小さい行列に分けて扱う。
 *
 * <p>偏りの項を持つ行列は、重みと、入力が平均の時の出力とを座標に取って進める。入力のほとんどがどの局面でも同じ値だと、重みの歩がその向きにそろい、偏りの項の代わりに
 * 出力の平均を大きく動かして、活性化を飽和させるため。重みの勾配からは入力の平均を通った分を引き、重みの歩で出力の平均がずれる分は、偏りの項の歩から引く。
 *
 * <p>モーメントと学習率は、同じ形の行列を隙間なく並べ、最後に回さない重みを置いた列で持つ。1 歩の計算は {@link Kernel} が行う。
 */
final class GradientAxes {
  /**
   * 1 歩の計算が読み書きする列。
   *
   * @param turned 主軸の座標で進める重みの数。モーメントと学習率の列は、ここまでが行列で、残りが元の座標で進める重み
   * @param order モーメントと学習率の列の要素の、全テンソルをつないだ列での場所（INT32）
   * @param rates 学習率。行列の中では、どの重みも同じ
   * @param bases 主軸。1 つの軸を行列の 1 つの列に持つ。後ろに {@link AxisLayout#SPARE} 個の余りがある
   * @param squares 主軸を求めるための、勾配の二乗平均。並びと余りは bases と同じ
   * @param means 入力の平均
   */
  record State(
      List<Block> blocks,
      int turned,
      NDArray order,
      NDArray rates,
      NDArray first,
      NDArray second,
      NDArray bases,
      NDArray squares,
      NDArray means,
      NDArray scales) {}

  /**
   * 1 歩の計算。
   *
   * <p>行列ごとに、出力の側の主軸を L、入力の側の主軸を R、偏りの項の勾配を b、入力の平均を c、列の倍率を s とし、
   *
   * <pre>
   * X = (勾配 − b·cᵀ)·diag(s)
   * D = L·adam(Lᵀ·X·R)·Rᵀ·diag(s)
   * </pre>
   *
   * を求め、重みに D を足し、偏りの項から D·c を引く。回さない重みは元の座標で進める。勾配の列は 0 に戻す。
   */
  interface Kernel {
    /** @param keep 二乗平均 X·Xᵀ と Xᵀ·X の、昔の値を残す割合。負なら二乗平均を変えない */
    void step(AdamStep adam, float keep);
  }

  /** 二乗平均を毎回足す更新の回数の上限と、その後に足す間隔、昔の平均を残す割合。 */
  private static final int DENSE = 64;

  private static final int EVERY = 4;

  private static final double KEEP = .99;

  /** 軸ごとの二乗平均の、平均に対する下限。 */
  private static final double LOW = 1e-6;

  /** 主軸は全てのコアを使って求めるので、並べて学ばせるネットワークの間でも、同時に求めるのは 1 つだけにする。 */
  private static final Object SOLVING = new Object();

  /** {@link #bases} と {@link #squares} の列の中の、1 つの対称行列。 */
  private record Side(int at, int length) {}

  /** 同じ形の行列の組。主軸と二乗平均は [行列の数, 一辺, 一辺]。 */
  private final class Group {
    final Block block;
    final int count;
    final NDArray left;
    final NDArray right;
    final NDArray leftMean;
    final NDArray rightMean;

    Group(List<Block> blocks) {
      block = blocks.get(0);
      count = blocks.size();
      left = left(bases);
      right = right(bases);
      leftMean = left(squares);
      rightMean = right(squares);
    }

    /** 主軸の列の中の、この組の出力の側。 */
    NDArray left(NDArray column) {
      return window(column, block.left(), new Shape(count, block.rows(), block.rows()));
    }

    /** 主軸の列の中の、この組の入力の側。 */
    NDArray right(NDArray column) {
      return window(column, block.right(), new Shape(count, block.columns(), block.columns()));
    }

    /** モーメントの列の中の、この組の行列。 */
    NDArray view(NDManager scope, NDArray column) {
      return keep(
          scope, window(column, block.moment(), new Shape(count, block.rows(), block.columns())));
    }
  }

  /** モーメント。 */
  final NDArray first;

  final NDArray second;

  /**
   * 次の {@link #step} で読む入力の平均を足しておく列。並びは、偏りの項を持つ行列の順で、行列ごとに {@link Slot#inputs} 個。
   */
  final NDArray measured;

  private final NDManager owner;
  private final List<Group> groups = new ArrayList<>();
  private final List<Side> sides;
  private final NDArray bases;
  private final NDArray squares;
  private final NDArray means;
  private final Kernel kernel;
  private long seen;

  /**
   * @param slots 回す行列
   * @param rates 学習率。全テンソルをつないだ列の順
   * @param kernel 1 歩の計算の作り方
   */
  GradientAxes(NDManager owner, List<Slot> slots, float[] rates, Function<State, Kernel> kernel) {
    this.owner = owner;
    var layout = AxisLayout.of(slots, rates);
    var blocks = layout.blocks();
    bases = owner.create(layout.identity());
    squares = owner.zeros(bases.getShape());
    first = owner.zeros(new Shape(rates.length));
    second = owner.zeros(new Shape(rates.length));
    means = owner.zeros(new Shape(Math.max(1, layout.inputs())));
    measured = owner.zeros(means.getShape());
    for (var list : layout.groups()) groups.add(new Group(list));
    sides =
        blocks.stream()
            .flatMap(b -> Stream.of(new Side(b.left(), b.rows()), new Side(b.right(), b.columns())))
            .toList();
    this.kernel =
        kernel.apply(
            new State(
                blocks,
                layout.turned(),
                owner.create(layout.order()),
                owner.create(layout.rates()),
                first,
                second,
                bases,
                squares,
                means,
                owner.create(layout.scales())));
  }

  private static NDArray window(NDArray column, long from, Shape shape) {
    try (var part = column.get(new NDIndex(from + ":" + (from + shape.size())))) {
      return part.reshape(shape);
    }
  }

  /** 次の {@link #step} で入力の平均を読むか。読む時は、その前の順伝播と逆伝播で {@link #measured} に足しておく。 */
  boolean measures() {
    return seen < DENSE || seen % EVERY == 0;
  }

  /** 勾配の列から 1 歩進める。 */
  void step(AdamStep adam) {
    boolean measure = measures();
    double keep = Math.min(KEEP, seen / (seen + 1.));
    seen++;
    if (measure) {
      try (var part = measured.mul(1 - keep)) {
        means.muli(keep).addi(part);
      }
      measured.muli(0);
    }
    kernel.step(adam, measure ? (float) keep : -1);
  }

  /** 進めた歩の数。 */
  long seen() {
    return seen;
  }

  /** 二乗平均は主軸を求めた後も変わる。両方をそのまま残し、保存のためには座標を動かさない。 */
  void save(DataOutput out) throws IOException {
    StateColumn.FIRST_MOMENT.write(out, first);
    StateColumn.SECOND_MOMENT.write(out, second);
    StateColumn.PRINCIPAL_AXES.write(out, bases);
    StateColumn.AXIS_STATISTICS.write(out, squares);
    StateColumn.INPUT_MEANS.write(out, means);
  }

  void restore(DataInput in, long steps) throws IOException {
    StateColumn.FIRST_MOMENT.read(in, first);
    StateColumn.SECOND_MOMENT.read(in, second);
    StateColumn.PRINCIPAL_AXES.read(in, bases);
    StateColumn.AXIS_STATISTICS.read(in, squares);
    StateColumn.INPUT_MEANS.read(in, means);
    seen = steps;
  }

  /** 主軸を求め直し、モーメントを新しい主軸の座標へ写す。 */
  void refresh() {
    var source = squares.toFloatArray();
    try (var solved = owner.create(solve(source))) {
      for (var g : groups) move(g, solved);
      solved.copyTo(bases);
    }
  }

  /** 1 つの組のモーメントを、新しい主軸の列 solved の座標へ写す。 */
  private void move(Group g, NDArray solved) {
    try (var scope = owner.newSubManager()) {
      var left = keep(scope, g.left(solved));
      var right = keep(scope, g.right(solved));
      var down = keep(scope, keep(scope, g.left.swapAxes(1, 2)).matMul(left));
      var across = keep(scope, keep(scope, g.right.swapAxes(1, 2)).matMul(right));
      var mean = g.view(scope, first);
      turn(scope, down, mean, across).copyTo(mean);
      // 二次モーメントは、軸ごとの二乗平均の積との比で写す。強い軸の値が、弱い軸の値と混ざって小さくなるのを防ぐ。二乗平均は、行列の中の平均に
      // 対する比で使う。平均は回しても変わらないので、割る時と掛ける時で打ち消し合う。
      var square = g.view(scope, second);
      var ratio =
          keep(
              scope,
              keep(scope, square.div(spread(scope, g.leftMean, g.left, 2)))
                  .div(spread(scope, g.rightMean, g.right, 1)));
      var moved = turn(scope, keep(scope, down.square()), ratio, keep(scope, across.square()));
      var rows = spread(scope, g.leftMean, left, 2);
      var columns = spread(scope, g.rightMean, right, 1);
      keep(scope, keep(scope, moved.mul(rows)).mul(columns)).copyTo(square);
    }
  }

  /**
   * 二乗平均の行列の、軸ごとの値を、その平均で割った物。{@value #LOW} より小さい値はそこまで上げる。axis は値を繰り返して使う方向。
   *
   * <p>勾配が長く来ない行列の二乗平均は 0 に近づく。割らずに使うと、二次モーメントとの比が単精度の範囲を越える。
   */
  private static NDArray spread(NDManager scope, NDArray mean, NDArray axes, int axis) {
    var each =
        keep(scope, keep(scope, keep(scope, mean.matMul(axes)).mul(axes)).sum(new int[] {1}));
    var size = keep(scope, keep(scope, each.mean(new int[] {1}, true)).maximum(1e-30));
    return keep(scope, keep(scope, keep(scope, each.div(size)).maximum(LOW)).expandDims(axis));
  }

  /** 今の二乗平均の主軸。並びは {@link #bases} と同じ。 */
  private float[] solve(float[] source) {
    float[] target = new float[source.length];
    synchronized (SOLVING) {
      sides.parallelStream()
          .forEach(side -> SymmetricAxes.solve(source, side.at, side.length, target));
    }
    return target;
  }

  /** 主軸の座標へ写す。 */
  private static NDArray turn(NDManager scope, NDArray left, NDArray x, NDArray right) {
    return keep(scope, keep(scope, keep(scope, left.swapAxes(1, 2)).matMul(x)).matMul(right));
  }

  private static NDArray keep(NDManager scope, NDArray x) {
    x.attach(scope);
    return x;
  }
}
