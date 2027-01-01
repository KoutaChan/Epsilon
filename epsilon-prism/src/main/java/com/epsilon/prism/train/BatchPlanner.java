package com.epsilon.prism.train;

import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.SpreadModel;
import com.epsilon.prism.train.learn.Learner;
import com.epsilon.prism.train.replay.Draw;
import com.epsilon.prism.train.replay.ReplayBuffer;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.stream.IntStream;

/**
 * 置き場から引いた比較に重みを付け、更新に使う順の入力にする。
 *
 * <p>何歩かを先に用意して、GPU を待たせない。引く比較と重みは、用意の速さに依らない。
 *
 * @param <S> 1 本のネットワークが 1 歩で読む入力
 */
final class BatchPlanner<S> implements AutoCloseable {

  /** 1 度に引く歩の数。 */
  static final int BLOCK = 8;

  /** 引いた歩がこの数まで減ったら、次を引く。 */
  private static final int LOW = 3;

  /** 入力を先に用意しておく歩の数。 */
  private static final int AHEAD = 5;

  /** 1 歩の比較を入力に直す処理。複数のスレッドから呼ぶ。 */
  @FunctionalInterface
  interface Encoder<S> {
    S encode(List<Comparison> rows, boolean[] fresh, float[] weights, double finish);
  }

  /** 1 本のネットワークが引いた比較と、損失に掛ける重み。 */
  private record Weighted(Draw draw, float[] weights) {}

  /**
   * まだ入力にしていない 1 歩。
   *
   * @param draws ネットワークごとの、この歩を含む比較の列
   * @param from 列の中の、この歩の始まり
   */
  private record Drawn(List<CompletableFuture<Weighted>> draws, int from, double finish) {}

  private final ReplayBuffer buffer;
  private final Schedule schedule;
  private final TrainingSettings settings;
  private final Encoder<S> encoder;
  private final int rows;

  /** ネットワークごとの、重みを決める見積もり。ほかのネットワークが先に読んだ結果が、これから読む比較の重みに入らないように分ける。 */
  private final List<SpreadModel> spreads;

  /** ネットワークと同じ数のスレッド。どの歩も、その比較を引く仕事より後に頼むので、引き終わるのを待って止まる事は無い。 */
  private final ExecutorService workers;

  private final Queue<Drawn> drawn = new ArrayDeque<>();

  /** 用意した歩と、用意している歩の、ネットワークごとの入力。 */
  private final Queue<List<CompletableFuture<S>>> ready = new ArrayDeque<>();

  BatchPlanner(
      ReplayBuffer buffer, Schedule schedule, TrainingSettings settings, Encoder<S> encoder) {
    this.buffer = buffer;
    this.schedule = schedule;
    this.settings = settings;
    this.encoder = encoder;
    rows = settings.update().rows();
    int networks = settings.network().networks();
    double[] utilities = settings.reward().reward().utilities();
    spreads =
        IntStream.range(0, networks)
            .mapToObj(k -> new SpreadModel(settings.variant(), utilities, settings.seed() + k))
            .toList();
    workers =
        Executors.newFixedThreadPool(
            networks, Thread.ofPlatform().daemon().name("batches-", 0).factory());
  }

  /** 同時に置く入力が使う、ダイレクトバッファの大きさの上限（バイト）。渡したばかりの歩の分も数える。 */
  static long inputBytes(TrainingSettings settings) {
    long step = Learner.inputBytes(settings.header().format(), settings.update());
    return (AHEAD + 1) * settings.network().networks() * step;
  }

  /** 次の歩を引く頃合いか。 */
  boolean low() {
    return drawn.size() + ready.size() <= LOW;
  }

  /** 引いた歩を全て渡したか。 */
  boolean isEmpty() {
    return ready.isEmpty();
  }

  /** 今の置き場から引ければ、次の何歩かの用意を始める。学習を終える行数より先は引かない。 */
  void fill() throws IOException {
    long start = buffer.clock();
    int count = schedule.steps(start, BLOCK) * rows;
    if (count == 0 || buffer.available(count, count) < count) return;
    List<CompletableFuture<Weighted>> draws =
        buffer.draw(count, settings.seed(), workers, this::weigh);
    for (int from = 0; from < count; from += rows) {
      drawn.add(new Drawn(draws, from, settings.objective().finish(start + from)));
    }
    prepare();
  }

  /** 入力は大きいので、決まった数の歩だけを先に用意する。 */
  private void prepare() {
    while (ready.size() < AHEAD && !drawn.isEmpty()) {
      Drawn step = drawn.remove();
      ready.add(
          step.draws.stream()
              .map(
                  draw ->
                      CompletableFuture.supplyAsync(
                          () -> encode(draw.join(), step.from, step.finish), workers))
              .toList());
    }
  }

  /** 重みは、これから学ぶ比較の結果を見る前の見積もりで決める。 */
  private Weighted weigh(int network, Draw draw) {
    SpreadModel spread = spreads.get(network);
    float[] weights = spread.weights(draw.rows(), settings.objective().balance());
    var fresh = new ArrayList<Comparison>();
    for (int i = 0; i < draw.rows().length; i++) {
      if (draw.fresh()[i]) fresh.add(draw.rows()[i]);
    }
    spread.learn(fresh);
    return new Weighted(draw, weights);
  }

  private S encode(Weighted weighted, int from, double finish) {
    int to = from + rows;
    Draw draw = weighted.draw;
    return encoder.encode(
        Arrays.asList(draw.rows()).subList(from, to),
        Arrays.copyOfRange(draw.fresh(), from, to),
        Arrays.copyOfRange(weighted.weights, from, to),
        finish);
  }

  /** 次の 1 歩の、ネットワークごとの入力。用意が済むまで待つ。 */
  List<S> take() {
    List<CompletableFuture<S>> step = ready.remove();
    prepare();
    return step.stream().map(CompletableFuture::join).toList();
  }

  /** 続きから同じ比較を同じ重みで読むための状態を書く。引いた歩を全て渡した後に呼ぶ。 */
  void save(DataOutput out) throws IOException {
    for (SpreadModel spread : spreads) spread.save(out);
    buffer.save(out);
  }

  void restore(DataInput in) throws IOException {
    for (SpreadModel spread : spreads) spread.restore(in);
    buffer.restore(in);
  }

  /** 用意している歩を捨てて止める。 */
  @Override
  public void close() {
    workers.shutdownNow();
    workers.close();
  }
}
