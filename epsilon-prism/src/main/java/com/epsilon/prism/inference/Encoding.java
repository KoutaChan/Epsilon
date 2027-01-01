package com.epsilon.prism.inference;

import com.epsilon.agent.observe.Observation;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.Tokenizer;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.IntFunction;

/**
 * 1 つの要求を、順伝播ごとの入力に書き、出力から答えを書く作業領域。{@link EncodingPool} が使い回す。
 *
 * <p>{@link #begin} の後、{@link #load}・{@link #pack}・{@link #write} の順に進める。load と write は、判断の範囲を分けて、何本かの
 * スレッドから同時に呼んでよい。
 */
final class Encoding {

  /**
   * 1 回の順伝播の入力。
   *
   * @param batch 入力
   * @param first 最初の行の、詰めた順の番号
   */
  record Part(HostBatch batch, int first) {}

  private final InputFormat format;
  private final int budget;
  private final IntFunction<ByteBuffer> memory;
  private final MoveChooser chooser;

  /** {@link #parts} の順に使い回す入力の置き場。 */
  private final List<HostBatch> batches = new ArrayList<>();

  private final List<Part> parts = new ArrayList<>();
  private Request request;
  private int rows;

  /** 判断ごとの読み手。 */
  private Observation[] observations = {};

  /** 詰めた順の判断。上位 32 ビットがトークンの数、下位 32 ビットが判断の番号。 */
  private long[] order = {};

  /**
   * @param budget 1 回の順伝播のトークンの数の上限。最も長い行の長さに、ほかの行もそろえて数える
   * @param memory バイト数から、入力を置くバッファを作る関数
   */
  Encoding(InputFormat format, int budget, IntFunction<ByteBuffer> memory) {
    this.format = format;
    this.budget = budget;
    this.memory = memory;
    chooser = new MoveChooser(format);
  }

  /** 要求を受け取る。前の要求の入力は使えなくなる。 */
  void begin(Request request) {
    this.request = request;
    rows = request.decisions().size();
    if (rows == 0) throw new IllegalArgumentException("The request has no decisions");
    parts.clear();
    int readers = observations.length;
    if (readers >= rows) return;
    observations = Arrays.copyOf(observations, rows);
    for (int row = readers; row < rows; row++)
      observations[row] = new Observation(format.variant());
    order = new long[rows];
  }

  /** 要求の判断と答えの置き場への参照を外す。 */
  void end() {
    request = null;
    for (Observation observation : observations) observation.unbind();
  }

  /** 判断の数。 */
  int rows() {
    return rows;
  }

  /** 順伝播ごとの入力。 */
  List<Part> parts() {
    return parts;
  }

  /** 全ての入力の、手の数。 */
  int actions() {
    int actions = 0;
    for (Part part : parts) actions += part.batch().plan().count(Axis.ACTION);
    return actions;
  }

  /** 範囲の判断を読む。 */
  void load(int from, int to) {
    for (int row = from; row < to; row++) {
      Observation o = observations[row].bind(request.decisions(), row);
      order[row] = (long) (format.fixedTokens() + o.publicEvents()) << Integer.SIZE | row;
    }
  }

  /** 判断を入力に分ける。1 つに入りきらなければ、長さのそろった判断をまとめるために、短い順に詰める。 */
  void pack() {
    fill();
    if (parts.size() > 1) {
      Arrays.sort(order, 0, rows);
      fill();
    }
    for (Part part : parts) part.batch().plan().seal();
  }

  private void fill() {
    parts.clear();
    HostBatch batch = null;
    int first = 0;
    int widest = 0;
    for (int position = 0; position < rows; position++) {
      Observation o = decision(position);
      int tokens = (int) (order[position] >>> Integer.SIZE);
      widest = Math.max(widest, tokens);
      if (batch == null
          || (long) (position - first + 1) * widest > budget
          || batch.plan().add(o) < 0) {
        batch = next(rows - position);
        first = position;
        widest = tokens;
        parts.add(new Part(batch, first));
        if (batch.plan().add(o) < 0) throw new AssertionError("An empty batch holds any row");
      }
    }
  }

  /** 次の入力の置き場を空にして返す。残りの判断が入る大きさが無ければ作り直す。 */
  private HostBatch next(int remaining) {
    int limit = Math.min(remaining, budget / format.fixedTokens());
    int index = parts.size();
    HostBatch batch = index < batches.size() ? batches.get(index) : null;
    if (batch == null || batch.plan().capacity().rows() < capacity(limit).rows()) {
      var capacity = capacity(Integer.highestOneBit(2 * limit - 1)); // 2 の累乗に切り上げる
      batch = new HostBatch(format, capacity, memory.apply(BatchPlan.maxBytes(format, capacity)));
      if (index < batches.size()) batches.set(index, batch);
      else batches.add(batch);
    }
    batch.plan().clear();
    return batch;
  }

  private BatchPlan.Capacity capacity(int rows) {
    return BatchPlan.Capacity.of(format, rows);
  }

  /** 詰めた順の範囲の行を、入力に書く。 */
  void write(int from, int to, Tokenizer tokenizer) {
    for (Part part : parts) {
      int end = Math.min(to, part.first() + part.batch().plan().rows());
      for (int position = Math.max(from, part.first()); position < end; position++) {
        tokenizer.write(decision(position), part.batch(), position - part.first());
      }
    }
  }

  private Observation decision(int position) {
    return observations[(int) order[position]];
  }

  /**
   * 並べたネットワークの価値を平均し、判断ごとに答えを書く。
   *
   * @param output 価値。入力ごとに [ネットワーク][手] を続けたもの
   */
  void answer(FloatBuffer output, int networks) {
    int first = 0;
    for (Part part : parts) {
      BatchPlan plan = part.batch().plan();
      int actions = plan.count(Axis.ACTION);
      for (int row = 0; row < plan.rows(); row++) {
        float[] values = new float[plan.actions(row)];
        for (int action = 0; action < values.length; action++) {
          int at = first + plan.firstAction(row) + action;
          double sum = 0;
          for (int network = 0; network < networks; network++) {
            sum += output.get(network * actions + at);
          }
          values[action] = (float) (sum / networks);
        }
        int decision = (int) order[part.first() + row];
        request.chosen()[decision] =
            chooser.choose(observations[decision], values, request.agariMode());
        if (request.values() != null) request.values()[decision] = values;
      }
      first += networks * actions;
    }
  }
}
