package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import com.epsilon.agent.runtime.PinnedUploads;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Composition;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.model.HostColumns;
import com.epsilon.prism.model.Staging;
import com.epsilon.prism.model.TokenType;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Finish;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.stream.Stream;

/**
 * 学習の頭が読む、合法手と行の表と、比べた手の教師。ホストで作り、{@link #send} の後にデバイスの配列を読む。
 *
 * <p>頭の線形層の入力は、幅 H の区画に分けて並べる。1 つの区画には、混ぜて正規化した手の表現か、固定のトークンの状態を置く。並びは、打牌ごとの 1 つ、
 * ゲートごとの 3 つ（手・基準の手・局のトークン）、行ごとの局と各席（先頭のトークン）、比べた手ごとの 2 つ（手・局のトークン）の順。
 */
final class HeadIndex {
  private final HostColumns columns;
  private final int leading;

  int longest() {
    int events = 0;
    for (int r = 0; r < rows; r++) events = Math.max(events, row(r, RowColumn.EVENTS));
    return columns.format().fixedTokens() + events;
  }

  /** 1 行の合法手の数と、1 つの手の遷移の数の上限。1 つのウェーブが受け持つ。 */
  private static final int WAVE = 32;

  /** 区画の種類。値は native の SectionKind と同じ。 */
  private static final int DISCARD = 0;

  private static final int GATE = 1;
  private static final int FINISH = 2;
  private static final int STATE = 3;

  /**
   * 比べた手の教師。手は行の順に続けて並べ、行の中の先頭は、収集で選んだ手。
   *
   * @param counts 行ごとの、比べた手の数
   * @param actions 比べた手の、行の合法手の中の番号
   * @param weights 行ごとの、価値の目的関数に掛ける重みと、順位・終わり方の対数尤度に掛ける重み
   * @param utilities 比べた手の効用
   * @param outcomes 比べた手の、順位の分布 [手, 席]
   * @param finishes 比べた手の、終わり方の問いごとの答え [手, 問い]
   * @param classes 終わり方の問いごとの、区分の数
   * @param tallies 行ごとの、成績を足す組の番号
   */
  record Targets(
      int[] counts,
      int[] actions,
      float[] weights,
      float[] utilities,
      float[] outcomes,
      int[] finishes,
      int[] classes,
      int[] tallies) {
    static Targets of(
        InputFormat format,
        List<Comparison> rows,
        boolean[] fresh,
        float[] weights,
        double[] utilities) {
      int total = rows.stream().mapToInt(x -> x.actions().length).sum();
      int[] counts = new int[rows.size()];
      int[] tallies = new int[rows.size()];
      int[] actions = new int[total];
      int[] finishes = new int[Finish.QUESTIONS * total];
      float[] scales = new float[2 * rows.size()];
      float[] expected = new float[total];
      float[] outcomes = new float[format.seats() * total];
      int at = 0;
      for (int r = 0; r < rows.size(); r++) {
        var row = rows.get(r);
        counts[r] = row.actions().length;
        tallies[r] = fresh[r] ? 0 : 1;
        scales[2 * r] = weights[r] * row.multiplier();
        scales[2 * r + 1] = row.multiplier();
        System.arraycopy(row.ranks(), 0, outcomes, format.seats() * at, row.ranks().length);
        for (int i = 0; i < row.finishes().length; i++) {
          finishes[Finish.QUESTIONS * at + i] = row.finishes()[i];
        }
        for (int i = 0; i < counts[r]; i++, at++) {
          actions[at] = row.actions()[i];
          expected[at] = (float) row.utility(i, utilities);
        }
      }
      return new Targets(
          counts,
          actions,
          scales,
          expected,
          outcomes,
          finishes,
          Finish.of(format.variant()).classes(),
          tallies);
    }
  }

  /** 決まった幅の行を足していく INT32 の表。 */
  private static final class Table {
    private final int width;
    private int[] values = new int[1 << 12];
    private int size;

    Table(int width) {
      this.width = width;
    }

    void add(int... row) {
      assert row.length == width;
      if (size + width > values.length) values = Arrays.copyOf(values, 2 * values.length);
      System.arraycopy(row, 0, values, size, width);
      size += width;
    }

    int rows() {
      return size / width;
    }

    Staging.Section stage(Staging staging) {
      return staging.add(Arrays.copyOf(values, size), new Shape(rows(), width));
    }
  }

  final int rows;
  final int actions;
  final int transitions;

  /** 打牌・ゲート・比べた手・比べた手の遷移の数。 */
  final int discards;

  final int gates;
  final int compared;
  final int moved;

  /** 終わり方の問いごとの、区分の数。 */
  final int[] classes;

  private final Staging staging = new Staging();

  /** 送る表と教師。並びは native の HeadInputs と同じ。 */
  private final List<Staging.Section> sections;

  HeadIndex(HostColumns columns, Targets targets) {
    this.columns = columns;
    var format = columns.format();
    leading = TokenType.TILE.first(format);
    rows = columns.rows();
    actions = columns.actions();
    transitions = columns.transitions();
    classes = targets.classes();
    compared = targets.actions().length;
    var kinds = format.roles().stream().filter(ActionRole::gate).toList();
    int[] chosen = new int[compared];
    int[] place = new int[actions];
    locate(targets, chosen, place);
    var parts = new Table(4);
    var legal = new Table(6);
    // 行ごとの、打牌の遷移の始まりと数。どの行でも打牌は続けて並び、遷移を 1 つずつ持つ。
    int[] start = new int[rows];
    int[] length = new int[rows];
    int discards = 0;
    int gates = 0;
    int next = 0;
    for (int a = 0; a < actions; a++) {
      var role = role(a);
      int r = action(a, ActionColumn.ROW);
      int first = transition(a);
      int kind = 0;
      int unit = 0;
      if (first != next || count(a) < 1 || action(a, ActionColumn.REPRESENTATIVE) != a) {
        throw new IllegalArgumentException("Nonconsecutive transitions at action " + a);
      }
      next += count(a);
      if (role.composition() == Composition.DISCARD_VALUE) {
        if (length[r] == 0) start[r] = first;
        if (count(a) != 1 || first != start[r] + length[r]) {
          throw new IllegalArgumentException("Nonconsecutive discards at action " + a);
        }
        length[r]++;
        unit = discards++;
        parts.add(DISCARD, first, 1, -1);
      } else if (role.gate()) {
        kind = kinds.indexOf(role);
        unit = gates++;
      }
      boolean riichi = role.composition() == Composition.RIICHI_GATE;
      legal.add(
          role.composition().ordinal(),
          kind,
          unit,
          riichi ? action(a, ActionColumn.BASE) - first(r) : 0,
          place[a],
          first);
    }
    assert next == transitions;
    this.discards = discards;
    this.gates = gates;
    for (int a = 0; a < actions; a++) {
      if (!role(a).gate()) continue;
      int r = action(a, ActionColumn.ROW);
      int base = action(a, ActionColumn.BASE);
      boolean turn = role(a).composition() == Composition.TURN_GATE;
      mix(parts, GATE, transition(a), count(a), -1);
      // 手番のゲートは行の全ての打牌を、ほかは基準の手を、比べる相手にする。
      mix(parts, GATE, turn ? start[r] : transition(base), turn ? length[r] : 1, -1);
      state(parts, r, 0);
    }
    var heads = placement(parts, targets);
    var moves = new Table(1);
    for (int a : chosen) {
      mix(parts, FINISH, transition(a), count(a), moves.rows());
      state(parts, action(a, ActionColumn.ROW), 0);
      for (int t = 0; t < count(a); t++) moves.add(transition(a) + t);
    }
    moved = moves.rows();
    sections =
        Stream.concat(
                Stream.of(parts, legal, heads, moves).map(table -> table.stage(staging)),
                Stream.of(
                    staging.add(targets.finishes(), new Shape(compared, classes.length)),
                    staging.add(targets.weights(), new Shape(rows, 2)),
                    staging.add(targets.utilities(), new Shape(compared)),
                    staging.add(targets.outcomes(), new Shape(compared, format.seats()))))
            .toList();
  }

  /** 比べた手の通し番号から合法手の通し番号を引く表 chosen と、その逆の表 place を作る。 */
  private void locate(Targets targets, int[] chosen, int[] place) {
    Arrays.fill(place, -1);
    int c = 0;
    for (int r = 0; r < rows; r++) {
      int count = targets.counts()[r];
      int legal = row(r, RowColumn.ACTIONS);
      if (legal > WAVE) throw new IllegalArgumentException("Too many legal actions: " + legal);
      for (int i = 0; i < count; i++, c++) {
        chosen[c] = first(r) + Objects.checkIndex(targets.actions()[c], legal);
        place[chosen[c]] = c;
      }
    }
  }

  /** 局と席の状態を読む区画を足し、行ごとの手と教師の範囲を返す。 */
  private Table placement(Table parts, Targets targets) {
    var heads = new Table(7);
    int c = 0;
    for (int r = 0; r < rows; r++) {
      for (int token = 0; token < leading; token++) state(parts, r, token);
      heads.add(
          first(r),
          row(r, RowColumn.ACTIONS),
          c,
          targets.counts()[r],
          row(r, RowColumn.FIRST_TRANSITION),
          row(r, RowColumn.TRANSITIONS),
          targets.tallies()[r]);
      c += targets.counts()[r];
    }
    return heads;
  }

  /** 表と教師を同期で送る。 */
  void send(PinnedUploads uploads, NDManager manager) {
    staging.send(uploads, manager);
  }

  private int row(int row, RowColumn column) {
    return columns.row(row, column);
  }

  private int action(int action, ActionColumn column) {
    return columns.action(action, column);
  }

  private ActionRole role(int action) {
    return columns.format().roles().get(action(action, ActionColumn.ROLE));
  }

  /** 行の最初の合法手。 */
  private int first(int row) {
    return row(row, RowColumn.FIRST_ACTION);
  }

  /** 手の最初の遷移。 */
  private int transition(int action) {
    return action(action, ActionColumn.FIRST_TRANSITION);
  }

  /** 手の遷移の数。 */
  private int count(int action) {
    return action(action, ActionColumn.TRANSITIONS);
  }

  /** first から続く count 個の遷移を混ぜる区画を足す。member は、比べた手の遷移の一覧の中の始まりか -1。 */
  private static void mix(Table parts, int kind, int first, int count, int member) {
    if (count < 1 || count > WAVE) {
      throw new IllegalArgumentException("Invalid number of transitions: " + count);
    }
    parts.add(kind, first, count, member);
  }

  /** 先頭のトークンの状態を写す区画を足す。 */
  private void state(Table parts, int row, int token) {
    parts.add(STATE, row * columns.format().fixedTokens() + token, row * leading + token, -1);
  }

  /** 送った表（INT32）。native の HeadSection・HeadAction・HeadRow の表、比べた手の遷移の番号、終わり方の答えの順。 */
  List<NDArray> tables() {
    return sections.subList(0, 5).stream().map(Staging.Section::array).toList();
  }

  /** 送った教師（FP32）。行の重み、比べた手の効用、順位の分布の順。 */
  List<NDArray> targets() {
    return sections.subList(5, sections.size()).stream().map(Staging.Section::array).toList();
  }
}
