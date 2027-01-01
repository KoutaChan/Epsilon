package com.epsilon.agent.play;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;

/**
 * 1 つの判断について、席の打ち手に出す問い合わせ。出す側が自分のスレッドで取り込んだ記録 O を、O のバッチとその中の番号で指す。打ち手は
 * O だけを読み、局面には触れない。バッチは出す側が持ち、答えが返るまで使い直さない。
 *
 * <p>打ち手は完了を知らせる前に分布 {@link #sigma} を書き、知らせを受けたスレッドが読む。
 */
public final class Query {
  final Run owner;
  private final int seat;
  private final int[] legal;
  private final int admission;
  private final ObservationBatch records;
  private final int record;

  /** 打つ分布（合法手の順）。少なくとも 1 つの手に正の重みを付ける。 */
  public float[] sigma;

  /**
   * @param owner 問い合わせを出した半荘
   * @param admission 受付の区分（{@link TableSeat#admission}）
   * @param records O のバッチ
   * @param record バッチの中の O の番号
   * @param observation 同じ O に付けたリーダー。席と合法手をここからコピーする
   */
  public Query(
      Run owner, int admission, ObservationBatch records, int record, Observation observation) {
    this.owner = owner;
    this.admission = admission;
    this.records = records;
    this.record = record;
    seat = observation.observer();
    legal = new int[observation.legalActions()];
    for (int action = 0; action < legal.length; action++) {
      legal[action] = observation.action(action).code();
    }
  }

  /** 半荘の牌山の番号。 */
  public long wall() {
    return owner.game.wall();
  }

  int seat() {
    return seat;
  }

  /** 合法手の行動の番号（O の並び順）。呼び出し側は書き換えない。 */
  int[] legal() {
    return legal;
  }

  public int legalCount() {
    return legal.length;
  }

  int admission() {
    return admission;
  }

  /** O が入った配列。バッチが伸びると別の配列に替わるので、使うたびに取り直す。 */
  public long[] recordWords() {
    return records.words();
  }

  /** {@link #recordWords} の中で O が始まる位置。 */
  public int recordBase() {
    return records.start(record);
  }

  /** リーダーをこの問い合わせの O に付けて返す。 */
  public Observation bind(Observation reader) {
    return reader.bind(records, record);
  }
}
