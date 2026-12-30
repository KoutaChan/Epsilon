package com.epsilon.reviewer.scenario;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;

/**
 * もしもで評価し直す 1 つの判断。
 *
 * @param round 文書の {@code rounds} の何番目か
 * @param eventIndex 判断の結果として起きた手順の位置（文書の全体を通した番号）
 * @param seat 判断する席
 * @param call 応答の判断で鳴いたとするチー・ポンの行動の番号。鳴かなければ null
 */
public record ScenarioQuery(
    int round, int eventIndex, int seat, ScenarioEdits edits, Integer call) {
  /** @throws ReviewerException invalid_request */
  public ScenarioQuery {
    if (edits == null) throw invalid("edits is required.");
    if (round < 0 || eventIndex < 0) throw invalid("round and eventIndex must not be negative.");
  }

  /** @param seats 牌譜の席の数 */
  void requireSeat(int seats) {
    if (seat < 0 || seat >= seats) throw invalid("seat must be between 0 and " + (seats - 1) + ".");
  }

  private static ReviewerException invalid(String message) {
    return new ReviewerException(ErrorCode.INVALID_REQUEST, message);
  }
}
