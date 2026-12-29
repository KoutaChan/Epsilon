package com.epsilon.reviewer.record;

import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.io.RecordFiles;
import com.epsilon.mahjong.record.RecordedGame;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.ReplayDriver;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.document.RecordSummary;
import com.epsilon.reviewer.view.Step;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/** 全体を再生して、記録の手が合法で、局末が記録と合うことを確かめた牌譜。 */
public final class LoadedRecord {
  /** 牌譜を読むときに渡す id。Reviewer は牌譜を id で区別しない。 */
  private static final String RECORD_ID = "reviewer";

  private final RecordedGame game;
  private final RecordSummary summary;

  /** 局ごとの最初の手順の位置。最後に、対局の終わりの手順の位置を足す。 */
  private final int[] firstSteps;

  private LoadedRecord(RecordedGame game) {
    this.game = game;
    List<RecordedRound> rounds = game.rounds();
    summary =
        new RecordSummary(
            game.meta().source().name().toLowerCase(Locale.ROOT),
            game.meta().names(),
            Arrays.stream(game.finalScores()).boxed().toList(),
            rounds.size());
    firstSteps = new int[rounds.size() + 1];
    for (int round = 0; round < rounds.size(); round++)
      firstSteps[round + 1] = firstSteps[round] + steps(rounds.get(round));
  }

  /** @throws IllegalArgumentException 読めない、再生できない、または再生の結果が記録と食い違う */
  public static LoadedRecord read(byte[] bytes) {
    RecordedGame game = RecordFiles.read(bytes, RECORD_ID);
    try {
      new ReplayDriver(game.variant()).replay(game, new RuleWorkspace(game.variant()));
    } catch (RuntimeException failure) {
      throw new IllegalArgumentException("Record replay failed: " + failure.getMessage(), failure);
    }
    return new LoadedRecord(game);
  }

  public RecordSummary summary() {
    return summary;
  }

  public Variant variant() {
    return game.variant();
  }

  public List<RecordedRound> rounds() {
    return game.rounds();
  }

  /** 解析結果の文書で、局の始まりの手順の位置（文書の全体を通した 0 からの番号）。 */
  public int firstStep(int round) {
    return firstSteps[round];
  }

  /** 解析結果の文書の手順の数。 */
  public int stepCount() {
    return firstSteps[firstSteps.length - 1] + 1;
  }

  /** 局の始まり、イベント、結果（和了なら和了ごとに 1 つ）、局の終わりを合わせた手順の数。 */
  private static int steps(RecordedRound round) {
    int results = round.result().win() ? round.result().wins().size() : 1;
    return 2 + results + round.events().stream().mapToInt(Step::count).sum();
  }
}
