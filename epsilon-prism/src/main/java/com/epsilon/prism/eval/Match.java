package com.epsilon.prism.eval;

import com.epsilon.agent.eval.Arena;
import com.epsilon.agent.eval.ArenaPlan;
import com.epsilon.agent.play.TableLoop;
import com.epsilon.agent.play.TableSettings;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.runtime.InferenceSettings;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.prism.Resources;
import com.epsilon.prism.play.Player;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.Executors;

/**
 * 2 つの打ち手の対戦。牌山ごとに、席の並びの全ての通りを 1 半荘ずつ打つので、どちらの打ち手にも同じ牌山と席が同じ割合で回る。牌山は
 * デバイスに等分して同時に打つ。成績は牌山の番号の順にまとめるので、デバイスの数では変わらない。
 */
public final class Match {

  private Match() {}

  /**
   * 対戦を打つ。
   *
   * @param inference 推論の設定。牌山・同時に進める半荘・スレッドの数まで、先頭からデバイスを使う
   * @param table 卓の設定。進行のスレッドと同時に進める半荘は、デバイスで分け合う
   */
  public static MatchResult play(
      MatchPlan plan,
      Player candidate,
      Player opponent,
      InferenceSettings inference,
      TableSettings table)
      throws IOException {
    int lanes = lanes(inference.devices().size(), plan.walls(), table);
    TableSettings share = share(table, lanes);
    var tally = new MatchTally(plan);
    try (var resources = new Resources()) {
      var runtime = resources.add(new NetworkRuntime(inference));
      List<Runnable> games = new ArrayList<>(lanes);
      for (int lane = 0; lane < lanes; lane++) {
        PolicyOptions options = PolicyOptions.of(inference, lane);
        int from = (int) ((long) plan.walls() * lane / lanes);
        int to = (int) ((long) plan.walls() * (lane + 1) / lanes);
        ArenaPlan walls =
            plan.arena(
                resources.add(candidate.open(plan.variant(), options, runtime)),
                resources.add(opponent.open(plan.variant(), options, runtime)),
                from,
                to - from);
        TableLoop loop = resources.add(new TableLoop(share));
        games.add(() -> Arena.play(loop, walls, tally, null));
      }
      playAll(games, tally);
    }
    return tally.result();
  }

  static int lanes(int devices, int walls, TableSettings table) {
    int capacity = Math.min(table.activeGames(), table.workers());
    if (capacity < 1) {
      throw new IllegalArgumentException("A match needs at least one active game and one worker");
    }
    return Math.min(Math.min(devices, walls), capacity);
  }

  private static TableSettings share(TableSettings table, int lanes) {
    return new TableSettings(
        table.activeGames() / lanes, table.workers() / lanes, table.batchWaitMicros());
  }

  /** 全ての卓を同時に打つ。どれかが失敗したら、ほかの卓も新しい牌山を始めずに終わる。 */
  private static void playAll(List<Runnable> games, MatchTally tally) {
    try (var threads = Executors.newFixedThreadPool(games.size())) {
      CompletableFuture<?>[] running = new CompletableFuture<?>[games.size()];
      for (int lane = 0; lane < running.length; lane++) {
        running[lane] =
            CompletableFuture.runAsync(games.get(lane), threads)
                .whenComplete(
                    (done, failure) -> {
                      if (failure != null) tally.stop();
                    });
      }
      CompletableFuture.allOf(running).join();
    } catch (CompletionException failure) {
      throw new IllegalStateException("The match failed", failure.getCause());
    }
  }
}
