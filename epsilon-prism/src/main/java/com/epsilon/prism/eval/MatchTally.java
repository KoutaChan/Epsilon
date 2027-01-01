package com.epsilon.prism.eval;

import com.epsilon.agent.eval.PlayStats;
import com.epsilon.agent.eval.WallMean;
import com.epsilon.agent.eval.WallSink;
import com.epsilon.mahjong.rules.Placement;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** 牌山ごとの成績を集める。並べて打つ卓が、それぞれのスレッドから渡す。 */
final class MatchTally implements WallSink {

  private static final Logger log = LoggerFactory.getLogger(MatchTally.class);

  /** 途中の進みをログに書く回数。 */
  private static final int REPORTS = 10;

  private final MatchPlan plan;

  /** 牌山の中の半荘ごと・席ごとの打ち手（0 が候補、1 が相手）。 */
  private final int[][] playerOfSeat;

  /** 牌山ごとの、候補 − 相手。 */
  private final double[] rank, points;

  /** 打ち手ごと・順位ごとの席の数。 */
  private final long[][] places;

  private final PlayStats play = new PlayStats(2);
  private int finished;
  private volatile boolean stopped;

  MatchTally(MatchPlan plan) {
    this.plan = plan;
    int seats = plan.variant().seats();
    playerOfSeat = new int[plan.gamesPerWall()][seats];
    for (int game = 0; game < playerOfSeat.length; game++) {
      plan.split().slotsOf(game, playerOfSeat[game]);
    }
    rank = new double[plan.walls()];
    points = new double[plan.walls()];
    places = new long[2][seats];
  }

  @Override
  public synchronized boolean accept(long wall, int[][] scores, PlayStats[] stats) {
    int seats = plan.variant().seats();
    int[][] taken = new int[2][seats];
    for (int game = 0; game < scores.length; game++) {
      for (int seat = 0; seat < seats; seat++) {
        taken[playerOfSeat[game][seat]][Placement.rank(scores[game], seat)]++;
      }
      play.add(stats[game]);
    }
    int index = (int) (wall - plan.firstWall());
    for (int place = 0; place < seats; place++) {
      double gap = share(taken, 0, place) - share(taken, 1, place);
      rank[index] += (place + 1) * gap;
      if (plan.scored()) points[index] += plan.points().get(place) * gap;
      places[0][place] += taken[0][place];
      places[1][place] += taken[1][place];
    }
    finished++;
    if (reports(finished) != reports(finished - 1)) {
      log.info("Match progress: walls={}/{}", finished, plan.walls());
    }
    return true;
  }

  /** 1 つの牌山で、打ち手の席がその順位だった割合。 */
  private double share(int[][] taken, int player, int place) {
    return (double) taken[player][place] / (plan.gamesPerWall() * plan.split().seatsOf(player));
  }

  private long reports(int walls) {
    return (long) walls * REPORTS / plan.walls();
  }

  /** 新しい牌山を始めさせない。 */
  void stop() {
    stopped = true;
  }

  @Override
  public boolean stopped() {
    return stopped;
  }

  /** 全ての牌山を受け取った後の成績。 */
  MatchResult result() {
    return new MatchResult(plan, side(0), side(1), gap(rank), plan.scored() ? gap(points) : null);
  }

  private MatchResult.Side side(int player) {
    long seats = 0;
    for (long count : places[player]) seats += count;
    double[] shares = new double[places[player].length];
    double meanRank = 0, meanPoints = 0;
    for (int place = 0; place < shares.length; place++) {
      shares[place] = (double) places[player][place] / seats;
      meanRank += (place + 1) * shares[place];
      if (plan.scored()) meanPoints += plan.points().get(place) * shares[place];
    }
    return new MatchResult.Side(meanRank, meanPoints, shares, play.rates(player));
  }

  private static MatchResult.Gap gap(double[] walls) {
    var mean = new WallMean();
    for (double value : walls) mean.add(value);
    return new MatchResult.Gap(mean.mean(), mean.error());
  }
}
