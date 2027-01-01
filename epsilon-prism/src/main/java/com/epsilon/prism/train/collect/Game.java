package com.epsilon.prism.train.collect;

import com.epsilon.grp.GrpState;
import com.epsilon.grp.train.GameRecord;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.DrawOrder;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.rules.Variant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** 本筋の半荘。東 1 局の次の卓から、各局の精算後の状態を並べる。 */
final class Game {
  final Engine engine;
  final long wall;
  private final List<GrpState> ends = new ArrayList<>();
  int decisions;

  Game(Variant variant, long wall) {
    this.wall = wall;
    engine = new Engine(variant);
    engine.startGame(wall, DrawOrder.SEAT_STREAMS);
  }

  int round() {
    return ends.size();
  }

  /** 半荘が続く時は null を返す。 */
  GameRecord finish(Boundary boundary, int count) {
    decisions = count;
    var next = engine.roundEnd().next();
    if (boundary != Boundary.GAME_END) {
      ends.add(GrpState.of(next));
      return null;
    }
    var scores = new int[next.variant().seats()];
    Arrays.setAll(scores, next::score);
    return new GameRecord(next.variant(), wall, ends, scores);
  }
}
