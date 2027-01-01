package com.epsilon.prism.train.learn;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.mahjong.action.Action.Type;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.Wall;
import com.epsilon.mahjong.rules.RoundFixtures;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Finish;
import com.epsilon.prism.train.compare.Kind;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;

/** 実際の卓の判断に、先頭の手ほど上位で終わる教師を付ける。 */
final class Examples {
  static final UpdateSettings.Adam ADAM = new UpdateSettings.Adam(.9, .998, 1.6e-7, 512);
  static final UpdateSettings.Rates RATES =
      new UpdateSettings.Rates(.00048, .00144, .00072, .000432, 15, 8, 1.1, 2);
  static final ObjectiveSettings OBJECTIVE =
      new ObjectiveSettings(.07, 1.5, .072, .25, .067, 0, 1, 0);

  private Examples() {}

  static UpdateSettings update(int rows, int bundle, int streams) {
    return new UpdateSettings(rows, bundle, streams, RATES, ADAM);
  }

  static List<Comparison> rows(Variant variant) {
    var batch = new SmallModel(variant, SmallModel.published(1)).decisions();
    return IntStream.range(0, batch.size())
        .mapToObj(
            i -> {
              int start = batch.start(i);
              var words = Arrays.copyOfRange(batch.words(), start, start + batch.longs(i));
              var view = new Observation(variant).bind(words, 0);
              return compare(view, words, (byte) 0, (byte) (view.legalActions() - 1));
            })
        .toList();
  }

  /**
   * 立直と和了の両方を持つ行を先に置き、応答と河のある手番も混ぜる。同じ牌の手出しとツモ切りは値がほぼ同じで、手番のゲートの基準が丸めで入れ替わるので、最初の
   * 行のツモは手に無い牌にする。
   */
  static List<Comparison> gradientRows(Variant variant) {
    var rows = new ArrayList<Comparison>();
    var words = firstTurn(variant, 0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33);
    var view = new Observation(variant).bind(words, 0);
    byte win = -1;
    byte riichi = -1;
    for (byte i = 0; i < view.legalActions(); i++) {
      if (view.action(i).type() == Type.TSUMO_AGARI) win = i;
      if (view.action(i).type() == Type.RIICHI_DAHAI) riichi = i;
    }
    rows.add(compare(view, words, win, riichi));
    rows.addAll(rows(variant));
    return rows;
  }

  static Comparison compare(Observation view, long[] words, byte... actions) {
    int seats = view.variant().seats();
    var ranks = new float[seats * actions.length];
    var finishes = new byte[Finish.QUESTIONS * actions.length];
    for (int i = 0; i < actions.length; i++) {
      ranks[i * seats + (i == 0 ? 0 : seats - 1)] = 1;
      Arrays.fill(finishes, i * Finish.QUESTIONS, (i + 1) * Finish.QUESTIONS, (byte) (i % 2));
    }
    return new Comparison(
        words,
        view.legalActions(),
        view.publicEvents(),
        Kind.of(view),
        0,
        1,
        actions,
        ranks,
        finishes);
  }

  /** 親の配牌と最初のツモを指定して観測を作る。 */
  static long[] firstTurn(Variant rule, int... tiles) {
    var wall = IntStream.range(0, rule.tiles().size()).map(rule.tiles()::physicalId).toArray();
    var copies = new int[Tiles.KINDS];
    for (int i = 0; i < tiles.length; i++) {
      int at = i == 13 ? Wall.livePosition(rule, 0) : Wall.dealtPosition(rule, 0, i);
      int id = Tiles.physicalId(tiles[i], copies[tiles[i]]++);
      int from = 0;
      while (wall[from] != id) from++;
      wall[from] = wall[at];
      wall[at] = id;
    }
    var engine = new Engine(rule);
    engine.startRecordedRound(RoundFixtures.first(rule), wall);
    if (engine.advance(new RuleWorkspace(rule)) != Boundary.DECISIONS) throw new AssertionError();
    var batch = new ObservationBatch(rule, 256);
    new ObservationWriter(rule).capture(engine.view(0), engine.decisions(), 0, batch);
    return Arrays.copyOf(batch.words(), batch.longs(0));
  }
}
