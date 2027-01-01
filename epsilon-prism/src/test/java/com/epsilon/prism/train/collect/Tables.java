package com.epsilon.prism.train.collect;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Settings;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.mahjong.rules.TableState;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.util.SeedMixer;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;
import java.util.stream.LongStream;

/** 牌山ごとの試験に使う、観測からだけで決まる方策と局末の見込み。 */
final class Tables {
  private Tables() {}

  static CollectSettings settings(int workers, int tables, int games, String text) {
    var layer =
        Layer.parse(
            "test",
            Layer.Source.FILE,
            """
            [collect]
            workers = %d
            tables = %d
            games = %d
            %s
            """
                .formatted(workers, tables, games, text));
    return Settings.section(CollectSettings.class, "collect", List.of(layer)).value();
  }

  static RankReward reward(Variant variant) {
    int seats = variant.seats();
    var ranks = IntStream.range(0, seats).mapToObj(i -> (seats - 1) / 2. - i).toList();
    return new RankReward(RewardUnit.RANK, (seats - 1) * .6, ranks);
  }

  static Progress progress(Variant variant, CollectSettings settings) {
    double[] utilities = reward(variant).utilities();
    return new Progress(new Sampler(variant, settings.worth(), .25, utilities, 42), utilities);
  }

  static double[] ranks(TableState next) {
    int seats = next.variant().seats();
    double[] result = new double[seats * seats];
    for (int seat = 0; seat < seats; seat++) {
      double chance = Math.clamp(next.score(seat) / 80000., .03, .7);
      for (int k = 0; k < seats; k++) {
        result[seats * seat + k] = next.rank(seat) == k ? chance : (1 - chance) / (seats - 1);
      }
    }
    return result;
  }

  static LongStream walls(int count) {
    return LongStream.range(0, count).map(i -> SeedMixer.derive(15, 7, i));
  }

  static Inference network(Variant variant) {
    return (words, learners, projection, answers) -> {
      var view = new Observation(variant);
      answers.clear(words.length);
      for (int i = 0; i < words.length; i++) {
        int n = view.bind(words[i], 0).legalActions();
        long seed = Arrays.hashCode(words[i]);
        int width = learners[i] ? Projection.INPUT : 0;
        var data = FloatBuffer.allocate(n * (1 + width));
        for (int a = 0; a < n; a++) {
          long key = SeedMixer.mix64(seed + 139 * a);
          data.put(a, (float) ((int) key * 0x1p-38));
          for (int k = 0; k < width; k++) {
            data.put(n + a * width + k, (float) ((int) SeedMixer.mix64(key + 19 * k) * 0x1p-31));
          }
        }
        answers.put(i, n, data, 0, n, width);
      }
    };
  }

  static SelfPlay play(Variant variant, CollectSettings settings, Progress progress, int games)
      throws Exception {
    var player = new SelfPlay(variant, settings, walls(games).iterator(), progress);
    player.play();
    return player;
  }
}
