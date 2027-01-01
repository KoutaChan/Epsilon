package com.epsilon.prism.train.rank;

import com.epsilon.grp.GrpCheckpoint;
import com.epsilon.grp.GrpNetwork;
import com.epsilon.grp.GrpWorkspace;
import com.epsilon.grp.RankPermutations;
import com.epsilon.grp.train.GameRecord;
import com.epsilon.mahjong.rules.TableState;
import com.epsilon.mahjong.rules.Variant;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** いくつかの局末のモデルの確率を平均した見込み。重みは全てのスレッドで共有する。 */
public final class GrpEnsemble implements FinalRanks {

  private final List<GrpNetwork> networks;
  private final Variant variant;
  private final RankPermutations order;
  private final ThreadLocal<Work> work;

  /** 1 スレッド分の作業領域。使い終えた見込みと一緒に捨てられるよう、見込みを指さない。 */
  private static final class Work {
    final List<GrpWorkspace> workspaces;
    final double[] permutations;
    final double[] ranks;

    Work(List<GrpNetwork> networks, RankPermutations order) {
      workspaces = networks.stream().map(network -> GrpWorkspace.of(network.shape())).toList();
      permutations = new double[order.count()];
      int seats = order.variant().seats();
      ranks = new double[seats * seats];
    }
  }

  public GrpEnsemble(List<GrpNetwork> networks) {
    this.networks = List.copyOf(networks);
    variant = networks.getFirst().variant();
    RankPermutations permutations = RankPermutations.of(variant);
    order = permutations;
    List<GrpNetwork> shared = this.networks;
    work = ThreadLocal.withInitial(() -> new Work(shared, permutations));
  }

  /** directory の中にある、モデルごとのチェックポイントを全て読む。 */
  public static GrpEnsemble read(Path directory, Variant variant) throws IOException {
    var networks = new ArrayList<GrpNetwork>();
    try (var children = Files.list(directory)) {
      for (Path path : children.filter(Files::isDirectory).sorted().toList()) {
        GrpNetwork network = GrpCheckpoint.read(path);
        if (network.variant() != variant) {
          throw new IOException("Expected a trained rank model of " + variant + " in " + path);
        }
        networks.add(network);
      }
    }
    if (networks.isEmpty()) throw new IOException("There is no rank model in " + directory);
    return new GrpEnsemble(networks);
  }

  /** モデルごとのチェックポイントを、directory の中に書く。 */
  public void write(Path directory) throws IOException {
    for (int k = 0; k < networks.size(); k++) {
      GrpCheckpoint.write(networks.get(k), directory.resolve(Integer.toString(k)));
    }
  }

  public List<GrpNetwork> networks() {
    return networks;
  }

  @Override
  public double[] ranks(TableState next) {
    Work work = this.work.get();
    var result = new double[work.ranks.length];
    for (int k = 0; k < networks.size(); k++) {
      networks.get(k).permutations(next, work.workspaces.get(k), work.permutations);
      order.marginals(work.permutations, next.dealer(), work.ranks);
      for (int i = 0; i < result.length; i++) result[i] += work.ranks[i] / networks.size();
    }
    return result;
  }

  /** 半荘の途中の局末ごとに、実際の順位の並びに付けた確率の対数を取り、符号を替えて足した物。 */
  double loss(GameRecord game) {
    Work work = this.work.get();
    double sum = 0;
    for (int end = 0; end < game.handEnds().size(); end++) {
      double probability = 0;
      for (int k = 0; k < networks.size(); k++) {
        networks
            .get(k)
            .permutations(game.handEnds().get(end), work.workspaces.get(k), work.permutations);
        probability += work.permutations[game.realizedPermutation(end)] / networks.size();
      }
      sum -= Math.log(probability);
    }
    return sum;
  }
}
