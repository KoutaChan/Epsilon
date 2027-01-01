package com.epsilon.prism.play;

import com.epsilon.agent.policy.ModelFamily;
import com.epsilon.agent.policy.Policy;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.inference.PrismPolicy;
import com.epsilon.prism.model.ModelHeader;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Optional;

/** PRISM の方策を開く。チェックポイントは、{@link PolicyCheckpoint} のディレクトリ。 */
public final class PrismFamily implements ModelFamily {

  @Override
  public Series series() {
    return Series.PRISM;
  }

  @Override
  public Policy open(
      Path checkpoint, Variant variant, PolicyOptions options, NetworkRuntime runtime)
      throws IOException {
    return PrismPolicy.open(checkpoint, variant, options, runtime);
  }

  @Override
  public Optional<RankReward> reward(Path checkpoint) throws IOException {
    return Optional.ofNullable(ModelHeader.read(new PolicyCheckpoint(checkpoint).model()).reward());
  }
}
