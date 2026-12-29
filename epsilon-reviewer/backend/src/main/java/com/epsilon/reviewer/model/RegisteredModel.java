package com.epsilon.reviewer.model;

import com.epsilon.agent.checkpoint.CheckpointFiles;
import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.policy.ModelFamily;
import com.epsilon.agent.policy.Policy;
import com.epsilon.agent.policy.Series;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * カタログに載せたモデル 1 つ。起動時のチェックポイントのフィンガープリントを覚えておき、開くときに同じであることを確かめる。違っていれば、以後
 * 使えないモデルになる。
 */
final class RegisteredModel {
  private static final Logger LOG = LoggerFactory.getLogger(RegisteredModel.class);

  private final ModelsFile.Model declared;
  private final Path checkpoint;
  private final ModelFamily family;
  private final Fingerprint fingerprint;
  private final RankReward reward;
  private volatile boolean available;

  /** sha256 を確かめ終えたか。確かめるのは、初めて開くときだけ。 */
  private boolean verified;

  /** @param base チェックポイントの相対パスの起点 */
  RegisteredModel(ModelsFile.Model declared, Path base, ModelFamilies families) {
    this.declared = declared;
    checkpoint =
        declared.checkpoint() == null ? null : base.resolve(declared.checkpoint()).normalize();
    family = families.find(Series.ofId(declared.series())).orElse(null);
    Fingerprint found = null;
    RankReward learned = null;
    available = family != null;
    if (family == null)
      LOG.warn("Model {} has no model family for series {}.", key(), declared.series());
    else if (checkpoint != null)
      try {
        found = Fingerprint.of(checkpoint);
        if (declared.valued()) learned = family.reward(checkpoint).orElse(null);
      } catch (IOException | RuntimeException failure) {
        LOG.warn("Model {} has an unreadable checkpoint: {}", key(), failure.toString());
        available = false;
      }
    fingerprint = found;
    reward = learned != null ? learned : written();
  }

  ModelKey key() {
    return declared.key();
  }

  ModelsFile.Model declared() {
    return declared;
  }

  boolean available() {
    return available;
  }

  /** モデルが学んだ最終順位の報酬。チェックポイントが持つ報酬か、無ければ models.json に書いた報酬。どちらも無ければ null。 */
  RankReward reward() {
    return reward;
  }

  /** models.json に書いた報酬が、チェックポイントの持つ報酬と違うか。 */
  boolean rewardConflicts() {
    return written() != null && !written().equals(reward);
  }

  private RankReward written() {
    return declared.reward() == null ? null : declared.reward().value();
  }

  /** @throws ReviewerException model_unavailable */
  synchronized Policy open() {
    if (!available) throw new ReviewerException(ErrorCode.MODEL_UNAVAILABLE);
    try {
      if (checkpoint != null) verify();
      long started = System.nanoTime();
      Policy policy = family.open(checkpoint, declared.variant(), declared.options().policy());
      LOG.info("Opened model {} in {} ms.", key(), (System.nanoTime() - started) / 1_000_000);
      return policy;
    } catch (ReviewerException refused) {
      throw refused;
    } catch (IOException | RuntimeException | LinkageError failure) {
      LOG.warn("Could not open the model {}.", key(), failure);
      throw new ReviewerException(ErrorCode.MODEL_UNAVAILABLE);
    }
  }

  private void verify() throws IOException, UncheckedIOException {
    boolean same = Fingerprint.of(checkpoint).equals(fingerprint);
    if (same && declared.sha256() != null && !verified)
      verified = same = CheckpointFiles.sha256(checkpoint).equals(declared.sha256());
    if (same) return;
    available = false;
    LOG.warn("Model {} changed after it was registered.", key());
    throw new ReviewerException(
        ErrorCode.MODEL_UNAVAILABLE, "The checkpoint changed after it was registered.");
  }
}
