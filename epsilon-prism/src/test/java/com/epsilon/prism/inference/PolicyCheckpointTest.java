package com.epsilon.prism.inference;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.RunDirectory;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;
import com.epsilon.prism.model.SmallModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.annotations.Test;

/** 方策のディレクトリと、学習の run のディレクトリのどちらからも、打つ方策を見つける。 */
public final class PolicyCheckpointTest {

  @Test
  public void theShapeDeterminesWhetherAgariOrderCanBeSpecified() throws IOException {
    Path root = Files.createTempDirectory("prism-order");
    try {
      var policy = new PolicyCheckpoint(root);
      Path file = root.resolve(PolicyCheckpoint.POLICY);
      expectThrows(IllegalArgumentException.class, () -> policy.seal(-1));
      policy.seal(0);
      assertEquals(policy.readAgariMode(SmallModel.v4(1)), AgariMode.CERTIFIED);
      for (var shape : List.of(SmallModel.V2, SmallModel.V3)) {
        Files.writeString(file, "{\"version\":1,\"networks\":[1,2]}");
        assertEquals(policy.readAgariMode(shape), AgariMode.LEGACY);
        for (AgariMode mode : AgariMode.values()) {
          Files.writeString(file, "{\"version\":1,\"agariOrder\":\"" + mode + "\"}");
          assertEquals(policy.readAgariMode(shape), mode);
          expectThrows(IOException.class, () -> policy.readAgariMode(SmallModel.v4(1)));
        }
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void onlySealedPoliciesAreFound() throws IOException {
    Path root = Files.createTempDirectory("prism-policy");
    try {
      var run = new RunDirectory(root);
      var missing = expectThrows(IOException.class, () -> PolicyCheckpoint.latest(root));
      assertTrue(missing.getMessage().contains("No policy in"), missing.getMessage());
      for (int version = 0; version < 3; version++) {
        Files.createDirectories(run.snapshot(version));
      }
      expectThrows(IOException.class, () -> PolicyCheckpoint.latest(root));
      var sealed = new PolicyCheckpoint(run.snapshot(1));
      sealed.seal(1);
      assertEquals(PolicyCheckpoint.latest(root), sealed);
      assertEquals(PolicyCheckpoint.latest(sealed.directory()), sealed);
    } finally {
      DurableFiles.delete(root);
    }
  }
}
