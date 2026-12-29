package com.epsilon.reviewer.model;

import com.epsilon.agent.checkpoint.CheckpointFiles;
import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.policy.Series;
import com.epsilon.reviewer.FixtureFamily;
import com.epsilon.reviewer.Gate;
import com.epsilon.reviewer.TestFolder;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/** 方策を開く回数と、閉じる時。 */
public class ModelRegistryTest {
  private static final ModelKey A = new ModelKey("a", "r1");
  private static final ModelKey B = new ModelKey("b", "r1");
  private static final ModelKey C = new ModelKey("c", "r1");

  private FixtureFamily family;
  private TestFolder folder;
  private ModelRegistry registry;

  @BeforeMethod
  public void create() throws IOException {
    family = new FixtureFamily(Series.PRISM);
    folder = TestFolder.create();
    Path weights = folder.write("weights/weights.bin", "weights").getParent();
    String digest = CheckpointFiles.sha256(weights);
    String models =
        Map.of(A, digest, B, digest, C, "0".repeat(64)).entrySet().stream()
            .map(
                model ->
                    """
                    {"modelId":"%s","revision":"%s","displayName":"-","version":"1",
                     "series":"epsilon-prism","variant":"TENHOU_4P","checkpoint":"weights",
                     "sha256":"%s"}
                    """
                        .formatted(
                            model.getKey().modelId(), model.getKey().revision(), model.getValue()))
            .collect(Collectors.joining(",", "{\"models\":[", "]}"));
    ModelCatalog catalog =
        ModelCatalog.load(folder.write("models.json", models), ModelFamilies.of(List.of(family)));
    registry = new ModelRegistry(catalog, 1);
  }

  @AfterMethod(alwaysRun = true)
  public void delete() {
    registry.close();
    folder.close();
  }

  @Test
  public void simultaneousLeasesShareOnePolicy() {
    var opening = new Gate();
    family.opening = opening;
    try (var threads = Executors.newVirtualThreadPerTaskExecutor()) {
      List<Future<ModelLease>> leases =
          IntStream.range(0, 4).mapToObj(i -> threads.submit(() -> registry.acquire(A))).toList();
      opening.awaitArrival();
      opening.open();
      for (Future<ModelLease> lease : leases) lease.get().close();
    } catch (InterruptedException | ExecutionException failure) {
      throw new AssertionError(failure);
    }
    Assert.assertEquals(family.open.get(), 1);
  }

  /** ほかの呼び出しが待つのをやめても、開いている途中のモデルはそのまま使える。 */
  @Test
  public void givingUpTheWaitLeavesTheModelToTheOthers() throws Exception {
    var opening = new Gate();
    family.opening = opening;
    try (var threads = Executors.newVirtualThreadPerTaskExecutor()) {
      Future<ModelLease> first = threads.submit(() -> registry.acquire(A));
      opening.awaitArrival();
      Thread.currentThread().interrupt();
      TestReviewer.refused(ErrorCode.SHUTTING_DOWN, () -> registry.acquire(A));
      Assert.assertTrue(Thread.interrupted());
      opening.open();
      first.get().close();
    }
    registry.acquire(A).close();
    Assert.assertEquals(family.open.get(), 1);
  }

  /** 上限を超えても、使っている間は閉じない。 */
  @Test
  public void theLeastRecentlyUsedModelIsClosedOverTheLimit() {
    ModelLease first = registry.acquire(A);
    ModelLease second = registry.acquire(B);
    Assert.assertEquals(family.open.get(), 2);
    first.close();
    first.close();
    Assert.assertEquals(family.open.get(), 1);
    second.close();
    Assert.assertEquals(family.open.get(), 1);
    registry.acquire(B).close();
    Assert.assertEquals(family.open.get(), 1);
  }

  @Test
  public void onlyUnusedModelsAreClosedWithTime() {
    ModelLease lease = registry.acquire(A);
    registry.closeIdle(-1);
    Assert.assertEquals(family.open.get(), 1);
    lease.close();
    registry.sweep();
    Assert.assertEquals(family.open.get(), 1);
    registry.closeIdle(-1);
    Assert.assertEquals(family.open.get(), 0);
  }

  @Test
  public void aFailedOpeningIsTriedAgain() {
    family.opening =
        () -> {
          throw new IllegalStateException("No memory.");
        };
    TestReviewer.refused(ErrorCode.MODEL_UNAVAILABLE, () -> registry.acquire(A));
    family.opening = () -> {};
    registry.acquire(A).close();
  }

  /** 登録した後に重みが変わったモデルは、使えないモデルになる。 */
  @Test
  public void aChangedCheckpointIsNotOpened() {
    folder.write("weights/weights.bin", "other weights");
    TestReviewer.refused(ErrorCode.MODEL_UNAVAILABLE, () -> registry.acquire(A));
    folder.write("weights/weights.bin", "weights");
    TestReviewer.refused(ErrorCode.MODEL_UNAVAILABLE, () -> registry.catalog().require(A));
  }

  @Test
  public void aWrongDigestIsNotOpened() {
    TestReviewer.refused(ErrorCode.MODEL_UNAVAILABLE, () -> registry.acquire(C));
    Assert.assertEquals(family.open.get(), 0);
  }

  @Test
  public void closingClosesEveryModel() {
    registry.acquire(A);
    registry.close();
    Assert.assertEquals(family.open.get(), 0);
    TestReviewer.refused(ErrorCode.SHUTTING_DOWN, () -> registry.acquire(A));
  }
}
