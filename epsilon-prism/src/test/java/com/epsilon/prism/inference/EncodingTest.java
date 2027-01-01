package com.epsilon.prism.inference;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import ai.djl.ndarray.NDManager;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;
import com.epsilon.prism.model.NetworkInputs;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.model.Staging;
import com.epsilon.prism.play.PublishedPositions;
import java.lang.ref.Reference;
import java.lang.ref.WeakReference;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.util.List;
import org.testng.annotations.Test;

public class EncodingTest {

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void splittingAndSortingByTokenCountReturnsChoicesInRequestOrder(Variant variant) {
    var rows = PublishedPositions.sample(variant);
    for (var shape : List.of(SmallModel.V2, SmallModel.V3, SmallModel.v4(2))) {
      try (var manager = Torch.cpu();
          var mode = manager.getEngine().newInferenceMode()) {
        var network = new SmallModel(variant, shape).create(manager);
        var format = network.header().format();
        int budget = format.fixedTokens() + format.maxEvents();
        var whole = run(manager, network, rows, budget * rows.size(), false);
        var split = run(manager, network, rows, budget, true);
        assertEquals(split.chosen(), whole.chosen(), shape.toString());
        for (int i = 0; i < rows.size(); i++) {
          assertEquals(split.values()[i].length, whole.values()[i].length);
        }
      }
    }
  }

  @Test(timeOut = 30_000)
  public void aReturnedWorkspaceDoesNotHoldTheDecisions() throws Exception {
    var model = new SmallModel(Variant.TENHOU_4P, SmallModel.V2);
    var pool = new EncodingPool(model.header().format(), 4096, ByteBuffer::allocateDirect);
    var released = encodeOnce(pool, model);
    while (released.get() != null) {
      System.gc();
      Thread.sleep(10);
    }
    Reference.reachabilityFence(pool);
  }

  /** 判断を 1 度符号化し、作業領域を返す。戻ると、判断の中身を持つのは作業領域だけになる。 */
  private static WeakReference<long[]> encodeOnce(EncodingPool pool, SmallModel model) {
    var rows = model.decisions();
    var encoding = pool.borrow();
    pool.encode(encoding, new Request(rows, new int[rows.size()], null, AgariMode.LEGACY));
    pool.release(encoding);
    return new WeakReference<>(rows.words());
  }

  private static Request run(
      NDManager manager, PrismNetwork network, ObservationBatch rows, int budget, boolean split) {
    var pool = new EncodingPool(network.header().format(), budget, ByteBuffer::allocateDirect);
    var mode =
        network.header().format().separateDiscards() ? AgariMode.CERTIFIED : AgariMode.LEGACY;
    var request = new Request(rows, new int[rows.size()], new float[rows.size()][], mode);
    var encoding = pool.borrow();
    try {
      pool.encode(encoding, request);
      assertEquals(encoding.parts().size() > 1, split);
      var output = FloatBuffer.allocate(encoding.actions() * network.networks());
      for (var part : encoding.parts()) {
        var plan = part.batch().plan();
        int longest = 0;
        for (int row = 0; row < plan.rows(); row++) longest = Math.max(longest, plan.events(row));
        assertTrue(plan.rows() * (plan.format().fixedTokens() + longest) <= budget);
        try (var scope = manager.newSubManager()) {
          var staging = new Staging();
          var inputs = NetworkInputs.stage(scope, part.batch(), staging);
          staging.send(scope);
          for (int n = 0; n < network.networks(); n++) {
            output.put(network.scores(inputs, n, Precision.FLOAT32).toFloatArray());
          }
        }
      }
      encoding.answer(output.flip(), network.networks());
      return request;
    } finally {
      pool.release(encoding);
    }
  }

  @Test
  public void theMeanAccumulatesInDoubleInNetworkOrder() {
    var model = new SmallModel(Variant.TENHOU_4P, SmallModel.v4(3));
    var observation = new Observation(model.variant()).bind(model.decisions(), 0);
    var rows = new ObservationBatch(model.variant(), observation.longs());
    rows.add(observation);
    var request = new Request(rows, new int[1], new float[1][], AgariMode.CERTIFIED);
    var pool = new EncodingPool(model.header().format(), 1024, ByteBuffer::allocateDirect);
    var encoding = pool.borrow();
    try {
      pool.encode(encoding, request);
      int actions = encoding.actions();
      var scores = FloatBuffer.allocate(3 * actions);
      // 2^24 + 1 は float で、2^54 + 1 は double でも 1 が消える。
      scores.put(0, 0x1p24f).put(actions, 1).put(2 * actions, -0x1p24f);
      scores.put(1, 0x1p54f).put(actions + 1, 1).put(2 * actions + 1, -0x1p54f);
      encoding.answer(scores, 3);
      assertEquals(request.values()[0][0], (float) (1.0 / 3));
      assertEquals(request.values()[0][1], 0f);
    } finally {
      pool.release(encoding);
    }
  }
}
