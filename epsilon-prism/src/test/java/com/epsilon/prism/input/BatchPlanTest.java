package com.epsilon.prism.input;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.prism.Limits;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.input.BatchPlan.Capacity;
import com.epsilon.prism.input.InputBlob.Tensor;
import java.nio.ByteBuffer;
import org.testng.annotations.Test;

public class BatchPlanTest {

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void oneRowFitsEveryDecisionAndRefusesASecondWithoutChangingThePlan(InputFormat format) {
    var capacity = Capacity.of(format, 1);
    assertEquals(capacity.rows(), 1);
    assertTrue(capacity.events() >= format.maxEvents());
    assertTrue(capacity.actions() >= Limits.MAX_LEGAL_ACTIONS);
    assertTrue(capacity.transitions() >= Limits.MAX_TRANSITIONS);
    int maxBytes = BatchPlan.maxBytes(format, capacity);
    var plan = new BatchPlan(format, capacity);
    var capture = new RowEncoder(format);
    for (var policy : TableWalk.Policy.values()) {
      var walk = new TableWalk(format.variant(), policy);
      walk.run(
          7200 + policy.ordinal(),
          1,
          (engine, slot) -> {
            Observation o = capture.capture(engine, slot);
            plan.clear();
            assertEquals(plan.add(o), 0);
            assertEquals(plan.add(o), -1);
            plan.seal();
            assertEquals(plan.rows(), 1);
            assertEquals(plan.events(0), o.publicEvents());
            assertEquals(plan.actions(0), o.legalActions());
            int transitions = o.transitions();
            if (format.generation() == InputGeneration.V4) {
              for (int i = 0; i < o.legalActions(); i++) {
                if (o.representative(i) != i) transitions++;
              }
            }
            assertEquals(plan.transitions(0), transitions);
            assertTrue(plan.bytes() <= maxBytes);
          });
      assertTrue(walk.decisions() > 0);
    }
  }

  /** 同じ判断を詰め、行数に余裕があってもイベント・手・遷移のいずれかが満杯なら次の行を断る。 */
  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void eachVariableLengthAxisCanFillTheBatchIndependently(InputFormat format) {
    var scene = PlayedScene.first(format.variant()).draws("9p2p").start();
    scene.play("0:DAHAI_TSUMOGIRI(9p)");
    scene.stepTo(1, EngineDecisionKind.TURN);
    Observation o = scene.observation(1);
    var one = new BatchPlan(format, Capacity.of(format, 1));
    assertEquals(one.add(o), 0);
    var limit = one.capacity();
    int rows = 1 + Math.max(limit.events(), Math.max(limit.actions(), limit.transitions()));
    var full = Capacity.of(format, rows);
    checkLimit(
        format,
        new Capacity(rows, limit.events(), full.transitions(), full.actions()),
        o,
        limit.events() / one.events(0));
    checkLimit(
        format,
        new Capacity(rows, full.events(), limit.transitions(), full.actions()),
        o,
        limit.transitions() / one.transitions(0));
    checkLimit(
        format,
        new Capacity(rows, full.events(), full.transitions(), limit.actions()),
        o,
        limit.actions() / one.actions(0));
  }

  private static void checkLimit(InputFormat format, Capacity capacity, Observation o, int rows) {
    var plan = new BatchPlan(format, capacity);
    for (int row = 0; row < rows; row++) assertEquals(plan.add(o), row);
    assertEquals(plan.add(o), -1, capacity.toString());
    assertEquals(plan.rows(), rows);
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void rowsAndAlignedTensorRegionsArePackedInOrder(InputFormat format) {
    var observations = InputSamples.sample(format, 12);
    var o = new Observation(format.variant());
    var plan = new BatchPlan(format, Capacity.of(format, observations.size()));
    int events = 0, transitions = 0, actions = 0;
    for (int i = 0; i < observations.size(); i++) {
      assertEquals(plan.add(o.bind(observations, i)), i);
      assertEquals(plan.firstEvent(i), events);
      assertEquals(plan.firstTransition(i), transitions);
      assertEquals(plan.firstAction(i), actions);
      events += o.publicEvents();
      transitions += plan.transitions(i);
      actions += o.legalActions();
    }
    plan.seal();
    int end = 0;
    for (Tensor tensor : Tensor.values()) {
      assertEquals(plan.offset(tensor) % BatchPlan.TENSOR_ALIGNMENT, 0, tensor.name());
      assertTrue(plan.offset(tensor) >= end, tensor.name());
      assertTrue(plan.offset(tensor) - end < BatchPlan.TENSOR_ALIGNMENT, tensor.name());
      int elements = plan.count(tensor.axis()) * format.width(tensor);
      end = plan.offset(tensor) + elements * tensor.element().bytes();
    }
    assertEquals(plan.bytes(), end);
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void onlyNonemptySealedPlansExposeBytePositions(InputFormat format) {
    var plan = new BatchPlan(format, Capacity.of(format, 1));
    var o = PlayedScene.first(format.variant()).start().observation(0);
    expectThrows(IllegalStateException.class, plan::seal);
    assertEquals(plan.add(o), 0);
    expectThrows(IllegalStateException.class, plan::bytes);
    expectThrows(IllegalStateException.class, () -> plan.offset(Tensor.ROW_COLUMN));
    plan.seal();
    expectThrows(IllegalStateException.class, () -> plan.add(o));
    expectThrows(IllegalStateException.class, plan::seal);
    plan.clear();
    expectThrows(IllegalStateException.class, plan::bytes);
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void theHostBufferMustHoldTheLargestBatch(InputFormat format) {
    var capacity = Capacity.of(format, 1);
    var shortBuffer = ByteBuffer.allocate(BatchPlan.maxBytes(format, capacity) - 1);
    expectThrows(
        IllegalArgumentException.class, () -> new HostBatch(format, capacity, shortBuffer));
  }
}
