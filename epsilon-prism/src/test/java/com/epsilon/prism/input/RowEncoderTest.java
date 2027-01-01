package com.epsilon.prism.input;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputBlob.Tensor;
import java.nio.ByteBuffer;
import org.testng.annotations.Test;

public class RowEncoderTest {

  /** 複数行を逆順に書き、同じ判断を単独で書いた値と比べる。行・手・遷移の番号はバッチの先頭から数える。 */
  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void switchingBetweenHeapAndDirectBuffersPreservesEveryRow(InputFormat format) {
    var records = InputSamples.sample(format, 12);
    var o = new Observation(format.variant());
    var writer = new Tokenizer(format);
    var batch = HostBatch.direct(format, BatchPlan.Capacity.of(format, records.size()));
    var singles = new HostBatch[records.size()];
    var plan = batch.plan();
    for (int row = 0; row < records.size(); row++) {
      assertEquals(plan.add(o.bind(records, row)), row);
    }
    plan.seal();
    for (int row = plan.rows() - 1; row >= 0; row--) {
      writer.write(o.bind(records, row), batch, row);
      singles[row] = InputSamples.allocate(format, 1);
      writeSingle(writer, o, singles[row]);
    }
    for (int row = 0; row < plan.rows(); row++) {
      compareRow(batch, row, singles[row]);
    }
  }

  private static void writeSingle(Tokenizer writer, Observation o, HostBatch single) {
    single.plan().clear();
    assertEquals(single.plan().add(o), 0);
    single.plan().seal();
    writer.write(o, single, 0);
  }

  private static void compareRow(HostBatch batch, int row, HostBatch single) {
    var plan = batch.plan();
    var one = single.plan();
    for (Tensor tensor : Tensor.values()) {
      switch (tensor) {
        case ROW_COLUMN -> {
          var actual = elements(batch, tensor, row, 1);
          var reference = elements(single, tensor, 0, 1);
          for (var field : RowColumn.values()) {
            int expected =
                switch (field) {
                  case FIRST_EVENT -> plan.firstEvent(row);
                  case FIRST_TRANSITION -> plan.firstTransition(row);
                  case FIRST_ACTION -> plan.firstAction(row);
                  default -> reference.getInt(field.ordinal() * Integer.BYTES);
                };
            assertEquals(actual.getInt(field.ordinal() * Integer.BYTES), expected, field.name());
          }
        }
        case ACTION_COLUMN -> compareActions(batch, row, single);
        case RELATION -> {
          for (var axis : new Axis[] {Axis.ROW, Axis.SEAT, Axis.TILE, Axis.EVENT}) {
            int first = plan.tokenStart(axis) + start(plan, row, axis);
            int count = one.count(axis);
            assertEquals(
                elements(batch, tensor, first, count),
                elements(single, tensor, one.tokenStart(axis), count),
                axis.name());
          }
        }
        default -> {
          int count = one.count(tensor.axis());
          assertEquals(
              elements(batch, tensor, start(plan, row, tensor.axis()), count),
              elements(single, tensor, 0, count),
              tensor.name());
        }
      }
    }
  }

  private static void compareActions(HostBatch batch, int row, HostBatch single) {
    var plan = batch.plan();
    var actual = elements(batch, Tensor.ACTION_COLUMN, plan.firstAction(row), plan.actions(row));
    var expected = elements(single, Tensor.ACTION_COLUMN, 0, single.plan().actions(0));
    for (int action = 0; action < plan.actions(row); action++) {
      for (var field : ActionColumn.values()) {
        int value = expected.getInt();
        int offset =
            switch (field) {
              case ROW -> row;
              case FIRST_TRANSITION -> plan.firstTransition(row);
              case BASE, REPRESENTATIVE -> value < 0 ? 0 : plan.firstAction(row);
              case ROLE, TRANSITIONS -> 0;
            };
        assertEquals(actual.getInt(), value + offset, field.name());
      }
    }
  }

  private static int start(BatchPlan plan, int row, Axis axis) {
    return switch (axis) {
      case ROW -> row;
      case SEAT -> row * plan.format().seats();
      case TILE -> row * plan.format().tiles();
      case EVENT -> plan.firstEvent(row);
      case TRANSITION -> plan.firstTransition(row);
      case ACTION -> plan.firstAction(row);
      case TOKEN -> throw new AssertionError("Token positions depend on their type");
    };
  }

  private static ByteBuffer elements(HostBatch batch, Tensor tensor, int first, int count) {
    var plan = batch.plan();
    int stride = plan.format().width(tensor) * tensor.element().bytes();
    return batch
        .blob()
        .slice(plan.offset(tensor) + first * stride, count * stride)
        .order(batch.blob().order());
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void aDifferentBatchGenerationIsRefusedBeforeWriting(InputFormat format) {
    var other = format.generation() == InputGeneration.V2 ? InputGeneration.V4 : InputGeneration.V2;
    var writer = new Tokenizer(InputFormat.of(format.variant(), other));
    var batch = InputSamples.allocate(format, 1);
    var observation = PlayedScene.first(format.variant()).start().observation(0);
    assertEquals(batch.plan().add(observation), 0);
    batch.plan().seal();
    expectThrows(IllegalArgumentException.class, () -> writer.write(observation, batch, 0));
    assertEquals(batch.blob(), ByteBuffer.allocate(batch.blob().capacity()));
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void theWriterRefusesObservationsFromAnotherVariant(InputFormat format) {
    var other = format.variant() == Variant.TENHOU_3P ? Variant.TENHOU_4P : Variant.TENHOU_3P;
    var o = PlayedScene.first(other).start().observation(0);
    var batch = InputSamples.allocate(format, 1);
    assertEquals(batch.plan().add(o), 0);
    batch.plan().seal();
    var writer = new Tokenizer(format);
    expectThrows(IllegalArgumentException.class, () -> writer.write(o, batch, 0));
    assertEquals(batch.blob(), ByteBuffer.allocate(batch.blob().capacity()));
  }
}
