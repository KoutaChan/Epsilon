package com.epsilon.prism.model;

import static org.testng.Assert.assertEquals;

import ai.djl.ndarray.NDManager;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.Tokenizer;

/** 卓の判断を渡した順に、1 回の順伝播の入力にする。 */
final class ModelBatch {
  private ModelBatch() {}

  static NetworkInputs stage(NDManager manager, InputFormat format, ObservationBatch rows) {
    var batch = HostBatch.direct(format, BatchPlan.Capacity.of(format, rows.size()));
    var reader = new Observation(rows.variant());
    for (int row = 0; row < rows.size(); row++) {
      assertEquals(batch.plan().add(reader.bind(rows, row)), row);
    }
    batch.plan().seal();
    var tokenizer = new Tokenizer(format);
    for (int row = 0; row < rows.size(); row++) {
      tokenizer.write(reader.bind(rows, row), batch, row);
    }
    var staging = new Staging();
    NetworkInputs inputs = NetworkInputs.stage(manager, batch, staging);
    staging.send(manager);
    return inputs;
  }
}
