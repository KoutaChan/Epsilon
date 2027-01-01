package com.epsilon.prism.model;

import ai.djl.ndarray.NDManager;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.runtime.Precision;

/** CPU の全精度で、同じ手の順に並べた価値と、価値と同じ重みで遷移を混ぜた表現。 */
public record ActionReference(float[] scores, float[] vectors) {

  public static ActionReference of(
      NDManager manager, PrismNetwork model, int network, ObservationBatch rows) {
    try (var scope = manager.newSubManager()) {
      var inputs = ModelBatch.stage(scope, model.header().format(), rows);
      var member = (TransitionNetwork) model.getChildren().valueAt(network);
      var output = member.evaluate(new Context(scope, Precision.FLOAT32.compute()), inputs);
      var vectors =
          inputs
              .index()
              .actions
              .mix(output.transitions(), output.values(), TransitionNetwork.TEMPERATURE);
      return new ActionReference(output.actions().toFloatArray(), vectors.toFloatArray());
    }
  }
}
