package com.epsilon.prism.train.learn;

import static com.epsilon.prism.kernel.TrainingKernels.Element.BFLOAT16;
import static com.epsilon.prism.kernel.TrainingKernels.Element.FLOAT32;
import static com.epsilon.prism.kernel.TrainingKernels.Element.INT16;
import static com.epsilon.prism.kernel.TrainingKernels.Element.INT32;
import static com.epsilon.prism.kernel.TrainingKernels.Element.UINT8;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.model.InputTensors;
import com.epsilon.prism.model.TokenType;
import java.util.stream.LongStream;

/** GPU に置く牌の表と、束ごとの入力の番地。 */
final class KernelInputs {
  private final Addresses addresses;
  private final NDArray relations;
  private final NDArray members;
  private final NDArray indices;
  private final NDArray mirrored;

  KernelInputs(NDManager owner, InputFormat format, BoardSets sets, Addresses addresses) {
    this.addresses = addresses;
    relations = owner.create(format.tileRelationTable());
    var words = new int[2 * sets.members().length];
    for (int i = 0; i < sets.members().length; i++) {
      words[2 * i] = (int) sets.members()[i];
      words[2 * i + 1] = (int) (sets.members()[i] >>> 32);
    }
    members = owner.create(words);
    indices = shorts(owner, sets.indices());
    mirrored = shorts(owner, sets.mirrored());
  }

  private static NDArray shorts(NDManager owner, short[] values) {
    var wide = new int[values.length];
    for (int i = 0; i < values.length; i++) wide[i] = values[i];
    try (var source = owner.create(wide)) {
      return source.toType(DataType.INT16, true);
    }
  }

  long[] trunk(TrainingInputs.Batch batch, NDArray cells, NDArray gradient) {
    var inputs = batch.input();
    var events = batch.events();
    var fields = LongStream.builder();
    for (var type : TokenType.values()) {
      var values = type == TokenType.EVENT ? events.fields() : inputs.get(type.category());
      fields.add(addresses.of(values, UINT8));
    }
    for (var type : TokenType.values()) {
      if (type.scalar() == null) {
        fields.add(0);
      } else {
        var values = type == TokenType.EVENT ? events.scalars() : inputs.get(type.scalar());
        fields.add(addresses.of(values, BFLOAT16));
      }
    }
    fields.add(addresses.of(inputs.get(Tensor.RELATION), UINT8));
    fields.add(addresses.of(inputs.get(Tensor.ROW_COLUMN), INT32));
    fields.add(addresses.of(relations, INT32));
    fields.add(addresses.of(events.numbers(), INT32));
    fields.add(addresses.of(events.places(), INT32));
    fields.add(addresses.of(events.starts(), INT32));
    fields.add(addresses.of(members, INT32));
    fields.add(addresses.of(indices, INT16));
    fields.add(addresses.of(mirrored, INT16));
    fields.add(addresses.of(cells, BFLOAT16));
    fields.add(addresses.of(gradient, BFLOAT16));
    return fields.build().toArray();
  }

  long[] transitions(InputTensors input, NDArray states, NDArray cells, NDArray gradient) {
    return new long[] {
      addresses.of(states, BFLOAT16),
      addresses.of(input.get(Tensor.TRANSITION_CATEGORY), UINT8),
      addresses.of(input.get(Tensor.TRANSITION_SCALAR), BFLOAT16),
      addresses.of(input.get(Tensor.DISCARD_EXACT), FLOAT32),
      addresses.of(input.get(Tensor.TRANSITION_CODE), UINT8),
      addresses.of(input.get(Tensor.ROW_COLUMN), INT32),
      addresses.of(cells, BFLOAT16),
      addresses.of(gradient, BFLOAT16)
    };
  }

  long[] heads(TrainingInputs.Batch batch, NDArray states, NDArray transitions, NDArray value) {
    var fields = LongStream.builder();
    fields.add(addresses.of(states, BFLOAT16));
    fields.add(addresses.of(transitions, BFLOAT16));
    fields.add(addresses.of(batch.input().get(Tensor.DISCARD_EXACT), FLOAT32));
    fields.add(addresses.of(batch.input().get(Tensor.ACTION_EXACT), FLOAT32));
    for (var table : batch.index().tables()) fields.add(addresses.of(table, INT32));
    for (var target : batch.index().targets()) fields.add(addresses.of(target, FLOAT32));
    fields.add(addresses.of(value, FLOAT32));
    return fields.build().toArray();
  }
}
