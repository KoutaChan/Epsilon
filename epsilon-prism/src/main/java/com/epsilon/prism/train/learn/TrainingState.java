package com.epsilon.prism.train.learn;

import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismShape;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/** 1 本の更新を同じ座標で続けるための列。束の途中の値と、配点に依る教師は持たない。 */
record TrainingState(FlatParameters flat, GradientAxes axes, ValueUpdate value) {
  /** 全てのネットワークに共通の形と歩数を、重みより先に書く。 */
  static void writeShape(DataOutput out, ModelHeader header, long steps) throws IOException {
    out.writeUTF(header.format().variant().name());
    var shape = (PrismShape.V4) header.shape();
    out.writeInt(shape.networks());
    out.writeInt(shape.depth());
    out.writeInt(shape.ffn());
    out.writeInt(shape.candidate());
    out.writeInt(shape.product());
    out.writeInt(shape.river());
    out.writeLong(steps);
  }

  static long readShape(DataInput in, ModelHeader header) throws IOException {
    String rule = in.readUTF();
    if (!rule.equals(header.format().variant().name())) {
      throw new IOException("Expected " + header.format().variant() + ", got " + rule);
    }
    var shape = (PrismShape.V4) header.shape();
    require(in, "networks", shape.networks());
    require(in, "depth", shape.depth());
    require(in, "ffn", shape.ffn());
    require(in, "candidate", shape.candidate());
    require(in, "product", shape.product());
    require(in, "river", shape.river());
    long steps = in.readLong();
    if (steps < 0) throw new IOException("Invalid step count: " + steps);
    return steps;
  }

  private static void require(DataInput in, String name, int expected) throws IOException {
    int actual = in.readInt();
    if (actual != expected)
      throw new IOException("Expected " + name + "=" + expected + ", got " + actual);
  }

  void save(DataOutput out) throws IOException {
    StateColumn.WEIGHTS.write(out, flat.weights);
    axes.save(out);
    value.save(out);
  }

  void restore(DataInput in, long steps) throws IOException {
    StateColumn.WEIGHTS.read(in, flat.weights);
    axes.restore(in, steps);
    value.restore(in, steps);
    flat.round();
  }

  Parameters.Weights weights() {
    return new Parameters.Weights(flat.weights.toFloatArray(), value.weights());
  }
}
