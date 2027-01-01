package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import com.epsilon.prism.train.run.StateFile;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/** 保存と復元で同じ条件を確かめる FP32 の列。長さは復元先の形から決める。 */
enum StateColumn {
  WEIGHTS,
  FIRST_MOMENT,
  SECOND_MOMENT,
  PRINCIPAL_AXES,
  AXIS_STATISTICS,
  INPUT_MEANS,
  VALUE_WEIGHTS,
  VALUE_INPUT_MEANS;

  void check(float[] values) throws IOException {
    for (int i = 0; i < values.length; i++) {
      float x = values[i];
      if (!Float.isFinite(x) || (this == SECOND_MOMENT && x < 0)) {
        throw new IOException("Invalid " + this + "[" + i + "] = " + x);
      }
    }
  }

  void write(DataOutput out, NDArray column) throws IOException {
    var values = column.toFloatArray();
    check(values);
    StateFile.writeFloats(out, values);
  }

  void read(DataInput in, NDArray column) throws IOException {
    var values = StateFile.readFloats(in, Math.toIntExact(column.size()));
    check(values);
    // 主軸と二乗平均には行列ごとのビューがあるので、格納先を替えずに上書きする。
    try (var source = column.getManager().create(values, column.getShape())) {
      source.copyTo(column);
    }
  }
}
