package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.pytorch.engine.PtNDArray;
import com.epsilon.prism.kernel.TrainingKernels;
import com.epsilon.prism.kernel.TrainingKernels.Element;

/** 配列の先頭の GPU 番地。使わない入力と空の列は 0 にする。 */
@FunctionalInterface
interface Addresses {
  long of(NDArray array, Element element);

  static long device(NDArray array, Element element) {
    if (array == null || array.size() == 0) return 0;
    return TrainingKernels.address(((PtNDArray) array).getHandle(), element, true);
  }
}
