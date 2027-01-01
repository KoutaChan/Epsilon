// com.epsilon.prism.kernel.TrainingKernels の native の関数。
#include <stdexcept>

#include "bindings/jni_support.h"
#include "bindings/lane.h"
#include "inference/rule.h"
#include "training/operations.h"
#include "training/torch_access.h"

using namespace prism;

namespace {

const TrainingOperations& operations(jint seats) {
  switch (seats) {
    case four::kSeats:
      return four::training::operations();
    case three::kSeats:
      return three::training::operations();
    default:
      throw std::invalid_argument("the training kernels need three or four seats, not " + std::to_string(seats));
  }
}

// Adam はルールに依らず、どちらの表にも同じ実装がある。
const TrainingOperations& anyRule() { return four::training::operations(); }

// GPU に積む呼び出し。生きている間だけ、今のスレッドの GPU を替える。
struct TrainingCall {
  TrainingCall(const TrainingOperations& operations, jint device, jlong address)
      : selected(device), api(operations), stream(gpu::streamOf(device, address)) {
    training::requireTorchStream(stream);
  }

  const gpu::DeviceScope selected;
  const TrainingOperations& api;
  const gpu::Stream stream;
};

}  // namespace

#define PRISM_TRAINING(name) Java_com_epsilon_prism_kernel_TrainingKernels_##name

extern "C" {

JNIEXPORT void JNICALL PRISM_TRAINING(fragmentMatrices)(JNIEnv* env, jclass, jint device, jlong stream, jint seats,
                                                        jlongArray arrays, jintArray dimensions) {
  jni::guarded(env, [&] {
    const TrainingCall call(operations(seats), device, stream);
    call.api.fragmentMatrices(env, call.stream, arrays, dimensions);
  });
}

JNIEXPORT void JNICALL PRISM_TRAINING(trunkMemory)(JNIEnv* env, jclass, jint seats, jintArray shape, jlongArray sizes) {
  jni::guarded(env, [&] { operations(seats).trunkMemory(env, shape, sizes); });
}

JNIEXPORT void JNICALL PRISM_TRAINING(trunkForward)(JNIEnv* env, jclass, jint device, jlong stream, jint seats,
                                                    jintArray shape, jfloat epsilon, jfloat scale,
                                                    jlongArray parameters, jlongArray inputs, jlong saved,
                                                    jlong states) {
  jni::guarded(env, [&] {
    const TrainingCall call(operations(seats), device, stream);
    call.api.trunkForward(env, call.stream, shape, epsilon, scale, parameters, inputs, saved, states);
  });
}

JNIEXPORT void JNICALL PRISM_TRAINING(trunkBackward)(JNIEnv* env, jclass, jint device, jlong stream, jint seats,
                                                     jintArray shape, jfloat epsilon, jfloat scale,
                                                     jlongArray parameters, jlongArray inputs, jlong saved,
                                                     jlong scratch, jlong gradStates) {
  jni::guarded(env, [&] {
    const TrainingCall call(operations(seats), device, stream);
    call.api.trunkBackward(env, call.stream, shape, epsilon, scale, parameters, inputs, saved, scratch, gradStates);
  });
}

JNIEXPORT void JNICALL PRISM_TRAINING(transitionMemory)(JNIEnv* env, jclass, jint seats, jintArray shape,
                                                        jlongArray sizes) {
  jni::guarded(env, [&] { operations(seats).transitionMemory(env, shape, sizes); });
}

JNIEXPORT void JNICALL PRISM_TRAINING(transitionForward)(JNIEnv* env, jclass, jint device, jlong stream, jint seats,
                                                         jintArray shape, jfloat epsilon, jfloat scale,
                                                         jlongArray parameters, jlongArray inputs, jlong saved,
                                                         jlong output) {
  jni::guarded(env, [&] {
    const TrainingCall call(operations(seats), device, stream);
    call.api.transitionForward(env, call.stream, shape, epsilon, scale, parameters, inputs, saved, output);
  });
}

JNIEXPORT void JNICALL PRISM_TRAINING(transitionBackward)(JNIEnv* env, jclass, jint device, jlong stream, jint seats,
                                                          jintArray shape, jfloat epsilon, jfloat scale,
                                                          jlongArray parameters, jlongArray inputs, jlong saved,
                                                          jlong scratch, jlong gradOutput, jlong gradLeading,
                                                          jlong gradStates) {
  jni::guarded(env, [&] {
    const TrainingCall call(operations(seats), device, stream);
    call.api.transitionBackward(env, call.stream, shape, epsilon, scale, parameters, inputs, saved, scratch, gradOutput,
                                gradLeading, gradStates);
  });
}

JNIEXPORT jlong JNICALL PRISM_TRAINING(valueHeadsMemory)(JNIEnv* env, jclass, jint seats, jintArray shape) {
  return jni::guarded(env, [&] { return operations(seats).valueHeadsMemory(env, shape); });
}

JNIEXPORT void JNICALL PRISM_TRAINING(valueHeads)(JNIEnv* env, jclass, jint device, jlong stream, jint seats,
                                                  jintArray shape, jfloat epsilon, jfloatArray objective,
                                                  jlongArray parameters, jlongArray inputs, jlong scratch,
                                                  jlongArray outputs) {
  jni::guarded(env, [&] {
    const TrainingCall call(operations(seats), device, stream);
    call.api.valueHeads(env, call.stream, shape, epsilon, objective, parameters, inputs, scratch, outputs);
  });
}

JNIEXPORT void JNICALL PRISM_TRAINING(actorStep)(JNIEnv* env, jclass, jint device, jlong stream, jfloatArray step,
                                                 jfloat rate, jfloat offset, jlongArray arrays) {
  jni::guarded(env, [&] {
    const TrainingCall call(anyRule(), device, stream);
    call.api.actorStep(env, call.stream, step, rate, offset, arrays);
  });
}

JNIEXPORT void JNICALL PRISM_TRAINING(axisStep)(JNIEnv* env, jclass, jint device, jlong stream, jintArray counts,
                                                jfloatArray step, jfloat keep, jlongArray arrays) {
  jni::guarded(env, [&] {
    const TrainingCall call(anyRule(), device, stream);
    call.api.axisStep(env, call.stream, counts, step, keep, arrays);
  });
}

JNIEXPORT jlong JNICALL PRISM_TRAINING(tensorAddress)(JNIEnv* env, jclass, jlong handle, jint element, jboolean gpu) {
  return jni::guarded(env, [&] {
    return reinterpret_cast<jlong>(
        training::tensorData(handle, static_cast<training::TensorElement>(element), gpu == JNI_TRUE));
  });
}

}  // extern "C"

#undef PRISM_TRAINING
