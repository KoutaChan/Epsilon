#include "training/operations.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "training/actor_gradient.h"
#include "training/axis_step.h"
#include "training/encoder_layer.h"
#include "training/transition_layer.h"
#include "training/trunk.h"
#include "training/value_heads.h"

namespace prism::PRISM_RULE::training {
namespace {

// Java と共有する配列の要素数。形は int、係数は float、アドレスは long の列。
static_assert(sizeof(void*) == sizeof(jlong));
static_assert(sizeof(TrunkShape) == 452 * sizeof(jint));
static_assert(sizeof(TrunkParameters) == 274 * sizeof(jlong) && sizeof(TrunkInputs) == 19 * sizeof(jlong));
static_assert(sizeof(TransitionShape) == 101 * sizeof(jint));
static_assert(sizeof(TransitionParameters) == 122 * sizeof(jlong) && sizeof(TransitionInputs) == 8 * sizeof(jlong));
static_assert(sizeof(HeadShape) == 14 * sizeof(jint) && sizeof(HeadObjective) == (6 + 4 * kSeats) * sizeof(jfloat));
static_assert(sizeof(HeadParameters) == 58 * sizeof(jlong) && sizeof(HeadInputs) == 13 * sizeof(jlong));
static_assert(sizeof(HeadOutputs) == 5 * sizeof(jlong) && sizeof(ActorState) == 5 * sizeof(jlong));
static_assert(sizeof(AxisCounts) == 5 * sizeof(jint) && sizeof(AxisArrays) == 18 * sizeof(jlong));
static_assert(sizeof(AdamStep) == 9 * sizeof(jfloat));

// 同じ型のフィールドを並べた構造体を読む。アドレスや構造体を JNI の数値型のポインタとしては扱わない。
template <class Struct, class Array, class Element>
Struct readFields(JNIEnv* env, Array array, void (JNIEnv::*read)(Array, jsize, jsize, Element*)) {
  constexpr jsize count = sizeof(Struct) / sizeof(Element);
  static_assert(std::is_trivially_copyable_v<Struct> && std::is_standard_layout_v<Struct>);
  static_assert(sizeof(Struct) == count * sizeof(Element));
  if (array == nullptr || env->GetArrayLength(array) != count) {
    throw std::invalid_argument("expected " + std::to_string(count) + " fields");
  }
  std::array<Element, count> values;
  (env->*read)(array, 0, count, values.data());
  if (env->ExceptionCheck()) throw std::invalid_argument("cannot read training fields");
  Struct result;
  std::memcpy(static_cast<void*>(&result), values.data(), sizeof(result));
  return result;
}

template <class Struct>
Struct fields(JNIEnv* env, jintArray array) {
  return readFields<Struct>(env, array, &JNIEnv::GetIntArrayRegion);
}

template <class Struct>
Struct fields(JNIEnv* env, jfloatArray array) {
  return readFields<Struct>(env, array, &JNIEnv::GetFloatArrayRegion);
}

template <class Struct>
Struct fields(JNIEnv* env, jlongArray array) {
  return readFields<Struct>(env, array, &JNIEnv::GetLongArrayRegion);
}

template <class T>
T* device(jlong address) {
  if (address == 0) throw std::invalid_argument("device address must not be null");
  return reinterpret_cast<T*>(address);
}

void writeSizes(JNIEnv* env, const LayerMemory& memory, jlongArray sizes) {
  if (sizes == nullptr || env->GetArrayLength(sizes) != 2) throw std::invalid_argument("expected two sizes");
  const jlong values[] = {static_cast<jlong>(memory.saved), static_cast<jlong>(memory.scratch)};
  env->SetLongArrayRegion(sizes, 0, 2, values);
}

void arrange(JNIEnv* env, gpu::Stream stream, jlongArray arrays, jintArray dimensions) {
  const jsize length = arrays == nullptr ? 0 : env->GetArrayLength(arrays);
  const jsize count = length / 2;
  constexpr jsize kDimensions = 8;
  if (length % 2 != 0 || count == 0 || count > kMaxFragmentMatrices || dimensions == nullptr ||
      env->GetArrayLength(dimensions) != kDimensions * count) {
    throw std::invalid_argument("invalid fragment matrix dimensions");
  }
  jlong addresses[2 * kMaxFragmentMatrices];
  jint sizes[kDimensions * kMaxFragmentMatrices];
  env->GetLongArrayRegion(arrays, 0, length, addresses);
  if (env->ExceptionCheck()) throw std::invalid_argument("cannot read fragment addresses");
  env->GetIntArrayRegion(dimensions, 0, kDimensions * count, sizes);
  if (env->ExceptionCheck()) throw std::invalid_argument("cannot read fragment dimensions");
  FragmentMatrix matrices[kMaxFragmentMatrices];
  for (jsize i = 0; i < count; ++i) {
    const jint* m = sizes + kDimensions * i;
    matrices[i] = {device<const uint16_t>(addresses[2 * i]),
                   device<uint16_t>(addresses[2 * i + 1]),
                   m[0],
                   m[1],
                   m[2],
                   m[3],
                   m[4],
                   m[5],
                   m[6],
                   m[7]};
  }
  fragmentMatrices(matrices, count, stream);
}

void trunkSizes(JNIEnv* env, jintArray shape, jlongArray sizes) {
  writeSizes(env, trunkMemory(fields<TrunkShape>(env, shape)), sizes);
}

void runTrunk(JNIEnv* env, gpu::Stream stream, jintArray shape, jfloat epsilon, jfloat scale, jlongArray parameters,
              jlongArray inputs, jlong saved, jlong states) {
  trunkForward(fields<TrunkShape>(env, shape), epsilon, scale, fields<TrunkParameters>(env, parameters),
               fields<TrunkInputs>(env, inputs), device<void>(saved), device<uint16_t>(states), stream);
}

void backpropagateTrunk(JNIEnv* env, gpu::Stream stream, jintArray shape, jfloat epsilon, jfloat scale,
                        jlongArray parameters, jlongArray inputs, jlong saved, jlong scratch, jlong gradStates) {
  trunkBackward(fields<TrunkShape>(env, shape), epsilon, scale, fields<TrunkParameters>(env, parameters),
                fields<TrunkInputs>(env, inputs), device<void>(saved), device<void>(scratch),
                device<const uint16_t>(gradStates), stream);
}

void transitionSizes(JNIEnv* env, jintArray shape, jlongArray sizes) {
  writeSizes(env, transitionMemory(fields<TransitionShape>(env, shape)), sizes);
}

void runTransition(JNIEnv* env, gpu::Stream stream, jintArray shape, jfloat epsilon, jfloat scale,
                   jlongArray parameters, jlongArray inputs, jlong saved, jlong output) {
  transitionForward(fields<TransitionShape>(env, shape), epsilon, scale, fields<TransitionParameters>(env, parameters),
                    fields<TransitionInputs>(env, inputs), device<void>(saved), device<uint16_t>(output), stream);
}

void backpropagateTransition(JNIEnv* env, gpu::Stream stream, jintArray shape, jfloat epsilon, jfloat scale,
                             jlongArray parameters, jlongArray inputs, jlong saved, jlong scratch, jlong gradOutput,
                             jlong gradLeading, jlong gradStates) {
  transitionBackward(fields<TransitionShape>(env, shape), epsilon, scale, fields<TransitionParameters>(env, parameters),
                     fields<TransitionInputs>(env, inputs), device<void>(saved), device<void>(scratch),
                     device<const uint16_t>(gradOutput), reinterpret_cast<const float*>(gradLeading),
                     device<uint16_t>(gradStates), stream);
}

jlong headBytes(JNIEnv* env, jintArray shape) {
  return static_cast<jlong>(valueHeadsMemory(fields<HeadShape>(env, shape)));
}

void runHeads(JNIEnv* env, gpu::Stream stream, jintArray shape, jfloat epsilon, jfloatArray objective,
              jlongArray parameters, jlongArray inputs, jlong scratch, jlongArray outputs) {
  valueHeads(fields<HeadShape>(env, shape), epsilon, fields<HeadObjective>(env, objective),
             fields<HeadParameters>(env, parameters), fields<HeadInputs>(env, inputs), device<void>(scratch),
             fields<HeadOutputs>(env, outputs), stream);
}

void updateActor(JNIEnv* env, gpu::Stream stream, jfloatArray step, jfloat rate, jfloat offset, jlongArray arrays) {
  const auto state = fields<ActorState>(env, arrays);
  if (!state.weights || !state.gradient || !state.first || !state.second || !state.means) {
    throw std::invalid_argument("actor addresses must not be null");
  }
  actorStep(fields<AdamStep>(env, step), rate, offset, state, stream);
}

void updateAxes(JNIEnv* env, gpu::Stream stream, jintArray counts, jfloatArray step, jfloat keep, jlongArray arrays) {
  const auto state = fields<AxisArrays>(env, arrays);
  if (!state.blocks || !state.tiles || !state.flips || !state.squares || !state.gradient || !state.weights ||
      !state.rounded || !state.centers || !state.scales || !state.bases || !state.means || !state.first ||
      !state.second || !state.rates || !state.work || !state.turned || !state.shifts || !state.order) {
    throw std::invalid_argument("axis addresses must not be null");
  }
  axisStep(fields<AxisCounts>(env, counts), fields<AdamStep>(env, step), keep, state, stream);
}

}  // namespace

const TrainingOperations& operations() {
  static const TrainingOperations table{
      arrange,   trunkSizes, runTrunk,    backpropagateTrunk, transitionSizes, runTransition, backpropagateTransition,
      headBytes, runHeads,   updateActor, updateAxes};
  return table;
}

}  // namespace prism::PRISM_RULE::training
