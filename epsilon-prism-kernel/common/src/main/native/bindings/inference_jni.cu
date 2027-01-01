// com.epsilon.prism.kernel.InferencePlan の native の関数。
#include <memory>

#include "bindings/jni_support.h"
#include "bindings/lane.h"
#include "inference/composed/composed_plan.h"
#include "inference/rule.h"
#include "inference/transition/transition_plan.h"
#include "inference/width.h"

using namespace prism;

namespace {

// 計画と、計画が仕事を積む所。
struct Session {
  int device;
  gpu::Stream stream;
  std::unique_ptr<InferencePlan> plan;
};

// 宣言の先頭の数は、ネットワークの形の種類。
enum class Family : int { kComposed, kTransition, kCount };

std::unique_ptr<InferencePlan> openPlan(IntReader& declaration, gpu::Stream stream) {
  const auto family =
      static_cast<Family>(declaration.read(0, static_cast<int>(Family::kCount) - 1, "the network family"));
  const InputSchema input(declaration);
  if (family == Family::kComposed) return composed::openPlan(input, declaration, stream);
  return input.seats == four::kSeats ? four::transition::openPlan(input, declaration, stream)
                                     : three::transition::openPlan(input, declaration, stream);
}

Session& session(jlong handle) { return *reinterpret_cast<Session*>(handle); }

NetworkRange networkRange(const InferencePlan& plan, jint first, jint count) {
  require(first >= 0 && count > 0 && count <= plan.networks() - first,
          "the plan has " + std::to_string(plan.networks()) + " networks, not " + std::to_string(count) + " from " +
              std::to_string(first));
  return {first, count};
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_epsilon_prism_kernel_InferencePlan_open(JNIEnv* env, jclass, jint device, jlong stream,
                                                                         jintArray declaration) {
  return jni::guarded(env, [&] {
    const auto values = jni::ints(env, declaration);
    IntReader reader(values.data(), values.size());
    const gpu::DeviceScope scope(device);
    const gpu::Stream lane = gpu::streamOf(device, stream);
    auto opened = std::make_unique<Session>(Session{device, lane, openPlan(reader, lane)});
    reader.finish();
    return reinterpret_cast<jlong>(opened.release());
  });
}

JNIEXPORT jlong JNICALL Java_com_epsilon_prism_kernel_InferencePlan_weightBytes(JNIEnv*, jclass, jlong handle) {
  return static_cast<jlong>(session(handle).plan->weightBytes());
}

JNIEXPORT void JNICALL Java_com_epsilon_prism_kernel_InferencePlan_publish(JNIEnv* env, jclass, jlong handle,
                                                                           jint network, jobject weights) {
  jni::guarded(env, [&] {
    const Session& to = session(handle);
    const NetworkRange range = networkRange(*to.plan, network, 1);
    const size_t bytes = to.plan->weightBytes();
    const void* values = jni::direct(env, weights, bytes);
    const gpu::DeviceScope scope(to.device);
    to.plan->publish(range.first, values, bytes);
  });
}

JNIEXPORT void JNICALL Java_com_epsilon_prism_kernel_InferencePlan_submit(JNIEnv* env, jclass, jlong handle,
                                                                          jint firstNetwork, jint networks,
                                                                          jobject input, jintArray counts,
                                                                          jobject output, jint learnerActions,
                                                                          jfloatArray projection) {
  jni::guarded(env, [&] {
    const Session& to = session(handle);
    const NetworkRange range = networkRange(*to.plan, firstNetwork, networks);
    const auto values = jni::ints(env, counts);
    IntReader reader(values.data(), values.size());
    const Batch batch(reader);
    reader.finish();
    require(learnerActions >= 0, "the number of learner actions must not be negative");
    const auto projected = projection == nullptr ? std::vector<jfloat>() : jni::floats(env, projection);
    require(projection == nullptr || projected.size() == static_cast<size_t>(kHidden) * kProjected,
            "the projection must have " + std::to_string(kHidden * kProjected) + " elements");
    Output destination{nullptr, learnerActions, projection == nullptr ? nullptr : projected.data()};
    const size_t bytes = range.count * destination.perNetwork(batch.actions) * sizeof(float);
    destination.values = static_cast<float*>(jni::direct(env, output, bytes));
    const void* source = jni::direct(env, input, batch.bytes);
    const gpu::DeviceScope scope(to.device);
    to.plan->submit(source, batch, range, destination);
  });
}

JNIEXPORT void JNICALL Java_com_epsilon_prism_kernel_InferencePlan_close(JNIEnv* env, jclass, jlong handle) {
  jni::guarded(env, [&] {
    const gpu::DeviceScope scope(session(handle).device);
    const std::unique_ptr<Session> closed(&session(handle));
    PRISM_GPU(gpu::synchronize(closed->stream));
  });
}

}  // extern "C"
