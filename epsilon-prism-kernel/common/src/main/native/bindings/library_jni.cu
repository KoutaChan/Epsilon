// com.epsilon.prism.kernel.KernelLibrary の native の関数。
#include "backend/runtime.h"
#include "bindings/jni_support.h"

using namespace prism;

extern "C" {

JNIEXPORT void JNICALL Java_com_epsilon_prism_kernel_KernelLibrary_requireRuntime(JNIEnv* env, jclass) {
  jni::guarded(env, [] { gpu::requireRuntime(); });
}

JNIEXPORT jstring JNICALL Java_com_epsilon_prism_kernel_KernelLibrary_architecture(JNIEnv* env, jclass, jint device) {
  return jni::guarded(env, [&] { return env->NewStringUTF(gpu::architecture(device).c_str()); });
}

}  // extern "C"
