// JNI の関数に共通の、例外の変換と引数の読み取り。
#pragma once

#include <jni.h>

#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace prism::jni {

inline void throwJava(JNIEnv* env, const char* type, const char* message) {
  if (env->ExceptionCheck()) return;
  if (jclass exception = env->FindClass(type)) env->ThrowNew(exception, message);
}

// body の結果を返す。C++ の例外は Java の例外に替える。引数の誤りは IllegalArgumentException、ほかは IllegalStateException。
template <class Body>
auto guarded(JNIEnv* env, Body&& body) -> decltype(body()) {
  try {
    return body();
  } catch (const std::invalid_argument& error) {
    throwJava(env, "java/lang/IllegalArgumentException", error.what());
  } catch (const std::exception& error) {
    throwJava(env, "java/lang/IllegalStateException", error.what());
  } catch (...) {
    throwJava(env, "java/lang/IllegalStateException", "unknown error in the kernels");
  }
  return decltype(body())();
}

// direct なバッファの先頭。bytes バイトより短ければ例外を投げる。
inline void* direct(JNIEnv* env, jobject buffer, size_t bytes) {
  void* address = buffer == nullptr ? nullptr : env->GetDirectBufferAddress(buffer);
  if (address == nullptr) throw std::invalid_argument("the kernels need a direct buffer");
  const jlong capacity = env->GetDirectBufferCapacity(buffer);
  if (capacity < 0 || bytes > static_cast<size_t>(capacity)) {
    throw std::invalid_argument("the buffer holds " + std::to_string(capacity) + " bytes, but the kernels need " +
                                std::to_string(bytes));
  }
  return address;
}

// 配列の長さ。null なら例外を投げる。
inline jsize length(JNIEnv* env, jarray array) {
  if (array == nullptr) throw std::invalid_argument("the kernels need an array, not null");
  return env->GetArrayLength(array);
}

inline std::vector<jint> ints(JNIEnv* env, jintArray array) {
  std::vector<jint> values(length(env, array));
  env->GetIntArrayRegion(array, 0, static_cast<jsize>(values.size()), values.data());
  return values;
}

inline std::vector<jfloat> floats(JNIEnv* env, jfloatArray array) {
  std::vector<jfloat> values(length(env, array));
  env->GetFloatArrayRegion(array, 0, static_cast<jsize>(values.size()), values.data());
  return values;
}

}  // namespace prism::jni
