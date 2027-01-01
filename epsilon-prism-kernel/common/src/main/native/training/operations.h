// JNI が呼ぶ学習の演算の表。
#pragma once

#include <jni.h>

#include "backend/runtime.h"

namespace prism {

// 1 つのルールの学習の演算。
//
// 配列は、各段の構造体（TrunkShape など）のフィールドを、宣言の順に並べた物。アドレスはどれも GPU のメモリを指す。sizes には、順伝播が
// 逆伝播のために残す値と、逆伝播の途中の値の、バイト数を書く。
struct TrainingOperations {
  void (*fragmentMatrices)(JNIEnv*, gpu::Stream, jlongArray arrays, jintArray dimensions);
  void (*trunkMemory)(JNIEnv*, jintArray shape, jlongArray sizes);
  void (*trunkForward)(JNIEnv*, gpu::Stream, jintArray shape, jfloat epsilon, jfloat scale, jlongArray parameters,
                       jlongArray inputs, jlong saved, jlong states);
  void (*trunkBackward)(JNIEnv*, gpu::Stream, jintArray shape, jfloat epsilon, jfloat scale, jlongArray parameters,
                        jlongArray inputs, jlong saved, jlong scratch, jlong gradStates);
  void (*transitionMemory)(JNIEnv*, jintArray shape, jlongArray sizes);
  void (*transitionForward)(JNIEnv*, gpu::Stream, jintArray shape, jfloat epsilon, jfloat scale, jlongArray parameters,
                            jlongArray inputs, jlong saved, jlong output);
  void (*transitionBackward)(JNIEnv*, gpu::Stream, jintArray shape, jfloat epsilon, jfloat scale, jlongArray parameters,
                             jlongArray inputs, jlong saved, jlong scratch, jlong gradOutput, jlong gradLeading,
                             jlong gradStates);
  jlong (*valueHeadsMemory)(JNIEnv*, jintArray shape);
  void (*valueHeads)(JNIEnv*, gpu::Stream, jintArray shape, jfloat epsilon, jfloatArray objective,
                     jlongArray parameters, jlongArray inputs, jlong scratch, jlongArray outputs);
  void (*actorStep)(JNIEnv*, gpu::Stream, jfloatArray step, jfloat rate, jfloat offset, jlongArray arrays);
  void (*axisStep)(JNIEnv*, gpu::Stream, jintArray counts, jfloatArray step, jfloat keep, jlongArray arrays);
};

namespace four::training {
const TrainingOperations& operations();
}  // namespace four::training

namespace three::training {
const TrainingOperations& operations();
}  // namespace three::training

}  // namespace prism
