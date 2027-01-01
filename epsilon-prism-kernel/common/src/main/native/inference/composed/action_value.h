#pragma once

#include "inference/composed/limits.h"
#include "inference/input_batch.h"

namespace prism::composed {

// Java の InputBlob.Composition と同じ順。
enum class Composition : uint8_t { DISCARD_VALUE, RIICHI_GATE, RESPONSE_GATE, TURN_GATE, ZERO };

struct Roles {
  int count;
  Composition composition[kMaxRoles];
  int gateKind[kMaxRoles];  // ゲートのない役割は −1
};

struct GateWeights {
  Span<const float> gateNorm;         // [H]
  Span<const uint16_t> gateHidden;    // [G, 3H]
  Span<const float> gateHiddenBias;   // [G]
  Span<const float> kindOffset;       // [種類, G]
  Span<const float> exactProjection;  // U_k [種類, G, x^G の特徴]
  Span<const float> gateOutput;       // [種類, G]
  Span<const float> gateOutputBias;   // [種類]
  Span<const float> exactOutput;      // u_k [種類, x^G の特徴]
};

struct ActionValueArgs {
  Span<const uint16_t> transition;  // z [遷移, H]
  Span<const float> value;          // B [遷移]
  Span<const uint16_t> state;       // y の先頭 [行, H] が局の状態
  RowTable rows;
  ActionTable actions;
  Span<const float> actionExact;  // x^G [手, 幅]
  GateWeights weights;
  Roles roles;
  Span<float> scores;  // [手]
  int rowCount;
  int actionExactWidth;
  int gate;
  float epsilon;
  float tau;
};

void launchActionValue(const ActionValueArgs& args, gpu::Stream stream);

}  // namespace prism::composed
