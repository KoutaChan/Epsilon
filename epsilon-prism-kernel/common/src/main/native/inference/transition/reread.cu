#include "inference/transition/reread.h"

#include "inference/transition/head_attention.h"

namespace prism::PRISM_RULE::transition {
namespace {

using tile::kThreads;
using tile::kWaves;

constexpr int kRows = 48;  // ワークグループが受け持つ遷移の数

struct alignas(16) RereadShared {
  fp16::MlpShared<kHidden, kRows> mlp;  // stream: z1、inner: q → o
  float inverse[kRows];                 // 1/rms(z1)
  int row[kRows];
};
static_assert(sizeof(RereadShared) <= device::kStaticSharedBytes, "the tile exceeds the static shared memory");

// 遷移 transition の、キーごとの補正の行の番号（遷移のコード）。余りのキーは 0 行目を指す。
__device__ __forceinline__ KeyRows codeRows(const Span<const uint8_t>& codes, int width, int transition,
                                            Bounds& bounds) {
  constexpr int kGroups = KeyRows::kGroups;
  constexpr int kReads = (kGroups + 3) / 4;
  const uint8_t* first = codes.data + bounds.index(static_cast<size_t>(transition) * width, 16 * kReads, codes.limit);
  KeyRows rows;
#pragma unroll
  for (int at = 0; at < kReads; ++at) {
    const u32x4 words = loadUnaligned16(first + 16 * at);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int group = 4 * at + w;
      if (group >= kGroups) break;
      const uint32_t packed = group + 1 == kGroups ? words[w] & 0xffffffu : words[w];
      rows.front[group] = (packed & 0xffu) | (packed & 0xff00u) << 8;
      rows.back[group] = (packed >> 16 & 0xffu) | (packed >> 24) << 16;
    }
  }
  return rows;
}

__global__ PRISM_BLOCK_BOUNDS(kThreads, 1) void rereadKernel(RereadArgs args) {
  __shared__ RereadShared shared;
  auto& stream = shared.mlp.stream;
  auto& inner = shared.mlp.inner;
  const int tid = threadIdx.x;
  const int first = blockIdx.x * kRows;
  const int rows = min(kRows, args.transitions - first);
  Bounds bounds;

  // 1. z1 と、1/rms(z1) と、遷移の行の番号。
  using Share = fp16::RowShare<kHidden, kRows>;
  const Share share(tid);
  if (share.held()) {
    u32x4 part[Share::kParts];
    share.read(part, args.transition.data, args.transition.limit, first, rows, bounds);
    share.write(stream, part);
    const float inverse = fp16::inverseRms<kHidden>(part, args.epsilon);
    if (share.place == 0) shared.inverse[share.row] = inverse;
  }
  if (tid < rows) shared.row[tid] = args.rows.ofTransition(first + tid, args.layout.rows, bounds);

  // 2. q を inner に置き、o をその上に書く。
  projectQuery(inner, stream, shared.inverse, args.weights.query, args.weights.queryBias, args.queryScale, bounds);
  tile::barrier();
  attendRows(inner, shared.row, args.memory, args.offsets, rows, tid, bounds,
             [&](int i, int, const HeadKeys& keys, const u32x4(&query)[2], float (&sum)[2][8]) {
               return attendKeys(keys, codeRows(args.codes, args.codeWidth, first + i, bounds), query, sum);
             });

  // 3. z。
  const fp16::Place at;
  u32x4 next[kRows / 16][kHidden / 16 / kWaves];
  fp16::addOutput(next, shared.mlp, args.weights.output, args.weights.outputBias, at, bounds);
  fp16::storeOwn<kHidden>(args.transition.data, args.transition.limit, next, at, first, rows, bounds);
  bounds.trap();
}

}  // namespace

void launchReread(const RereadArgs& args, gpu::Stream stream) {
  rereadKernel<<<dim3((args.transitions + kRows - 1) / kRows), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::PRISM_RULE::transition
