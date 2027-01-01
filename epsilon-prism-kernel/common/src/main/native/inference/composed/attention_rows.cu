#include "inference/composed/attention_rows.h"

namespace prism::composed {
namespace {

constexpr int kThreads = 1024;
constexpr int kWaves = kThreads / kWave;

// 1 つのワークグループが、1024 行ずつ、組ごとの順位を数えて並べる。
__global__ __launch_bounds__(kThreads) void rowOrderKernel(RowOrderArgs args) {
  __shared__ int waveRows[kWaves][kAttentionGroups];  // 今の 1024 行の中の、ウェーブと組ごとの行の数
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  Bounds bounds;
  int placed[kAttentionGroups] = {};  // 並べ終えた行の数
  for (int first = 0; first < args.count; first += kThreads) {
    const int row = first + tid;
    int group = -1;
    if (row < args.count) {
      group = attentionGroup(args.fixed + args.rows.read(row, args.rows.column.events, bounds));
    }
    int rank = 0;  // ウェーブの中で、前の lane にある同じ組の行の数
#pragma unroll
    for (int g = 0; g < kAttentionGroups; ++g) {
      const uint32_t mask = device::ballot(group == g);
      if (lane == 0) waveRows[wave][g] = __popc(mask);
      rank = group == g ? __popc(mask & ((1u << lane) - 1u)) : rank;
    }
    __syncthreads();
    int at = 0;
#pragma unroll
    for (int g = 0; g < kAttentionGroups; ++g) {
      int before = 0;
      int total = 0;
      for (int w = 0; w < kWaves; ++w) {
        const int count = waveRows[w][g];
        before += w < wave ? count : 0;
        total += count;
      }
      at = group == g ? args.groupStart[g] + placed[g] + before + rank : at;
      placed[g] += total;
    }
    if (group >= 0) args.order.data[bounds.index(at, 1, args.order.limit)] = row;
    __syncthreads();
  }
  // 並べた行の数が、組の始まりを決めた時の数と同じ。
#pragma unroll
  for (int g = 0; g < kAttentionGroups; ++g) {
    const size_t rows = args.groupStart[g + 1] - args.groupStart[g];
    (void)bounds.index(placed[g], 0, rows);
    (void)bounds.index(rows, 0, placed[g]);
  }
  bounds.trap();
}

}  // namespace

void launchRowOrder(const RowOrderArgs& args, gpu::Stream stream) {
  rowOrderKernel<<<dim3(1), dim3(kThreads), 0, stream>>>(args);
  PRISM_GPU(gpu::lastError());
}

}  // namespace prism::composed
