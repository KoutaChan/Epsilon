#include "kernel_selection.h"
#include <stdexcept>
#include <string>

namespace prism {
namespace {

// 層 0 の射影を埋め込みに折り込む幅の起動関数。
constexpr WidthKernels foldedKernels(WidthCapability capability) {
  return {capability,
          launchEmbed,
          embedSharedBytes,
          nullptr,
          launchQkvFragments,
          launchAttention,
          launchFoldedCausalAttention,
          nullptr,
          nullptr,
          nullptr,
          launchMlp,
          launchMlpKv,
          launchValueGraph,
          launchCandidate,
          launchKeyValue,
          launchReread,
          false};
}

// 層 0 が正規化した入力から射影する幅の起動関数。
constexpr WidthKernels projectedKernels(WidthCapability capability) {
  return {capability,
          nullptr,
          nullptr,
          launchWideEmbed,
          launchProjectedQkvFragments,
          launchProjectedAttention,
          launchProjectedCausalAttention,
          launchSharedProjection,
          launchPageAttention,
          launchPageMlp,
          launchMlp,
          launchMlpKv,
          launchValueGraph,
          nullptr,
          launchKeyValue,
          launchReread,
          true};
}

#define PRISM_WIDTH(name, width, folded, ...) \
  constexpr WidthKernels kernels##name = (folded) ? foldedKernels(kWidth##name) : projectedKernels(kWidth##name);
#define PRISM_RULES(seats, tiles)
#include "collection_widths.def"
#undef PRISM_RULES
#undef PRISM_WIDTH

}  // namespace

const WidthKernels& widthKernels(int hidden) {
  switch (hidden) {
#define PRISM_WIDTH(name, width, ...)               \
  case width:                                       \
    if (compiledWidth(width)) return kernels##name; \
    break;
#define PRISM_RULES(seats, tiles)
#include "collection_widths.def"
#undef PRISM_RULES
#undef PRISM_WIDTH
    default:
      break;
  }
  throw std::invalid_argument("no inference kernels for hidden width " + std::to_string(hidden));
}

}  // namespace prism
