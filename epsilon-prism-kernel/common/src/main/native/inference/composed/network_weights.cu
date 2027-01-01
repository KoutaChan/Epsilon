#include "inference/composed/network_weights.h"

#include <climits>
#include <cmath>
#include <string>

#include "inference/composed/relation_attention.h"
#include "inference/feed_forward_tiles.h"
#include "inference/relation_layout.h"
#include "inference/width.h"

namespace prism::composed {
namespace {

// 表の語彙は入力を作る側で検査する。ここでは領域と列が宣言の中にあることを確かめる。
void checkEmbedding(const InputSchema& input, const EmbeddingSpec& spec) {
  require(spec.category >= 0 && spec.category < kSections && spec.scalar >= -1 && spec.scalar < kSections &&
              spec.exact >= -1 && spec.exact < kSections,
          "invalid embedding input section");
  for (int t = 0; t < spec.tables; ++t) {
    const auto& table = spec.table[t];
    require(table.rows > 0, "an embedding table needs at least one row");
    for (int m = 0; m < table.members; ++m) {
      require(table.column[m] >= 0 && table.column[m] < input.width[spec.category] && table.stride[m] >= 0,
              "invalid column or stride of an embedding table");
    }
  }
  for (int k = 0; k < spec.dense; ++k) {
    const auto source = static_cast<DenseSource>(spec.source[k] >> 16);
    const int section = source == DenseSource::kFlag     ? spec.category
                        : source == DenseSource::kScalar ? spec.scalar
                        : source == DenseSource::kExact  ? spec.exact
                                                         : -1;
    require(section >= 0 && (spec.source[k] & 0xffff) < input.width[section], "invalid dense embedding feature");
  }
}

int readWidth(IntReader& declaration, const char* what) {
  const int width = declaration.read(tile::kChunk, 1 << 14, what);
  require(width % tile::kChunk == 0, std::string(what) + " must be a multiple of " + std::to_string(tile::kChunk));
  return width;
}

Span<const uint16_t> readMatrix(WeightReader& in, MatrixCopies& copies, int rows, int columns) {
  return copies.add(in.matrix(static_cast<size_t>(rows) * columns), rows, columns);
}

// 区間ごとの部分。Attention の出力射影は層で 1 度だけ読む。
MlpWeights readMlp(int width, Span<const uint16_t> output, Span<const float> bias, WeightReader& in,
                   MatrixCopies& copies) {
  MlpWeights w;
  w.outWeight = output;
  w.outBias = bias;
  w.normGain = in.vector(kHidden);
  w.upWeight = readMatrix(in, copies, width, kHidden);
  w.upBias = in.vector(width);
  w.downWeight = readMatrix(in, copies, kHidden, width);
  w.downBias = in.vector(kHidden);
  return w;
}

MemoryWeights readMemory(WeightReader& in, MatrixCopies& copies) {
  return {readMatrix(in, copies, 2 * kAttention, kHidden), in.vector(2 * kAttention)};
}

void readLayer(NetworkWeights& network, int index, const NetworkShape& shape, WeightReader& in, MatrixCopies& copies) {
  auto& layer = network.layers[index];
  layer.relation = in.vector(kRelationSegments * kRelationEntries * kHeads);
  if (index > 0) {
    layer.attentionNorm = in.vector(kHidden);
    const auto matrix = in.matrix(3 * kAttention * kHidden);
    layer.qkv = copies.qkv(matrix);
    layer.qkvBias = in.vector(3 * kAttention);
    if (index == 2) {
      // イベントの射影は MLP の積なので、同じ K・V の行を別の並びにも写す。
      network.eventMemory = {copies.add(matrix.from(kAttention * kHidden), 2 * kAttention, kHidden),
                             layer.qkvBias.from(kAttention)};
    }
  }
  const auto output = readMatrix(in, copies, kHidden, kAttention);
  const auto bias = in.vector(kHidden);
  for (int s = 0; s < shape.segments(index); ++s)
    layer.mlp[s] = readMlp(shape.width(index, s), output, bias, in, copies);
}

CandidateWeights readCandidate(const NetworkShape& shape, WeightReader& in, MatrixCopies& copies) {
  CandidateWeights w;
  w.tileEntry = in.matrix(kHidden * kHidden);
  w.queryNorm = in.vector(kHidden);
  w.query = in.matrix(kAttention * kHidden);
  w.queryBias = in.vector(kAttention);
  const auto output = readMatrix(in, copies, kHidden, kAttention);
  const auto bias = in.vector(kHidden);
  w.mlp = readMlp(shape.candidate, output, bias, in, copies);
  w.codeKey = in.vector(shape.codes * kAttention);
  w.codeValue = in.vector(shape.codes * kAttention);
  return w;
}

RereadWeights readReread(int codes, WeightReader& in, MatrixCopies& copies) {
  RereadWeights w;
  w.queryNorm = in.vector(kHidden);
  w.query = in.matrix(kAttention * kHidden);
  w.queryBias = in.vector(kAttention);
  w.output = readMatrix(in, copies, kHidden, kAttention);
  w.outputBias = in.vector(kHidden);
  w.codeKey = in.vector(codes * kAttention);
  w.codeValue = in.vector(codes * kAttention);
  return w;
}

}  // namespace

NetworkShape::NetworkShape(const InputSchema& input, IntReader& declaration)
    : tiles(input.tiles),
      discardFeatures(input.widthOf(Section::kDiscardExact)),
      gateFeatures(input.widthOf(Section::kActionExact)) {
  for (auto& spec : embedding) {
    spec = readEmbedding(declaration);
    checkEmbedding(input, spec);
  }
  codes = declaration.read(1, 256, "the number of transition key codes");
  typed = declaration.read(0, 1, "the typed FFN flag") != 0;
  require(typed ? input.seats == 3 && tiles == 27 : input.seats == 4 && tiles == 34,
          "the input does not match the composed network");
  require(input.widthOf(Section::kTransitionCode) == 1 + input.seats + tiles,
          "each fixed token needs one transition code");
  require(discardFeatures > 0 && discardFeatures <= kMaxDiscardFeatures && gateFeatures <= kMaxGateFeatures,
          "the feature widths do not fit the value heads");

  ffn = readWidth(declaration, "the first FFN width");
  context = typed ? readWidth(declaration, "the context FFN width") : 0;
  tile = typed ? readWidth(declaration, "the tile FFN width") : 0;
  candidate = readWidth(declaration, "the candidate FFN width");
  gate = declaration.read(16, 1 << 14, "the gate width");
  require(gate % 16 == 0, "the gate width must be a multiple of 16");
  tileRelations = declaration.read(1, 2 * (kRelationEntries - 1), "the number of tile relations");
  require(!typed || codes + 1 + tileRelations <= 256, "reread codes must fit in a byte");
  roles.count = declaration.read(1, kMaxRoles, "the number of roles");
  for (int r = 0; r < roles.count; ++r) {
    roles.composition[r] =
        static_cast<Composition>(declaration.read(0, static_cast<int>(Composition::ZERO), "the composition"));
    roles.gateKind[r] = declaration.read();
  }
  gateKinds = declaration.read(1, kMaxRoles, "the number of gate kinds");
  for (int r = 0; r < roles.count; ++r) {
    const auto how = roles.composition[r];
    const bool gated = how != Composition::DISCARD_VALUE && how != Composition::ZERO;
    const int kind = roles.gateKind[r];
    require(gated ? kind >= 0 && kind < gateKinds : kind == -1, "gate kind does not match the role");
  }
  epsilon = declaration.readFloat();
  temperature = declaration.readFloat();
  require(std::isfinite(epsilon) && epsilon > 0 && std::isfinite(temperature) && temperature > 0,
          "the epsilon and the temperature must be finite and positive");
}

Span<uint16_t> MatrixCopies::reserve(size_t elements) {
  const size_t first = count_;
  count_ += elements;
  if (!area_.data) return {nullptr, elements};
  require(count_ <= area_.limit, "the matrix copies exceed the allocated area");
  return {area_.data + first, elements};
}

Span<const uint16_t> MatrixCopies::add(Span<const uint16_t> matrix, int rows, int columns) {
  auto copy = reserve(static_cast<size_t>(rows) * columns);
  if (copy.data) launchMlpFragments({matrix, copy, rows, columns}, stream_);
  return copy;
}

Span<const uint16_t> MatrixCopies::qkv(Span<const uint16_t> matrix) {
  auto copy = reserve(matrix.limit);
  if (copy.data) launchQkvFragments({matrix, copy}, stream_);
  return copy;
}

NetworkWeights::NetworkWeights(const NetworkShape& shape, WeightReader& in, MatrixCopies& copies)
    : embedding(shape.embedding) {
  for (int slot = 0; slot < kEmbeddingSlots; ++slot) {
    const bool fold = slot != static_cast<int>(EmbeddingSlot::kTransition);
    placeEmbedding(embedding[slot], in, fold ? 3 * kAttention : 0);
  }
  require(in.position() <= INT_MAX, "the embedding tables exceed the byte address range");
  tileRelation = in.codes(shape.tiles * shape.tiles);
  for (int l = 0; l < shape.depth(); ++l) readLayer(*this, l, shape, in, copies);
  for (int s = 0; s < shape.segments(shape.depth() - 1); ++s) finalNorm[s] = in.vector(kHidden);
  memory = readMemory(in, copies);
  candidate = readCandidate(shape, in, copies);
  if (shape.typed) {
    rereadEventNorm = in.vector(kHidden);
    rereadMemory = readMemory(in, copies);
    reread = readReread(shape.codes + 1 + shape.tileRelations, in, copies);
  }

  const size_t gate = shape.gate;
  discard.norm = in.vector(kHidden);
  discard.hidden = in.matrix(gate * kHidden);
  discard.hiddenBias = in.vector(gate);
  discard.output = in.vector(gate);
  discard.exact = in.vector(shape.discardFeatures);

  const size_t kinds = shape.gateKinds;
  gates.gateNorm = in.vector(kHidden);
  gates.gateHidden = in.matrix(gate * 3 * kHidden);
  gates.gateHiddenBias = in.vector(gate);
  gates.kindOffset = in.vector(kinds * gate);
  gates.exactProjection = in.vector(kinds * gate * shape.gateFeatures);
  gates.gateOutput = in.vector(kinds * gate);
  gates.gateOutputBias = in.vector(kinds);
  gates.exactOutput = in.vector(kinds * shape.gateFeatures);
}

}  // namespace prism::composed
