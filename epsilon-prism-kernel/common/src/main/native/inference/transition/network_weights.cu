#include "inference/transition/network_weights.h"

#include "inference/exponent.h"
#include "inference/transition/actor_layout.h"
#include "inference/transition/weight_copy.h"

namespace prism::PRISM_RULE::transition {
namespace {

constexpr size_t kH = kHidden;
constexpr size_t kA = kAttention;

BoardColumns readBoardColumns(const InputSchema& input, IntReader& declaration) {
  const int width = input.widthOf(Section::kTileCategory);
  BoardColumns columns{};
  for (int* column : {&columns.hand, &columns.unseen, &columns.dora, &columns.red, &columns.green}) {
    *column = declaration.read(0, width - 1, "a column of the board");
  }
  columns.melds = declaration.read(0, width - kSeats, "the meld columns of the board");
  return columns;
}

// 隠れ層の幅。カーネルは kChunk 列ずつ計算する。
int readWidth(IntReader& declaration, const char* what) {
  const int width = declaration.read(tile::kChunk, 1 << 14, what);
  require(width % tile::kChunk == 0, std::string(what) + " must be a multiple of " + std::to_string(tile::kChunk));
  return width;
}

RiverWeights readRiver(WeightReader& in) {
  RiverWeights w;
  w.eventNorm = in.vector(kH);
  w.entry = in.matrix(kRiverEvent * kH);
  w.entryBias = in.vector(kRiverEvent);
  w.tileNorm = in.vector(kH);
  w.shared = in.matrix(kRiverTile * kH);
  w.near = in.matrix(size_t{kRiverCell} * kTileGroups * (kRiverEvent + kRiverTile));
  w.nearBias = in.vector(kRiverCell);
  w.seatNorm = in.vector(kH);
  w.seat = in.matrix(kRiverCell * kH);
  w.roundNorm = in.vector(kH);
  w.round = in.matrix(kRiverCell * kH);
  w.tileOutput = in.matrix(kH * kOpponents * kRiverCell);
  w.seatOutput = in.matrix(kH * kRiverCell);
  w.board = in.matrix(size_t{kRiverWidth} * kRiverCell);
  w.boardBias = in.vector(kRiverWidth);
  w.threat = in.matrix(kRiverWidth * kH);
  w.threatBias = in.vector(kRiverWidth);
  w.output = in.matrix(kH * kRiverWidth);
  return w;
}

// facts は、段が読む事実の数。W_d は、残りの列の分だけを持つ。
BoardWeights readBoard(int facts, WeightReader& in, MatrixCopies& copies) {
  constexpr size_t kC = kBoardChannels;
  BoardWeights w;
  const float* gain = in.vector(kH).data;
  w.down = copies.add(facts, in.matrix((kC - facts) * kH), kBoardChannels, kHidden, gain, 1.0f);
  w.mix = copies.add(in.matrix(kC * kTileGroups * kC), kBoardChannels, kTileGroups * kBoardChannels);
  w.up = copies.add(in.matrix(kH * kC), kHidden, kBoardChannels);
  return w;
}

fp16::MlpWeights readFeedForward(int width, WeightReader& in, MatrixCopies& copies) {
  fp16::MlpWeights w;
  w.outWeight = copies.add(in.matrix(kH * kA), kHidden, kAttention);
  w.outBias = in.vector(kH);
  const float* gain = in.vector(kH).data;
  w.upWeight = copies.add(in.matrix(width * kH), width, kHidden, gain, kLog2e);
  w.upBias = in.vector(width);
  w.downWeight = copies.add(in.matrix(kH * width), kHidden, width, nullptr, 1.0f / kLog2e);
  w.downBias = in.vector(kH);
  return w;
}

LayerWeights readLayer(int ffn, WeightReader& in, MatrixCopies& copies) {
  LayerWeights w;
  w.relation = in.vector(size_t{kRelationSegments} * kRelationEntries * kHeads);
  const float* gain = in.vector(kH).data;
  w.projection = copies.add(in.matrix(3 * kA * kH), 3 * kAttention, kHidden, gain);
  w.projectionBias = in.vector(3 * kA);
  w.feedForward = readFeedForward(ffn, in, copies);
  w.board = readBoard(0, in, copies);
  return w;
}

MemoryWeights readMemory(WeightReader& in, MatrixCopies& copies) {
  MemoryWeights w;
  w.weight = copies.add(in.matrix(2 * kA * kH), 2 * kAttention, kHidden);
  w.bias = in.vector(2 * kA);
  return w;
}

// 遷移の Q の射影。写しには、正規化のゲインと、softmax の指数の倍率を掛けておく。
Span<const uint16_t> readQuery(WeightReader& in, MatrixCopies& copies) {
  const float* gain = in.vector(kH).data;
  return copies.add(in.matrix(kA * kH), kAttention, kHidden, gain, kLogitScale * kLog2e);
}

ProductWeights readProduct(int width, WeightReader& in, MatrixCopies& copies) {
  const size_t half = width * kH;
  // 2 つの行列を続けた写し。前の行列だけに log₂e を掛ける。
  const auto pair = [&](Span<const uint16_t> matrix, const float* gain) {
    const Span<const uint16_t> first = copies.add({matrix.data, half}, width, kHidden, gain, kLog2e);
    copies.add(matrix.from(half), width, kHidden, gain);
    return Span<const uint16_t>{first.data, 2 * half};
  };
  ProductWeights w;
  const float* gain = in.vector(kH).data;
  w.up = pair(in.matrix(2 * half), gain);
  w.upBias = in.vector(2 * width);
  w.state = copies.add(in.matrix(kOwnTokens * half), width, kOwnTokens * kHidden);
  w.seat = pair(in.matrix(2 * half), nullptr);
  w.down = copies.add(in.matrix(half), kHidden, width, nullptr, kOpponentScale / kLog2e);
  return w;
}

}  // namespace

NetworkShape::NetworkShape(const InputSchema& input, IntReader& declaration)
    : board(readBoardColumns(input, declaration)),
      embedding{readEmbedding(declaration), readEmbedding(declaration), readEmbedding(declaration),
                readEmbedding(declaration), readEmbedding(declaration)},
      codes(declaration.read(1, 256, "the number of transition codes")),
      segments(declaration, kFixed, kTiles),
      depth(declaration.read(1, 16, "the depth")),
      ffn(readWidth(declaration, "the FFN width")),
      candidate(readWidth(declaration, "the candidate FFN width")),
      product(readWidth(declaration, "the product width")),
      epsilon(declaration.readFloat()),
      temperature(declaration.readFloat()) {
  require(input.seats == kSeats && input.tiles == kTiles, "the input belongs to another rule");
  require(segments.codeWidth == input.widthOf(Section::kTransitionCode),
          "the key code segments do not match the transition codes");
  require(epsilon > 0 && temperature > 0, "the epsilon and the temperature must be positive");
}

Span<const uint16_t> MatrixCopies::add(int zeros, Span<const uint16_t> matrix, int rows, int columns, const float* gain,
                                       float scale) {
  const size_t elements = static_cast<size_t>(rows) * columns;
  const size_t first = count_;
  count_ += elements;
  if (area_.data == nullptr) return {nullptr, elements};
  require(count_ <= area_.limit, "the matrix copies exceed the allocated area");
  const Span<uint16_t> copy{area_.data + first, elements};
  launchWeightCopy({matrix, copy, rows, columns, gain, scale, zeros}, stream_);
  return copy;
}

NetworkWeights::NetworkWeights(const NetworkShape& shape, WeightReader& in, MatrixCopies& copies)
    : embedding(shape.embedding) {
  for (int slot = 0; slot < kEmbeddingSlots; ++slot) {
    const bool event = slot == static_cast<int>(EmbeddingSlot::kEvent);
    placeEmbedding(embedding[slot], in, event ? 2 * kAttention : 0);
  }
  tileRelation = in.codes(size_t{kTiles} * kTiles);
  river = readRiver(in);
  for (BoardWeights& stage : entry) stage = readBoard(BoardFacts::kCount, in, copies);
  for (int l = 0; l < shape.depth; ++l) layers.push_back(readLayer(shape.ffn, in, copies));
  finalNorm = in.vector(kH);
  memory = readMemory(in, copies);

  candidate.tileEntry = copies.add(in.matrix(kH * kH), kHidden, kHidden);
  candidate.query = readQuery(in, copies);
  candidate.queryBias = in.vector(kA);
  candidate.mlp = readFeedForward(shape.candidate, in, copies);
  offsets.keys = in.vector(shape.codes * kA);
  offsets.values = in.vector(shape.codes * kA);
  offsets.segments = in.vector(shape.segments.tableRows * 2 * kA);
  offsets.layout = shape.segments;

  rereadMemory = readMemory(in, copies);
  reread.query = readQuery(in, copies);
  reread.queryBias = in.vector(kA);
  reread.output = copies.add(in.matrix(kH * kA), kHidden, kAttention);
  reread.outputBias = in.vector(kH);
  rereadOffsets.keys = in.vector(shape.codes * kA);
  rereadOffsets.values = in.vector(shape.codes * kA);

  product = readProduct(shape.product, in, copies);
  actor = in.vector(actor::kWeights);
}

}  // namespace prism::PRISM_RULE::transition
