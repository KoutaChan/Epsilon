// 層 0 は全トークンを更新し、残りの層は局・席・牌を更新する。
// V2 は候補の層で、V3 はイベントも読み直した後で B を求め、最後に手の価値を合成する。
#include "inference/composed/composed_plan.h"

#include <climits>
#include <string>
#include <utility>

#include "inference/composed/action_value.h"
#include "inference/composed/attention_code.h"
#include "inference/composed/attention_rows.h"
#include "inference/composed/candidate_attention.h"
#include "inference/composed/event_reread.h"
#include "inference/composed/feed_forward.h"
#include "inference/composed/network_weights.h"
#include "inference/composed/relation_attention.h"
#include "inference/composed/relation_codes.h"
#include "inference/composed/token_embedding.h"
#include "inference/device_memory.h"
#include "inference/width.h"

namespace prism::composed {
namespace {

constexpr size_t kBiasElements = kHeads * kBiasEntries;

struct WeightSizes {
  size_t bytes;
  size_t copies;  // 行列の写しの BF16 要素数

  explicit WeightSizes(const NetworkShape& shape) {
    WeightReader reader(nullptr, nullptr);
    MatrixCopies matrices({}, nullptr);
    NetworkWeights(shape, reader, matrices);
    bytes = reader.position();
    copies = matrices.count();
  }
};

size_t fixedTokens(const InputSchema& input, const Capacity& capacity) {
  return static_cast<size_t>(capacity.rows) * (1 + input.seats + input.tiles);
}

Capacity readCapacity(const InputSchema& input, IntReader& declaration) {
  Capacity capacity(declaration);
  declaration.finish();
  // キーと正規化した行は、バッファの先頭からのバイト位置で読む。
  require(fixedTokens(input, capacity) + capacity.events <= INT_MAX / (kHidden * sizeof(uint16_t)),
          "the token capacity exceeds the byte address range");
  return capacity;
}

class ComposedPlan final : public InferencePlan {
 public:
  ComposedPlan(const InputSchema& input, IntReader& declaration, gpu::Stream stream);
  int networks() const override { return 1; }
  size_t weightBytes() const override { return sizes_.bytes; }
  void publish(int network, const void* weights, size_t bytes) override;
  void submit(const void* input, const Batch& batch, NetworkRange networks, const Output& output) override;

 private:
  RowOrderArgs check(const void* input, const InputView& view, const Output& output) const;
  void embed(const InputView& input);
  void encode(const InputView& input, const RowOrderArgs& order);
  void feedForward(const InputView& input, int index);
  void readCandidates(const InputView& input);
  void score(const InputView& input, const Output& output);
  Span<float> bias(int layer) const { return {biases_.data() + layer * kBiasElements, kBiasElements}; }

  const InputSchema schema_;
  const NetworkShape shape_;
  const Capacity capacity_;
  const WeightSizes sizes_;
  const gpu::Stream stream_;

  DeviceArray<uint8_t> bytes_;
  DeviceArray<uint16_t> copies_;
  DeviceArray<EmbeddingSpec> embedding_;
  DeviceArray<float> biases_;                      // [層, ヘッドの対, kBiasEntries, 2]
  std::unique_ptr<const NetworkWeights> weights_;  // 公開が完了するまで null

  DeviceArray<uint8_t> input_;
  DeviceArray<uint16_t> residual_;      // [トークン, H]
  DeviceArray<uint16_t> folded_;        // [トークン, 3A]
  DeviceArray<uint32_t> codes_;         // [行, クエリのタイル, キーのタイル, kCodeWords]
  DeviceArray<int32_t> order_;          // [行]
  DeviceArray<uint16_t> attention_;     // [トークン, A]
  DeviceArray<uint16_t> normalized_;    // [トークン, H]
  DeviceArray<uint16_t> eventMemory_;   // V3 の層 2 [イベント, 2A]
  DeviceArray<uint16_t> state_;         // [F·R, H]
  DeviceArray<uint16_t> memory_;        // [R, F, 2A]
  DeviceArray<uint16_t> rereadMemory_;  // V3 の 2 段目 [R, F, 2A] と [イベント, 2A]
  DeviceArray<uint16_t> statics_;       // [遷移, H]
  DeviceArray<uint16_t> transition_;    // [遷移, H]
  DeviceArray<float> value_;            // B [遷移]
  DeviceArray<float> output_;           // [手]
};

ComposedPlan::ComposedPlan(const InputSchema& input, IntReader& declaration, gpu::Stream stream)
    : schema_(input),
      shape_(input, declaration),
      capacity_(readCapacity(input, declaration)),
      sizes_(shape_),
      stream_(stream),
      bytes_(sizes_.bytes, "the weights"),
      copies_(sizes_.copies, "the matrix copies"),
      embedding_(kEmbeddingSlots, "the embedding tables"),
      biases_(shape_.depth() * kBiasElements, "the relation biases"),
      input_(capacity_.bytes, "the input"),
      residual_((fixedTokens(input, capacity_) + capacity_.events) * kHidden, "the residuals"),
      folded_((fixedTokens(input, capacity_) + capacity_.events) * 3 * kAttention, "the folded projections"),
      codes_(static_cast<size_t>(capacity_.rows) * kRowTiles * kRowTiles * kCodeWords, "the relation codes"),
      order_(capacity_.rows, "the row order"),
      attention_((fixedTokens(input, capacity_) + capacity_.events) * kAttention, "the attention outputs"),
      normalized_(residual_.count(), "the normalized tokens"),
      state_(fixedTokens(input, capacity_) * kHidden, "the states"),
      memory_(fixedTokens(input, capacity_) * 2 * kAttention, "the candidate keys"),
      statics_(static_cast<size_t>(capacity_.transitions) * kHidden, "the transition embeddings"),
      transition_(statics_.count(), "the transitions"),
      value_(capacity_.transitions, "the discard values"),
      output_(capacity_.actions, "the action values") {
  if (shape_.typed) {
    eventMemory_ = DeviceArray<uint16_t>(static_cast<size_t>(capacity_.events) * 2 * kAttention, "the event keys");
    rereadMemory_ = DeviceArray<uint16_t>(memory_.count() + eventMemory_.count(), "the reread keys");
  }
}

void ComposedPlan::publish(int, const void* weights, size_t bytes) {
  require(bytes == sizes_.bytes,
          "the network needs " + std::to_string(sizes_.bytes) + " bytes of weights, got " + std::to_string(bytes));
  require(weights != nullptr, "the weights are missing");
  weights_.reset();
  PRISM_GPU(gpu::copy(bytes_.data(), weights, bytes, gpu::hostToDevice, stream_));
  PRISM_GPU(gpu::synchronize(stream_));

  WeightReader reader(weights, bytes_.data());
  MatrixCopies matrices(copies_.span(), stream_);
  auto published = std::make_unique<const NetworkWeights>(shape_, reader, matrices);
  require(reader.position() == bytes && matrices.count() == sizes_.copies, "the weight layout does not match the plan");
  const auto table = published->tileRelation;
  const auto* relations = static_cast<const uint8_t*>(weights) + (table.data - bytes_.data());
  for (size_t i = 0; i < table.limit; ++i) {
    if (relations[i] >= shape_.tileRelations) throw std::invalid_argument("tile relation code out of range");
  }
  for (int l = 0; l < shape_.depth(); ++l) launchRelationBias({published->layers[l].relation, bias(l)}, stream_);
  PRISM_GPU(gpu::copy(embedding_.data(), published->embedding.data(), sizeof(published->embedding), gpu::hostToDevice,
                      stream_));
  PRISM_GPU(gpu::synchronize(stream_));
  weights_ = std::move(published);
}

// 行の検査と同じ走査で組の大きさを数え、並べ替えと各層の起動に同じ境界を渡す。
RowOrderArgs ComposedPlan::check(const void* input, const InputView& view, const Output& output) const {
  require(weights_ != nullptr, "the plan has no weights");
  require(output.learnerActions == 0 && output.projection == nullptr,
          "composed inference only returns action values and does not support learner actions or projection");
  require(input != nullptr && output.values != nullptr, "the input or the action value destination is missing");
  const Batch& batch = view.batch();
  capacity_.check(schema_, batch);
  const int fixed = view.tokens().fixed();
  RowOrderArgs order{view.rows(), order_.span(), batch.rows, fixed, {}};
  checkRows(schema_, batch, input, [&](int row, const int32_t* cells) {
    const int events = cells[schema_.row.events];
    if (events > kMaxRowTokens - fixed)
      throw std::invalid_argument("row " + std::to_string(row) + " has too many tokens");
    if (cells[schema_.row.actions] > kMaxActions)
      throw std::invalid_argument("row " + std::to_string(row) + " has too many legal actions");
    ++order.groupStart[attentionGroup(fixed + events) + 1];
  });
  for (int g = 0; g < kAttentionGroups; ++g) order.groupStart[g + 1] += order.groupStart[g];
  return order;
}

void ComposedPlan::submit(const void* input, const Batch& batch, NetworkRange, const Output& output) {
  const InputView view(schema_, batch, input_.data());
  const auto order = check(input, view, output);
  PRISM_GPU(gpu::copy(input_.data(), input, batch.bytes, gpu::hostToDevice, stream_));
  embed(view);
  encode(view, order);
  readCandidates(view);
  score(view, output);
}

void ComposedPlan::embed(const InputView& input) {
  const auto& b = input.batch();
  const auto layout = input.tokens();
  const int tile = (1 + layout.seats) * b.rows;
  const int fixed = layout.fixed() * b.rows;
  const auto x = [&](size_t first) { return residual_.from(first * kHidden); };
  const auto qkv = [&](size_t first) { return folded_.from(first * 3 * kAttention); };
  launchEmbedding({embedding_.data(),
                   bytes_.span(),
                   embedding::inputBytes(input),
                   {b.rows, b.rows * layout.seats, b.rows * layout.tiles, b.events, b.transitions},
                   {x(0), x(b.rows), x(tile), x(fixed), statics_.span()},
                   {qkv(0), qkv(b.rows), qkv(tile), qkv(fixed)},
                   shape_.epsilon},
                  stream_);
}

void ComposedPlan::encode(const InputView& input, const RowOrderArgs& order) {
  const auto layout = input.tokens();
  launchRelationCodes({input.span<uint8_t>(Section::kRelation), schema_.relation, input.rows(), weights_->tileRelation,
                       codes_.span(), layout},
                      stream_);
  launchRowOrder(order, stream_);
  for (int l = 0; l < shape_.depth(); ++l) {
    const auto& layer = weights_->layers[l];
    const auto mode = l == 0 ? Attention::kFolded : l == 1 ? Attention::kProjectEvents : Attention::kCopyEvents;
    const auto source = l == 0 ? folded_.span() : normalized_.span();
    launchAttention(mode,
                    {layout, input.rows(), order.order, codes_.span(), bias(l), source, layer.qkv, layer.qkvBias,
                     eventMemory_.span(), attention_.span()},
                    order.groupStart, stream_);
    feedForward(input, l);
  }
}

void ComposedPlan::feedForward(const InputView& input, int index) {
  const auto& w = *weights_;
  const auto layout = input.tokens();
  const int fixed = layout.fixed() * layout.rows;
  const bool last = index + 1 == shape_.depth();
  const int tokens = index == 0 ? fixed + input.batch().events : fixed;
  MlpLayer layer{residual_.span(), attention_.span(), {}, shape_.epsilon};
  const int segments = shape_.segments(index);
  const int split = segments == 1 ? tokens : (1 + layout.seats) * layout.rows;
  for (int s = 0; s < segments; ++s) {
    layer.segment[s] = {w.layers[index].mlp[s], last ? w.finalNorm[s] : Span<const float>{}, shape_.width(index, s),
                        s == 0 ? 0 : split, s == 0 ? split : tokens - split};
  }
  if (last) {
    launchMlpKv({layer, state_.span(), w.memory.weight, w.memory.bias, memory_.span(), layout}, stream_);
    return;
  }

  MlpArgs args{layer, normalized_.span(), w.layers[index + 1].attentionNorm, fixed, shape_.typed && index == 0, {}};
  if (args.projectEvents) {
    args.eventKeyValue[0] = {w.layers[2].attentionNorm, w.eventMemory.weight, w.eventMemory.bias, eventMemory_.span()};
    // 2 段目は今回の固定トークンの直後にイベントを置く。
    args.eventKeyValue[1] = {w.rereadEventNorm, w.rereadMemory.weight, w.rereadMemory.bias,
                             rereadMemory_.from(static_cast<size_t>(fixed) * 2 * kAttention)};
  }
  launchMlp(args, stream_);
}

void ComposedPlan::readCandidates(const InputView& input) {
  const NetworkWeights& w = *weights_;
  const auto layout = input.tokens();
  const int count = input.batch().transitions;
  const auto codes = input.span<uint8_t>(Section::kTransitionCode);
  const DiscardArgs discard{w.discard, input.span<float>(Section::kDiscardExact), value_.span(), shape_.discardFeatures,
                            shape_.gate};
  if (shape_.typed) {
    launchKeyValue({state_.span(), w.rereadMemory.weight, w.rereadMemory.bias, rereadMemory_.span(), layout}, stream_);
  }
  launchCandidate({statics_.span(), state_.span(), memory_.span(), codes, input.rows(), input.transitions(),
                   w.candidate, discard, transition_.span(), layout, count, shape_.candidate, shape_.epsilon},
                  stream_);
  if (shape_.typed) {
    launchReread({transition_.span(), rereadMemory_.span(), input.transitions(), input.rows(), codes,
                  input.span<uint8_t>(Section::kRelation), schema_.relation, w.tileRelation, w.reread, discard, layout,
                  count, shape_.codes, shape_.epsilon},
                 stream_);
  }
}

void ComposedPlan::score(const InputView& input, const Output& output) {
  const auto& b = input.batch();
  launchActionValue({transition_.span(), value_.span(), state_.span(), input.rows(), input.actions(),
                     input.span<float>(Section::kActionExact), weights_->gates, shape_.roles, output_.span(), b.rows,
                     shape_.gateFeatures, shape_.gate, shape_.epsilon, shape_.temperature},
                    stream_);
  PRISM_GPU(gpu::copy(output.values, output_.data(), static_cast<size_t>(b.actions) * sizeof(float), gpu::deviceToHost,
                      stream_));
}

}  // namespace

std::unique_ptr<InferencePlan> openPlan(const InputSchema& input, IntReader& declaration, gpu::Stream stream) {
  return std::make_unique<ComposedPlan>(input, declaration, stream);
}

}  // namespace prism::composed
