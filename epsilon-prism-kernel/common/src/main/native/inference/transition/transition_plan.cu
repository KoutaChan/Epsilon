// 提出は、ネットワークごとに、次の順にカーネルを積む。x は局・席・牌・イベントの残差、z は遷移の表現:
//
//   x = 埋め込み                                          token_embedding.h。イベントは、表に無い物だけ（event_table.h）
//   x ← 河の盤、盤の段 × kEntryBoards                       river_board.h、board.h
//   層ごとに x ← Attention と FFN、盤の段                    fixed_projection.h、fixed_attention.h、feed_forward.h
//   状態 = 正規化した x                                     fixed_projection.h
//   z = 候補の Attention と FFN → 読み直し → 状態との積       candidate_attention.h、reread.h、state_product.h
//   遷移の価値 → 手の価値と表現                              actor_head.h、action.h
//
// イベントは更新しないので、残差に置くのは、表に無かったイベントの埋め込みだけ。
#include "inference/transition/transition_plan.h"

#include <cstring>

#include "inference/exponent.h"
#include "inference/transition/action.h"
#include "inference/transition/actor_head.h"
#include "inference/transition/feed_forward.h"
#include "inference/transition/fixed_projection.h"
#include "inference/transition/network_weights.h"
#include "inference/transition/token_embedding.h"

namespace prism::PRISM_RULE::transition {
namespace {

// 重みの大きさ。
struct WeightSizes {
  size_t bytes;
  size_t copies;  // 行列の写しの要素の数

  explicit WeightSizes(const NetworkShape& shape) {
    WeightReader reader(nullptr, nullptr);
    MatrixCopies matrices({nullptr, 0}, nullptr);
    NetworkWeights(shape, reader, matrices);
    bytes = reader.position();
    copies = matrices.count();
  }
};

// 1 本のネットワークの重みと、重みから作る表。
struct Network {
  std::unique_ptr<const NetworkWeights> weights;  // 公開し終えるまで null
  DeviceArray<uint8_t> bytes;
  DeviceArray<uint16_t> copies;
  DeviceArray<EmbeddingSpec> embedding;
  DeviceArray<HeadTables> headTables;  // [層, ヘッド]
  DeviceArray<actor::ActorTables> actor;

  // 提出をまたいで使い回す表。
  EventTable events;
  OffsetTable offsets;
  RiverBoard river;

  Network(const NetworkShape& shape, const WeightSizes& sizes, const Capacity& capacity);

  void publish(const NetworkShape& shape, const void* source, gpu::Stream stream);
  Span<HeadTables> heads(int layer) const { return {headTables.data() + static_cast<size_t>(layer) * kHeads, kHeads}; }
};

class TransitionPlan final : public InferencePlan {
 public:
  TransitionPlan(const InputSchema& input, int networks, IntReader& declaration, gpu::Stream stream);

  int networks() const override { return static_cast<int>(networks_.size()); }
  size_t weightBytes() const override { return sizes_.bytes; }
  void publish(int network, const void* weights, size_t bytes) override;
  void submit(const void* input, const Batch& batch, NetworkRange networks, const Output& output) override;

 private:
  void check(const void* input, const Batch& batch, const Output& output) const;
  void loadProjection(const float* projection);
  // 残差を作り、全ての層を通して、状態と、候補の層が読むキーとバリューを作る。
  void encode(const InputView& input, Network& network);
  // 遷移の表現 z を作る。
  void readCandidates(const InputView& input, Network& network);
  // 手の価値と表現を作り、values へ読み戻す。
  void score(const InputView& input, const Network& network, const Output& output, float* values);
  void mixBoard(const BoardWeights& weights, const BoardFacts& facts, const TokenLayout& layout);

  const InputSchema schema_;
  const NetworkShape shape_;
  const Capacity capacity_;
  const WeightSizes sizes_;
  const gpu::Stream stream_;

  std::vector<Network> networks_;
  BoardPlanTables boardTables_;
  DeviceArray<float> projection_;
  std::vector<float> loadedProjection_;  // projection_ にある値

  // 1 本のネットワークの計算の作業領域。
  DeviceArray<uint8_t> input_;
  DeviceArray<uint16_t> residual_;       // x [トークン, H]
  DeviceArray<RowNotes> notes_;          // [行]
  DeviceArray<uint16_t> query_;          // [行, F, A]
  DeviceArray<uint16_t> attention_;      // [局・席・牌, A]
  DeviceArray<uint16_t> state_;          // [局・席・牌, H]
  DeviceArray<uint16_t> memory_;         // [行, F, 2A]
  DeviceArray<uint16_t> rereadMemory_;   // [行, F, 2A]
  DeviceArray<uint16_t> statics_;        // 遷移の埋め込み [遷移, H]
  DeviceArray<uint16_t> candidates_;     // 候補の Attention の途中の値 [遷移, A]
  DeviceArray<uint16_t> transition_;     // z [遷移, H]
  DeviceArray<uint16_t> gates_;          // [行, 積の幅, kGateSlots]
  DeviceArray<float> transitionValues_;  // [遷移]
  DeviceArray<float> output_;            // 手の価値 [手] と表現 [手, H]
};

size_t tokens(const Capacity& capacity) { return static_cast<size_t>(capacity.rows) * kFixed; }

Network::Network(const NetworkShape& shape, const WeightSizes& sizes, const Capacity& capacity)
    : bytes(sizes.bytes, "the weights"),
      copies(sizes.copies, "the matrix copies"),
      embedding(kEmbeddingSlots, "the embedding tables"),
      headTables(static_cast<size_t>(shape.depth) * kHeads, "the relation tables"),
      actor(1, "the actor tables"),
      events(shape.embedding[static_cast<int>(EmbeddingSlot::kEvent)], capacity.events, capacity.rows, shape.depth),
      offsets(shape.codes, capacity.transitions),
      river(capacity.rows, capacity.transitions, events.firstFixed()) {}

void Network::publish(const NetworkShape& shape, const void* source, gpu::Stream stream) {
  weights.reset();
  PRISM_GPU(gpu::copy(bytes.data(), source, bytes.count(), gpu::hostToDevice, stream));
  PRISM_GPU(gpu::synchronize(stream));
  WeightReader reader(source, bytes.data());
  MatrixCopies matrices(copies.span(), stream);
  auto published = std::make_unique<const NetworkWeights>(shape, reader, matrices);
  PRISM_GPU(gpu::copy(embedding.data(), published->embedding.data(), sizeof(published->embedding), gpu::hostToDevice,
                      stream));
  for (int l = 0; l < shape.depth; ++l) {
    launchHeadTables({published->layers[l].relation, published->tileRelation, heads(l), kHeads, kLogitScale}, stream);
  }
  river.publish(published->river, stream);
  offsets.publish(published->offsets, published->rereadOffsets, stream);
  actor::launchActorTables(published->actor.data, actor.data(), stream);
  events.discard();
  PRISM_GPU(gpu::synchronize(stream));
  weights = std::move(published);
}

TransitionPlan::TransitionPlan(const InputSchema& input, int networks, IntReader& declaration, gpu::Stream stream)
    : schema_(input),
      shape_(input, declaration),
      capacity_(declaration),
      sizes_(shape_),
      stream_(stream),
      boardTables_(stream),
      projection_(static_cast<size_t>(kHidden) * kProjected, "the projection"),
      input_(capacity_.bytes, "the input"),
      residual_((tokens(capacity_) + capacity_.events) * kHidden, "the residuals"),
      notes_(capacity_.rows, "the key notes"),
      query_(tokens(capacity_) * kAttention, "the queries"),
      attention_(tokens(capacity_) * kAttention, "the attention outputs"),
      state_(tokens(capacity_) * kHidden, "the states"),
      memory_(tokens(capacity_) * 2 * kAttention, "the candidate keys"),
      rereadMemory_(tokens(capacity_) * 2 * kAttention, "the reread keys"),
      statics_(static_cast<size_t>(capacity_.transitions) * kHidden, "the transition embeddings"),
      candidates_(static_cast<size_t>(capacity_.transitions) * kAttention, "the candidate attention"),
      transition_(static_cast<size_t>(capacity_.transitions) * kHidden, "the transitions"),
      gates_(static_cast<size_t>(capacity_.rows) * shape_.product * kGateSlots, "the product gates"),
      transitionValues_(capacity_.transitions, "the transition values"),
      output_(static_cast<size_t>(capacity_.actions) * (1 + kHidden), "the outputs") {
  networks_.reserve(networks);
  for (int n = 0; n < networks; ++n) networks_.emplace_back(shape_, sizes_, capacity_);
}

void TransitionPlan::publish(int network, const void* weights, size_t bytes) {
  require(bytes == sizes_.bytes,
          "a network needs " + std::to_string(sizes_.bytes) + " bytes of weights, got " + std::to_string(bytes));
  networks_[network].publish(shape_, weights, stream_);
}

void TransitionPlan::check(const void* input, const Batch& batch, const Output& output) const {
  capacity_.check(schema_, batch);
  require(output.learnerActions >= 0 && output.learnerActions <= batch.actions, "invalid number of learner actions");
  checkRows(schema_, batch, input, [&](int row, const int32_t* cells) {
    require(cells[schema_.row.events] <= kMaxRowTokens - kFixed, "row " + std::to_string(row) + " has too many events");
    const int first = cells[schema_.row.firstAction];
    require(first >= output.learnerActions || first + cells[schema_.row.actions] <= output.learnerActions,
            "the learner actions end inside row " + std::to_string(row));
  });
}

void TransitionPlan::submit(const void* input, const Batch& batch, NetworkRange networks, const Output& output) {
  check(input, batch, output);
  const auto first = networks_.begin() + networks.first;
  const auto end = first + networks.count;
  for (auto network = first; network != end; ++network) {
    require(network->weights != nullptr, "a network has no weights");
  }
  if (output.projection != nullptr) loadProjection(output.projection);
  PRISM_GPU(gpu::copy(input_.data(), input, batch.bytes, gpu::hostToDevice, stream_));
  const InputView view(schema_, batch, input_.data());
  float* values = output.values;
  for (auto network = first; network != end; ++network) {
    try {
      encode(view, *network);
      readCandidates(view, *network);
      score(view, *network, output, values);
    } catch (...) {
      // 計算し終えていないイベントの行が、表に残っているかもしれない。
      network->events.discard();
      throw;
    }
    values += output.perNetwork(batch.actions);
  }
}

void TransitionPlan::loadProjection(const float* projection) {
  const size_t count = projection_.count();
  if (!loadedProjection_.empty() && std::memcmp(loadedProjection_.data(), projection, count * sizeof(float)) == 0) {
    return;
  }
  loadedProjection_.clear();
  PRISM_GPU(gpu::copy(projection_.data(), projection, count * sizeof(float), gpu::hostToDevice, stream_));
  PRISM_GPU(gpu::synchronize(stream_));
  loadedProjection_.assign(projection, projection + count);
}

void TransitionPlan::encode(const InputView& input, Network& network) {
  const NetworkWeights& w = *network.weights;
  EventTable& events = network.events;
  const Batch& batch = input.batch();
  const TokenLayout layout = input.tokens();
  const int fixed = layout.rows * kFixed;

  events.find(input, stream_);
  const auto from = [&](int token) { return residual_.from(static_cast<size_t>(token) * kHidden); };
  launchEmbedding({network.embedding.data(),
                   network.bytes.span(),
                   embedding::inputBytes(input),
                   {layout.rows, layout.rows * kSeats, layout.rows * kTiles, batch.events, batch.transitions},
                   {from(0), from(layout.rows), from(layout.rows * kFirstTile), from(fixed), statics_.span()},
                   events.missing(),
                   events.keyValues(0),
                   shape_.epsilon},
                  stream_);
  launchKeyNotes({input.span<uint8_t>(Section::kRelation), schema_.relation, input.rows(), events.rows(), notes_.span(),
                  layout, events.firstFixed()},
                 stream_);
  for (int l = 1; l < shape_.depth; ++l) {
    const LayerWeights& layer = w.layers[l];
    launchEventKeyValues(
        {from(fixed), layer.projection.from(static_cast<size_t>(kAttention) * kHidden),
         layer.projectionBias.from(kAttention), events.keyValues(l), events.missing(), batch.events, shape_.epsilon},
        stream_);
  }

  network.river.mix({residual_.span(), notes_.span(), events.missing(), layout, batch.events, shape_.epsilon}, stream_);
  const BoardFacts facts{input.span<uint8_t>(Section::kTileCategory), input.widthOf(Section::kTileCategory),
                         shape_.board};
  for (const BoardWeights& stage : w.entry) mixBoard(stage, facts, layout);
  for (int l = 0; l < shape_.depth; ++l) {
    const LayerWeights& layer = w.layers[l];
    launchProjection({residual_.span(), layer.projection, layer.projectionBias, query_.span(), events.fixedKeyValues(l),
                      layout, shape_.epsilon},
                     stream_);
    launchAttention(
        {query_.span(), events.keyValues(l), notes_.span(), network.heads(l), attention_.span(), layout, kLogitScale},
        stream_);
    launchFeedForward({residual_.span(), attention_.span(), layer.feedForward, fixed, shape_.ffn, shape_.epsilon},
                      stream_);
    mixBoard(layer.board, {}, layout);
  }
  launchMemory({residual_.span(), w.finalNorm, w.memory.weight, w.memory.bias, state_.span(), memory_.span(), layout,
                shape_.epsilon},
               stream_);
}

void TransitionPlan::mixBoard(const BoardWeights& weights, const BoardFacts& facts, const TokenLayout& layout) {
  const size_t firstTile = static_cast<size_t>(layout.rows) * kFirstTile;
  launchBoard({weights, boardTables_.view(), residual_.from(firstTile * kHidden), facts, layout.rows, shape_.epsilon},
              stream_);
}

void TransitionPlan::readCandidates(const InputView& input, Network& network) {
  const NetworkWeights& w = *network.weights;
  const int transitions = input.batch().transitions;
  const TokenLayout layout = input.tokens();
  const Span<const uint8_t> codes = input.span<uint8_t>(Section::kTransitionCode);
  constexpr float kQueryScale = kLogitScale * kLog2e;

  const RiverCosts river =
      network.river.read({state_.span(), input.rows(), input.transitions(), layout, transitions}, stream_);
  launchCandidate({statics_.span(), state_.span(), memory_.span(), candidates_.span(), transition_.span(), w.candidate,
                   network.offsets.find(w.offsets, codes, transitions, stream_), river, input.rows(),
                   input.transitions(), layout, transitions, shape_.candidate, shape_.epsilon, kQueryScale},
                  stream_);
  launchRereadMemory({state_.span(), w.rereadMemory.weight, w.rereadMemory.bias, rereadMemory_.span(), layout},
                     stream_);
  launchReread({transition_.span(), rereadMemory_.span(), network.offsets.reread(), codes, w.reread, input.rows(),
                layout, transitions, shape_.segments.codeWidth, shape_.epsilon, kQueryScale},
               stream_);
  launchStateProduct({shape_.product, w.product, state_.span(), gates_.span(), transition_.span(), input.rows(), layout,
                      transitions, shape_.epsilon},
                     stream_);
}

void TransitionPlan::score(const InputView& input, const Network& network, const Output& output, float* values) {
  const Batch& batch = input.batch();
  actor::launchActor({transition_.span(), network.actor.data(), transitionValues_.span(), batch.transitions}, stream_);
  const ActionArgs actions{input.actions(), transitionValues_.span(), transition_.span(), shape_.temperature,
                           1 / kRoom};
  launchActionValues(actions, batch.actions, output_.span(), stream_);
  const bool projected = output.projection != nullptr;
  launchActionVectors(actions, output.learnerActions, projected ? projection_.data() : nullptr,
                      output_.from(batch.actions), stream_);
  PRISM_GPU(
      gpu::copy(values, output_.data(), output.perNetwork(batch.actions) * sizeof(float), gpu::deviceToHost, stream_));
}

}  // namespace

std::unique_ptr<InferencePlan> openPlan(const InputSchema& input, IntReader& declaration, gpu::Stream stream) {
  const int networks = declaration.read(1, 1 << 10, "the number of networks");
  return std::make_unique<TransitionPlan>(input, networks, declaration, stream);
}

}  // namespace prism::PRISM_RULE::transition
