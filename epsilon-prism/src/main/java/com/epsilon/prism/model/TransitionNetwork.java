package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import com.epsilon.prism.input.InputFormat;
import java.util.EnumSet;

/**
 * {@link PrismShape.V4} の、並べる 1 本のネットワーク。
 *
 * <pre>
 * トークンの埋め込み → 河の盤 → 牌の盤 2 段 → (Attention と FFN の層 → 牌の盤) × depth → RMSNorm
 *   → 遷移が局・席・牌を読む層 2 つ → 局と席の状態との積 → 遷移の価値 v(t)
 * 手の価値 = Σ_t softmax_t(v(t)/τ)·v(t)                     t は手の遷移
 * </pre>
 *
 * <p>イベントのトークンは更新せず、埋め込みのまま読む。
 */
public final class TransitionNetwork extends Module {

  /** 手の遷移の価値を混ぜる softmax の温度 τ。 */
  public static final float TEMPERATURE = .002f;

  /** 幹の最初の層の前に置く、牌の盤の段の数。 */
  public static final int ENTRY_BOARDS = 2;

  private final InputFormat format;
  private final TokenEmbedding embedding;
  private final RiverReader river;
  private final BoardMix[] boards;
  private final EncoderLayer[] encoders;
  private final FinalNorm finalNorm;
  private final RiverCost riverCost;
  private final CandidateLayer candidate;
  private final CandidateSegments segments;
  private final CandidateReread reread;
  private final StateProduct product;
  private final TransitionValue value;

  public TransitionNetwork(PrismShape.V4 shape, InputFormat format) {
    this.format = format;
    embedding = addChildBlock("embedding", new TokenEmbedding(shape, format));
    river = addChildBlock("river", new RiverReader(shape, format));
    boards = new BoardMix[ENTRY_BOARDS + shape.depth()];
    encoders = new EncoderLayer[shape.depth()];
    int facts = BoardFacts.count(format.variant());
    for (int board = 0; board < ENTRY_BOARDS; board++) {
      boards[board] = addChildBlock("board" + board, new BoardMix(shape, format, facts));
    }
    for (int layer = 0; layer < encoders.length; layer++) {
      encoders[layer] =
          addChildBlock("encoder" + layer, EncoderLayer.fixedTokens(shape, format, shape.ffn()));
      int board = ENTRY_BOARDS + layer;
      boards[board] = addChildBlock("board" + board, new BoardMix(shape, format, 0));
    }
    finalNorm = addChildBlock("finalNorm", new FinalNorm(shape));
    riverCost = addChildBlock("riverCost", new RiverCost(shape, format, shape.river()));
    candidate = addChildBlock("candidate", new CandidateLayer(shape, format));
    segments = addChildBlock("segments", new CandidateSegments(shape, format));
    reread = addChildBlock("reread", new CandidateReread(shape, format));
    product = addChildBlock("product", new StateProduct(shape, format, shape.product()));
    value = addChildBlock("value", new TransitionValue(shape));
  }

  /** 幹の状態 [行, 固定トークン, H]、遷移の表現 [遷移, H] と価値 [遷移]、手の価値 [手]。 */
  public record Output(NDArray states, NDArray transitions, NDArray values, NDArray actions) {}

  /** 手の価値 [手]（FP32）。 */
  NDArray forward(Context context, NetworkInputs inputs) {
    return evaluate(context, inputs).actions();
  }

  /** 学習の頭が読む途中の表現も含めて、1 本の順伝播の結果を返す。 */
  public Output evaluate(Context context, NetworkInputs inputs) {
    NDArray tokens = embedding.forward(context, inputs);
    NDArray cells = river.read(context, inputs, tokens);
    tokens = river.add(context, tokens, cells);
    NDArray facts = BoardFacts.of(context, inputs);
    for (int board = 0; board < ENTRY_BOARDS; board++) {
      tokens = boards[board].forward(context, inputs, tokens, facts);
    }
    for (int layer = 0; layer < encoders.length; layer++) {
      tokens = encoders[layer].forward(context, inputs, tokens);
      tokens = boards[ENTRY_BOARDS + layer].forward(context, inputs, tokens, null);
    }
    NDArray states = finalNorm.forward(context, Context.span(tokens, 0, format.fixedTokens()));
    NDArray cost = riverCost.forward(context, inputs, cells, states);
    NDArray transitions = candidate.forward(context, inputs, states, segments, cost);
    transitions = reread.forward(context, inputs, transitions, states);
    transitions = product.add(context, inputs, transitions, states);
    NDArray values = value.forward(context, context.toFloat(transitions));
    NDArray actions =
        inputs.index().actions.mix(values.expandDims(1), values, TEMPERATURE).reshape(-1);
    return new Output(states, transitions, values, actions);
  }

  /** カーネルが読む重みを書く。 */
  void write(WeightWriter out) {
    embedding.write(out, encoders[0].foldKeyValues(), EnumSet.of(TokenType.EVENT));
    candidate.writeEmbedding(out, format);
    out.codes(format.tileRelationTable());
    river.write(out);
    riverCost.write(out);
    for (int board = 0; board < ENTRY_BOARDS; board++) boards[board].write(out);
    for (int layer = 0; layer < encoders.length; layer++) {
      encoders[layer].write(out, false);
      boards[ENTRY_BOARDS + layer].write(out);
    }
    finalNorm.write(out);
    candidate.write(out);
    segments.write(out);
    reread.write(out);
    product.write(out);
    value.write(out);
  }
}
