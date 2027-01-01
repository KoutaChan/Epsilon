package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import com.epsilon.agent.checkpoint.CheckpointFiles;
import com.epsilon.prism.input.InputFormat;
import java.io.IOException;
import java.nio.file.Path;
import java.util.EnumSet;

/**
 * 打牌の値とゲートの差から、手の価値を組み立てるネットワーク（{@link PrismShape.Composed}）。
 *
 * <p>子の名前と登録の順は、保存したファイルの並びなので変えない。ファイルは後ろに学習だけの頭の重みを持つが、読まない。
 */
final class ComposedNetwork extends PrismNetwork {

  private final int fixedTokens;
  private final TokenEmbedding embedding;
  private final EncoderLayer[] encoders;
  private final FinalNorm finalNorm;
  private final CandidateLayer candidate;

  /** イベントも読み直す段。無ければ null。 */
  private final EventReread reread;

  private final DiscardValue discardValue;
  private final GateValue gates;

  ComposedNetwork(ModelHeader header, PrismShape.Composed shape) {
    super(header);
    InputFormat format = header.format();
    fixedTokens = format.fixedTokens();
    embedding = addChildBlock("stateEmbedding", new TokenEmbedding(shape, format));
    encoders = encoders(shape, format);
    for (int layer = 0; layer < encoders.length; layer++) {
      addChildBlock("encoder" + layer, encoders[layer]);
    }
    finalNorm =
        addChildBlock(
            "finalNorm",
            switch (shape) {
              case PrismShape.V2 ignored -> new FinalNorm(shape);
              case PrismShape.V3 ignored -> new FinalNorm(shape, TokenType.TILE.first(format));
            });
    candidate = addChildBlock("candidate", new CandidateLayer(shape, format));
    reread =
        switch (shape) {
          case PrismShape.V2 ignored -> null;
          case PrismShape.V3 ignored -> addChildBlock("reread", new EventReread(shape, format));
        };
    discardValue = addChildBlock("discardValue", new DiscardValue(shape, format));
    gates = addChildBlock("gates", new GateValue(shape, format));
  }

  private static EncoderLayer[] encoders(PrismShape.Composed shape, InputFormat format) {
    var layers = new EncoderLayer[shape.depth()];
    for (int layer = 0; layer < layers.length; layer++) {
      layers[layer] =
          switch (shape) {
            case PrismShape.V2 v2 ->
                layer < v2.depth() - 1
                    ? EncoderLayer.allTokens(v2, format, v2.ffn())
                    : EncoderLayer.fixedTokens(v2, format, v2.ffn());
            case PrismShape.V3 v3 ->
                layer == 0
                    ? EncoderLayer.allTokens(v3, format, v3.ffn())
                    : EncoderLayer.fixedTokens(v3, format, v3.context(), v3.tile());
          };
    }
    return layers;
  }

  @Override
  NDArray forward(Context context, NetworkInputs inputs, int network) {
    BatchIndex index = inputs.index();
    NDArray tokens = embedding.forward(context, inputs);
    for (EncoderLayer encoder : encoders) tokens = encoder.forward(context, inputs, tokens);
    NDArray states = finalNorm.forward(context, Context.span(tokens, 0, fixedTokens));
    NDArray transitions = candidate.forward(context, inputs, states, null, null);
    if (reread != null) {
      NDArray events =
          index.maxEvents() == 0 ? null : Context.span(tokens, fixedTokens, index.tokens());
      transitions = reread.forward(context, inputs, transitions, states, events);
    }
    NDArray discards = discardValue.forward(context, inputs, transitions);
    NDArray gated =
        index.composed.gates == 0
            ? null
            : gates.forward(context, inputs, transitions, discards, states);
    return index.composed.compose(discards, gated);
  }

  @Override
  void read(Path directory, NDManager manager) throws IOException {
    CheckpointFiles.loadLeadingParameters(directory, this, manager);
  }

  @Override
  void write(int network, WeightWriter out) {
    InputFormat format = header().format();
    embedding.write(out, encoders[0].foldProjection(), EnumSet.allOf(TokenType.class));
    candidate.writeEmbedding(out, format);
    out.codes(format.tileRelationTable());
    for (int layer = 0; layer < encoders.length; layer++) encoders[layer].write(out, layer == 0);
    finalNorm.write(out);
    candidate.write(out);
    if (reread != null) reread.write(out);
    discardValue.write(out);
    gates.write(out);
  }
}
