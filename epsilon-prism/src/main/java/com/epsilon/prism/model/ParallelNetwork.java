package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import com.epsilon.agent.checkpoint.CheckpointFiles;
import java.io.IOException;
import java.nio.file.Path;

/** 同じ形の {@link TransitionNetwork} を並べたネットワーク（{@link PrismShape.V4}）。 */
final class ParallelNetwork extends PrismNetwork {

  private final TransitionNetwork[] networks;

  ParallelNetwork(ModelHeader header, PrismShape.V4 shape) {
    super(header);
    networks = new TransitionNetwork[shape.networks()];
    for (int network = 0; network < networks.length; network++) {
      networks[network] =
          addChildBlock("network" + network, new TransitionNetwork(shape, header.format()));
    }
  }

  @Override
  NDArray forward(Context context, NetworkInputs inputs, int network) {
    return networks[network].forward(context, inputs);
  }

  @Override
  void read(Path directory, NDManager manager) throws IOException {
    CheckpointFiles.loadParameters(directory, this, manager);
  }

  @Override
  void write(int network, WeightWriter out) {
    networks[network].write(out);
  }
}
