package com.epsilon.prism.train.collect;

import ai.djl.Device;
import ai.djl.pytorch.engine.PtNDManager;
import ai.djl.pytorch.engine.PtStream;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Resources;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.PrismShape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.List;

/** 1 台の GPU に載せる方策。どの計画も並べたネットワーク全ての重みを持つ。 */
final class KernelPolicies implements Policies {
  private final Device device;
  private final Variant variant;
  private final int rows;
  private final Resources resources = new Resources();

  /** 席とストリームごとの計画。 */
  private final KernelLane[][] lanes;

  private PtNDManager pinned;
  private ModelHeader header;

  /** 最後に読んだ方策の、ネットワークごとの重み。 */
  private ByteBuffer[] weights;

  KernelPolicies(Device device, Variant variant, int streams, int rows) {
    this.device = device;
    this.variant = variant;
    this.rows = rows;
    lanes = new KernelLane[Member.SLOTS][streams];
  }

  @Override
  public int read(PolicyCheckpoint checkpoint) throws IOException {
    try (var owner = Torch.cpu()) {
      var model = PrismNetwork.load(checkpoint.model(), owner);
      var next = model.header();
      checkpoint.readAgariMode(next.shape());
      if (next.format().variant() != variant || !(next.shape() instanceof PrismShape.V4)) {
        throw new IOException("Expected a V4 policy for " + variant + ", found " + next);
      }
      if (header == null) open(next);
      if (!header.shape().equals(next.shape())) {
        throw new IOException(
            "Policy shape changed from " + header.shape() + " to " + next.shape());
      }
      for (int network = 0; network < weights.length; network++) {
        model.write(network, weights[network]);
      }
      return weights.length;
    }
  }

  /** どの方策も同じ形なので、計画は最初の方策を読んだ時に全て作る。 */
  private void open(ModelHeader header) {
    this.header = header;
    pinned = resources.add(Torch.cpu());
    for (int i = 0; i < lanes[0].length; i++) {
      PtStream stream = resources.add(Torch.stream(device));
      for (var slot : lanes) {
        slot[i] = new KernelLane(device, stream, header, rows, pinned, resources);
      }
    }
    weights = new ByteBuffer[header.shape().networks()];
    Arrays.setAll(weights, network -> ByteBuffer.allocateDirect(lanes[0][0].weightBytes()));
  }

  @Override
  public void publish(int slot, int stream) {
    for (int network = 0; network < weights.length; network++) {
      lanes[slot][stream].publish(network, weights[network]);
    }
  }

  @Override
  public List<Inference> ports(int slot, int stream, int network) {
    return lanes[slot][stream].ports(network);
  }

  @Override
  public void close() {
    resources.close();
  }
}
