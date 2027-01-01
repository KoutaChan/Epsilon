package com.epsilon.prism.train.collect;

import com.epsilon.prism.inference.PolicyCheckpoint;
import java.io.IOException;
import java.util.List;

/** 推論の計画の置き場。ストリームごとに席が 2 つあり、次の方策は、打っている局の無い席にだけ載せる。 */
interface Policies extends AutoCloseable {

  /** 次に載せる方策を読み、並べたネットワークの本数を返す。 */
  int read(PolicyCheckpoint checkpoint) throws IOException;

  /** 最後に読んだ方策を、ストリームの席 slot に載せる。 */
  void publish(int slot, int stream);

  /** 指定したネットワークだけで打つ、同時に使える推論の窓口。方策を 1 度読んだ後に呼ぶ。 */
  List<Inference> ports(int slot, int stream, int network);

  @Override
  void close();
}
