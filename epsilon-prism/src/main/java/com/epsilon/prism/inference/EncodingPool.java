package com.epsilon.prism.inference;

import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.Tokenizer;
import java.nio.ByteBuffer;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.function.IntFunction;

/** {@link Encoding} と、スレッドごとの {@link Tokenizer} を使い回し、要求を入力に書く。 */
final class EncodingPool {

  private final InputFormat format;
  private final int budget;
  private final IntFunction<ByteBuffer> memory;
  private final ConcurrentLinkedQueue<Encoding> idle = new ConcurrentLinkedQueue<>();
  private final ThreadLocal<Tokenizer> tokenizers;

  /**
   * @param budget 1 回の順伝播のトークンの数の上限。最も長い行の長さに、ほかの行もそろえて数える
   * @param memory バイト数から、入力を置くバッファを作る関数
   * @throws IllegalArgumentException 上限に、最も長い 1 行が入らないとき
   */
  EncodingPool(InputFormat format, int budget, IntFunction<ByteBuffer> memory) {
    if (budget < format.fixedTokens() + format.maxEvents()) {
      throw new IllegalArgumentException("One row does not fit " + budget + " tokens");
    }
    this.format = format;
    this.budget = budget;
    this.memory = memory;
    tokenizers = ThreadLocal.withInitial(() -> new Tokenizer(format));
  }

  /** 空いている作業領域を借りる。無ければ作る。 */
  Encoding borrow() {
    Encoding encoding = idle.poll();
    return encoding != null ? encoding : new Encoding(format, budget, memory);
  }

  /** 作業領域を返す。入力を読む計算が全て終わってから呼ぶ。 */
  void release(Encoding encoding) {
    encoding.end();
    idle.add(encoding);
  }

  /** 呼び出したスレッドで、要求を入力に書く。 */
  void encode(Encoding encoding, Request request) {
    encoding.begin(request);
    encoding.load(0, encoding.rows());
    encoding.pack();
    encoding.write(0, encoding.rows(), tokenizers.get());
  }

  /** ランタイムの符号化のスレッドで、要求を入力に書く。 */
  CompletableFuture<Void> encode(Encoding encoding, Request request, NetworkRuntime runtime) {
    encoding.begin(request);
    return runtime
        .encodeRows(encoding.rows(), encoding::load)
        .thenCompose(
            loaded -> {
              encoding.pack();
              return runtime.encodeRows(
                  encoding.rows(), (from, to) -> encoding.write(from, to, tokenizers.get()));
            });
  }
}
