package com.epsilon.prism.train.collect;

import java.util.concurrent.atomic.AtomicInteger;

/** 1 本分の方策。これで始めた局と、そこから分かれた枝が全て終わるまで、重みを替えない。 */
final class Policy {
  final int slot;
  final int version;
  final Inference network;
  volatile Worth worth;
  private final AtomicInteger users = new AtomicInteger();

  Policy(int slot, int version, Inference network, Worth worth) {
    this.slot = slot;
    this.version = version;
    this.network = network;
    this.worth = worth;
  }

  Policy retain() {
    users.incrementAndGet();
    return this;
  }

  void release() {
    users.decrementAndGet();
  }

  boolean idle() {
    return users.get() == 0;
  }
}
