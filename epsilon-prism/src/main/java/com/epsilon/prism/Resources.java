package com.epsilon.prism;

import java.util.ArrayDeque;
import java.util.Deque;

/** 開いた物をまとめて持ち、開いたのと逆の順に閉じる。途中で失敗しても、残りを全て閉じる。 */
public final class Resources implements AutoCloseable {

  private final Deque<AutoCloseable> opened = new ArrayDeque<>();

  /** 開いた物を加え、そのまま返す。 */
  public <T extends AutoCloseable> T add(T resource) {
    opened.push(resource);
    return resource;
  }

  /** 開いている途中で失敗したときに、それまでに開いた物を閉じる。閉じるときの失敗は、元の失敗に付ける。 */
  public void closeAfter(Throwable failure) {
    try {
      close();
    } catch (RuntimeException | Error closing) {
      failure.addSuppressed(closing);
    }
  }

  @Override
  public void close() {
    Throwable failure = null;
    while (!opened.isEmpty()) {
      try {
        opened.pop().close();
      } catch (Throwable closing) {
        if (closing instanceof InterruptedException) Thread.currentThread().interrupt();
        if (failure == null) failure = closing;
        else failure.addSuppressed(closing);
      }
    }
    switch (failure) {
      case null -> {}
      case RuntimeException problem -> throw problem;
      case Error problem -> throw problem;
      default -> throw new IllegalStateException("Cannot close the resources", failure);
    }
  }
}
