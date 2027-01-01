package com.epsilon.mahjong.client;

import java.io.IOException;
import java.net.SocketTimeoutException;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;

/** テスト用の偽の接続。用意したメッセージを順に読ませ、送られたメッセージを記録する。読ませるメッセージが尽きると接続が切れる。 */
public final class FakeTransport implements Transport.Timed {

  private final ArrayDeque<String> frames;
  private final boolean stalls;
  private final List<String> sent = new ArrayList<>();
  private boolean closed;

  public FakeTransport(List<String> frames) {
    this(frames, false);
  }

  private FakeTransport(List<String> frames, boolean stalls) {
    this.frames = new ArrayDeque<>(frames);
    this.stalls = stalls;
  }

  /**
   * メッセージが尽きても切れない接続（Ping にだけ応え続ける相手）。尽きた後は、時間を指定した受信を時間切れにする。時間を指定しない受信は
   * 終わらないので、待たずに AssertionError を投げる。
   */
  public static FakeTransport stalling(List<String> frames) {
    return new FakeTransport(frames, true);
  }

  @Override
  public Frame read() throws IOException {
    if (closed || frames.isEmpty()) {
      if (stalls && !closed) {
        throw new AssertionError("A read without a timeout never ends on a stalled connection");
      }
      throw new IOException("The fake connection is closed");
    }
    return new Frame(frames.removeFirst(), System.nanoTime());
  }

  @Override
  public Frame read(Duration timeout) throws IOException {
    if (stalls && !closed && frames.isEmpty()) {
      throw new SocketTimeoutException("The fake peer sends nothing within " + timeout);
    }
    return read();
  }

  @Override
  public synchronized void send(String text) {
    sent.add(text);
  }

  @Override
  public void close() {
    closed = true;
  }

  /** 送られたメッセージを、送られた順に返す。 */
  public synchronized List<String> sent() {
    return List.copyOf(sent);
  }

  public boolean closed() {
    return closed;
  }
}
