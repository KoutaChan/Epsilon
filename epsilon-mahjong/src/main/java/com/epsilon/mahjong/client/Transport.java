package com.epsilon.mahjong.client;

import java.io.IOException;
import java.time.Duration;

/** サーバへの 1 本の接続。テキストのメッセージを順に読み書きする。 */
public interface Transport extends AutoCloseable {

  /** 受け取ったメッセージと、受け取り始めた時刻（System.nanoTime の値）。 */
  record Frame(String text, long receivedNanos) {}

  /** 受信ごとに待つ時間を指定できる接続。 */
  interface Timed extends Transport {
    /** 次のメッセージを timeout まで待って読む。時間切れか切断なら IOException を投げる。 */
    Frame read(Duration timeout) throws IOException, InterruptedException;
  }

  /** 次のメッセージを待って読む。接続が切れていれば IOException を投げる。 */
  Frame read() throws IOException, InterruptedException;

  /** メッセージを 1 つ送る。複数のスレッドから呼んでもメッセージは混ざらない。 */
  void send(String text) throws IOException;

  /** 接続を閉じ、受信待ちのスレッドを起こす。閉じた後に呼んでもよい。 */
  @Override
  void close();
}
