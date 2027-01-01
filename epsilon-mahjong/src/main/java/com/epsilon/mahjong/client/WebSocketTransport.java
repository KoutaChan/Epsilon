package com.epsilon.mahjong.client;

import java.io.IOException;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.WebSocket;
import java.net.http.WebSocketHandshakeException;
import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * JDK の WebSocket を使う接続。テキストのメッセージは受けた順に読む。接続が切れたら、残りのメッセージを読み終えた後で
 * IOException を投げる。Ping を送る間隔を指定した接続では、読むメッセージがその間隔だけ無いたびに read が Ping を送り、次の
 * 間隔のうちに相手から何も届かなければ、接続が切れたものとして IOException を投げる。時間を指定した read は、相手が Ping に応えて
 * いても、その時間のうちにメッセージが届かなければ IOException を投げる。
 */
public final class WebSocketTransport implements Transport.Timed, WebSocket.Listener {

  /** ハンドシェイクを拒まれたとき、認証ヘッダーを持つ要求や応答を残さずに HTTP の状態だけを伝える。 */
  public static final class HandshakeFailure extends IOException {

    private final int status;

    private HandshakeFailure(int status) {
      super("WebSocket handshake failed: HTTP " + status);
      this.status = status;
    }

    public int status() {
      return status;
    }
  }

  /** 接続・送信・切断の応答を待つ時間。 */
  private static final Duration TIMEOUT = Duration.ofSeconds(30);

  private static final Duration CLOSE_TIMEOUT = Duration.ofSeconds(2);

  /** 来ることのない長さ。Ping を送らない接続の間隔と、時間を指定しない read の上限に使う。 */
  private static final Duration NEVER = Duration.ofNanos(Long.MAX_VALUE);

  /** 接続が切れたことを表す目印のフレーム。 */
  private static final Frame CLOSED = new Frame(null, 0);

  private final HttpClient client = HttpClient.newBuilder().connectTimeout(TIMEOUT).build();
  private final BlockingQueue<Frame> incoming = new LinkedBlockingQueue<>();
  private final CountDownLatch closed = new CountDownLatch(1);
  private final Duration pingInterval;

  /** 組み立て中のメッセージ。WebSocket は 1 つのメッセージを分けて届けることがある。受信のスレッドだけが触る。 */
  private final StringBuilder buffer = new StringBuilder();

  private WebSocket socket;
  private long receivedNanos;

  /** 相手から最後にフレーム（メッセージの断片・Ping・Pong）が届いた時刻（System.nanoTime の値）。 */
  private volatile long heardNanos;

  private volatile boolean closing;
  private volatile boolean connected;
  private volatile IOException failure = new IOException("WebSocket connection closed");

  private WebSocketTransport(Duration pingInterval) {
    this.pingInterval = pingInterval;
  }

  /** 指定のヘッダーを付けて接続する。Ping は送らない。接続に失敗したか時間切れなら IOException を投げる。 */
  public static WebSocketTransport connect(URI uri, Map<String, String> headers)
      throws IOException, InterruptedException {
    return connect(uri, headers, NEVER);
  }

  /**
   * 指定のヘッダーを付けて接続する。接続に失敗したか時間切れなら IOException を投げる。
   *
   * @param pingInterval read が Ping を送るまでの、読むメッセージの無い時間。Ping の後、同じ時間のうちに相手から何も届かなければ、
   *     read は IOException を投げる
   */
  public static WebSocketTransport connect(
      URI uri, Map<String, String> headers, Duration pingInterval)
      throws IOException, InterruptedException {
    WebSocketTransport transport = new WebSocketTransport(pingInterval);
    CompletableFuture<WebSocket> opening = null;
    try {
      WebSocket.Builder builder = transport.client.newWebSocketBuilder().connectTimeout(TIMEOUT);
      headers.forEach(builder::header);
      opening = builder.buildAsync(uri, transport);
      transport.socket = opening.get(TIMEOUT.toSeconds(), TimeUnit.SECONDS);
      return transport;
    } catch (ExecutionException failure) {
      transport.close();
      for (Throwable cause = failure.getCause(); cause != null; cause = cause.getCause()) {
        if (cause instanceof WebSocketHandshakeException handshake) {
          throw new HandshakeFailure(handshake.getResponse().statusCode());
        }
      }
      throw failed("connection", failure.getCause());
    } catch (TimeoutException failure) {
      opening.cancel(true);
      transport.close();
      throw new IOException("WebSocket connection timed out");
    } catch (InterruptedException | RuntimeException failure) {
      if (opening != null) {
        opening.cancel(true);
      }
      transport.close();
      if (failure instanceof InterruptedException interrupted) {
        throw interrupted;
      }
      throw new IllegalArgumentException("Invalid WebSocket connection parameters");
    }
  }

  /** 下位の例外にはヘッダーや送受信の本文が含まれうるので、操作と例外の種類だけを伝える。 */
  private static IOException failed(String operation, Throwable failure) {
    return new IOException(
        "WebSocket " + operation + " failed: " + failure.getClass().getSimpleName());
  }

  @Override
  public Frame read() throws IOException, InterruptedException {
    return read(NEVER);
  }

  /** メッセージが 1 つ届くまでの時間に上限を設ける。待つ間に Ping への応えが届いても、上限は延びない。 */
  @Override
  public Frame read(Duration timeout) throws IOException, InterruptedException {
    long started = System.nanoTime();
    long limit = timeout.toNanos();
    long interval = pingInterval.toNanos();
    Frame frame = poll(Math.min(limit, interval));
    while (frame == null) {
      long pinged = System.nanoTime();
      if (pinged - started >= limit) {
        throw new SocketTimeoutException("WebSocket received no message within " + timeout);
      }
      ping();
      long left = limit - (System.nanoTime() - started);
      frame = poll(Math.min(left, interval));
      if (frame == null && left > interval && heardNanos - pinged < 0) {
        throw new IOException("WebSocket peer sent nothing within " + pingInterval + " of a ping");
      }
    }
    return frame;
  }

  private Frame poll(long nanos) throws IOException, InterruptedException {
    if (!connected && incoming.isEmpty()) {
      throw failure;
    }
    Frame frame = incoming.poll(nanos, TimeUnit.NANOSECONDS);
    if (frame == CLOSED) {
      throw failure;
    }
    return frame;
  }

  /** Ping を送る。相手は Pong で応える。 */
  private synchronized void ping() throws IOException, InterruptedException {
    if (!connected) {
      throw failure;
    }
    try {
      socket.sendPing(ByteBuffer.allocate(0)).get(TIMEOUT.toSeconds(), TimeUnit.SECONDS);
    } catch (ExecutionException | TimeoutException | RuntimeException failure) {
      throw failed("ping", failure);
    }
  }

  @Override
  public synchronized void send(String text) throws IOException {
    if (!connected) {
      throw failure;
    }
    try {
      socket.sendText(text, true).get(TIMEOUT.toSeconds(), TimeUnit.SECONDS);
    } catch (InterruptedException interrupted) {
      Thread.currentThread().interrupt();
      throw disconnect(new IOException("Interrupted while sending"));
    } catch (ExecutionException | TimeoutException | RuntimeException failure) {
      throw disconnect(failed("send", failure));
    }
  }

  /** 切断を送って相手の応答を少し待ち、ソケットと HTTP のリソースを解放する。 */
  @Override
  public synchronized void close() {
    if (closing) {
      return;
    }
    closing = true;
    connected = false;
    incoming.offer(CLOSED);
    if (socket != null) {
      try {
        socket
            .sendClose(WebSocket.NORMAL_CLOSURE, "bye")
            .get(CLOSE_TIMEOUT.toSeconds(), TimeUnit.SECONDS);
        closed.await(CLOSE_TIMEOUT.toSeconds(), TimeUnit.SECONDS);
      } catch (InterruptedException interrupted) {
        Thread.currentThread().interrupt();
      } catch (ExecutionException | TimeoutException | RuntimeException unanswered) {
        // 相手が切断に応えなくても、finally の abort でリソースを解放する。
      } finally {
        socket.abort();
        socket = null;
      }
    }
    client.shutdownNow();
  }

  @Override
  public synchronized void onOpen(WebSocket webSocket) {
    if (closing) {
      webSocket.abort();
      return;
    }
    socket = webSocket;
    heardNanos = System.nanoTime();
    connected = true;
    webSocket.request(1);
  }

  @Override
  public CompletionStage<?> onText(WebSocket webSocket, CharSequence data, boolean last) {
    heardNanos = System.nanoTime();
    if (buffer.isEmpty()) {
      receivedNanos = System.nanoTime();
    }
    buffer.append(data);
    if (last) {
      incoming.offer(new Frame(buffer.toString(), receivedNanos));
      buffer.setLength(0);
    }
    webSocket.request(1);
    return null;
  }

  @Override
  public CompletionStage<?> onPing(WebSocket webSocket, ByteBuffer message) {
    heardNanos = System.nanoTime();
    webSocket.request(1);
    return null;
  }

  @Override
  public CompletionStage<?> onPong(WebSocket webSocket, ByteBuffer message) {
    heardNanos = System.nanoTime();
    webSocket.request(1);
    return null;
  }

  @Override
  public CompletionStage<?> onClose(WebSocket webSocket, int statusCode, String reason) {
    connected = false;
    closed.countDown();
    incoming.offer(CLOSED);
    return null;
  }

  @Override
  public void onError(WebSocket webSocket, Throwable error) {
    closed.countDown();
    disconnect(failed("receive", error));
  }

  /** 送信と受信のどちらで失敗しても、待っている read に失敗を伝える。 */
  private IOException disconnect(IOException error) {
    failure = error;
    connected = false;
    incoming.offer(CLOSED);
    return error;
  }
}
