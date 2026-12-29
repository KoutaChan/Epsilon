package com.epsilon.reviewer.http;

import com.epsilon.reviewer.api.Operations;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Reviewer の HTTP サーバ。 */
public final class HttpReviewer implements AutoCloseable {
  private static final int THREADS = 8;
  private static final int BACKLOG = 64;

  private final HttpServer server;
  private final ExecutorService requests =
      Executors.newFixedThreadPool(
          THREADS, Thread.ofPlatform().name("reviewer-http-", 1).factory());

  /** 画面のファイルを読み、受け付けを始める。 */
  public HttpReviewer(ServerConfig config, Operations operations) throws IOException {
    var files = new StaticFiles(config.webDir());
    server = HttpServer.create(new InetSocketAddress(config.host(), config.port()), BACKLOG);
    URI origin = config.publicOrigin(port());
    server.createContext("/", new HttpRouter(origin, port(), operations, files));
    server.setExecutor(requests);
    server.start();
  }

  /** バインドしたポート。 */
  public int port() {
    return server.getAddress().getPort();
  }

  /** 受け付けを止め、処理中の要求が終わるのを待つ。 */
  @Override
  public void close() {
    server.stop(1);
    requests.close();
  }
}
