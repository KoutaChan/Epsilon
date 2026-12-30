package com.epsilon.reviewer.http;

import com.epsilon.reviewer.TestFolder;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.function.Consumer;
import org.testng.Assert;

/** テスト用の Reviewer を、空いているポートで動かす。 */
final class TestServer implements AutoCloseable {
  final TestReviewer reviewer = new TestReviewer();
  private final HttpReviewer server;
  private final HttpClient client = HttpClient.newHttpClient();

  /** 画面のファイルは、始める前に {@link TestReviewer#folder} の web に置く。 */
  TestServer(Consumer<TestFolder> web) {
    web.accept(reviewer.folder);
    try {
      server =
          new HttpReviewer(
              new ServerConfig("127.0.0.1", 0, null, reviewer.folder.path().resolve("web")),
              reviewer.operations());
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  String origin() {
    return "http://127.0.0.1:" + server.port();
  }

  /** @param headers 名前と値を交互に並べる */
  HttpResponse<byte[]> get(String path, String... headers) {
    return send("GET", path, new byte[0], headers);
  }

  HttpResponse<byte[]> send(String method, String path, byte[] body, String... headers) {
    var request =
        HttpRequest.newBuilder(URI.create(origin() + path))
            .method(
                method,
                body.length == 0
                    ? HttpRequest.BodyPublishers.noBody()
                    : HttpRequest.BodyPublishers.ofByteArray(body));
    if (headers.length > 0) request.headers(headers);
    try {
      return client.send(request.build(), HttpResponse.BodyHandlers.ofByteArray());
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    } catch (InterruptedException stopped) {
      Thread.currentThread().interrupt();
      throw new AssertionError(stopped);
    }
  }

  static String header(HttpResponse<?> response, String name) {
    return response.headers().firstValue(name).orElse(null);
  }

  /** 応答がこのエラーであることを確かめる。 */
  static void assertError(HttpResponse<byte[]> response, ErrorCode code) {
    JsonObject error = TestReviewer.json(response.body()).getAsJsonObject("error");
    Assert.assertEquals(error.get("code").getAsString(), code.code(), error.toString());
    Assert.assertEquals(response.statusCode(), code.status());
  }

  @Override
  public void close() {
    client.close();
    server.close();
    reviewer.close();
  }
}
