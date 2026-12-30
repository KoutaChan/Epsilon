package com.epsilon.reviewer.record;

import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import org.testng.Assert;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 手元の HTTP サーバを天鳳の代わりにして、応答ごとの扱いを確かめる。 */
public class TenhouFetcherTest {
  private static final byte[] RECORD = "<mjloggm/>".getBytes(StandardCharsets.UTF_8);

  private HttpServer server;
  private TenhouFetcher fetcher;

  /** 今の応答。 */
  private Answer answer;

  @FunctionalInterface
  private interface Answer {
    void send(HttpExchange exchange) throws IOException;
  }

  @BeforeClass
  public void start() throws IOException {
    server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
    server.createContext(
        "/",
        exchange -> {
          try (exchange) {
            answer.send(exchange);
          }
        });
    server.start();
    fetcher = new TenhouFetcher(origin(), false);
  }

  @AfterClass(alwaysRun = true)
  public void stop() {
    fetcher.close();
    server.stop(0);
  }

  @Test
  public void aGzippedBodyIsInflated() {
    answer =
        exchange -> {
          exchange.getResponseHeaders().set("Content-Encoding", "gzip");
          send(exchange, 200, TestRecords.gzip(RECORD));
        };
    Assert.assertEquals(fetch(fetcher), RECORD);
  }

  @Test
  public void redirectsAreFollowedInsideTheHost() {
    answer =
        exchange -> {
          if (exchange.getRequestURI().getPath().equals("/moved")) send(exchange, 200, RECORD);
          else redirect(exchange, "/moved");
        };
    Assert.assertEquals(fetch(fetcher), RECORD);
  }

  @DataProvider
  public Object[][] failures() {
    return new Object[][] {
      {status(404), ErrorCode.RECORD_NOT_FOUND},
      {status(403), ErrorCode.RECORD_ACCESS_DENIED},
      {status(500), ErrorCode.FETCH_FAILED},
      {status(302), ErrorCode.FETCH_FAILED},
      {(Answer) exchange -> redirect(exchange, "/again"), ErrorCode.FETCH_FAILED},
      {(Answer) exchange -> redirect(exchange, "http://other.example/"), ErrorCode.FETCH_FAILED},
      {
        (Answer) exchange -> send(exchange, 200, new byte[RecordImporter.RECORD_LIMIT + 1]),
        ErrorCode.RECORD_TOO_LARGE
      }
    };
  }

  @Test(dataProvider = "failures")
  public void failuresHaveTheirOwnCodes(Answer answer, ErrorCode code) {
    this.answer = answer;
    TestReviewer.refused(code, () -> fetch(fetcher));
  }

  @Test
  public void aPrivateAddressIsNotTenhou() {
    answer = status(200);
    try (var tenhou = new TenhouFetcher(origin(), true)) {
      ReviewerException refused = TestReviewer.refused(ErrorCode.FETCH_FAILED, () -> fetch(tenhou));
      Assert.assertTrue(refused.getMessage().contains("disallowed address"), refused.getMessage());
    }
  }

  private URI origin() {
    return URI.create("http://127.0.0.1:" + server.getAddress().getPort());
  }

  private static byte[] fetch(TenhouFetcher fetcher) {
    return fetcher.fetch(new TenhouLogId("2026091512gm-0089-0000-1a2b3c4d"));
  }

  private static Answer status(int status) {
    return exchange -> send(exchange, status, new byte[0]);
  }

  private static void redirect(HttpExchange exchange, String location) throws IOException {
    exchange.getResponseHeaders().set("Location", location);
    send(exchange, 302, new byte[0]);
  }

  private static void send(HttpExchange exchange, int status, byte[] body) throws IOException {
    exchange.sendResponseHeaders(status, body.length == 0 ? -1 : body.length);
    if (body.length > 0) exchange.getResponseBody().write(body);
  }
}
