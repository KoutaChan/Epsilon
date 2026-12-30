package com.epsilon.reviewer.http;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.id.OwnerId;
import com.google.gson.JsonObject;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class HttpReviewerTest {
  private static final String JSON = "application/json";
  private static final String BINARY = "application/octet-stream";

  /** 要求を送るオーナーの Cookie。 */
  private static final String COOKIE = cookie("A".repeat(43));

  private TestServer server;

  @BeforeClass
  public void start() {
    server = new TestServer(folder -> {});
  }

  @AfterClass(alwaysRun = true)
  public void stop() {
    server.close();
  }

  /** 牌譜を取り込んで解析し、結果を読み、共有し、もしもで評価し直し、最後に消す。 */
  @Test
  public void aResultIsMadeReadSharedAndDeleted() {
    byte[] record = TestRecords.played(Variant.TENHOU_3P, 0);
    String recordId = text(ok(send("POST", "/api/records", BINARY, record)), "recordId");
    String jobId =
        text(
            ok(
                post(
                    "/api/analyses",
                    "{\"recordId\":\"%s\",\"modelId\":\"three\",\"revision\":\"r1\"}"
                        .formatted(recordId))),
            "jobId");
    JsonObject job = TestReviewer.await(() -> ok(get("/api/jobs/" + jobId)));
    String resultId = text(job, "resultId");
    String result = "/api/results/" + resultId;
    String shared = "/api/shares/" + resultId;

    Assert.assertEquals(ok(get("/api/history")).getAsJsonArray("results").size(), 1);
    Assert.assertEquals(
        text(ok(get(result + "/share")), "url"), server.origin() + "/?share=" + resultId);
    JsonObject document = TestReviewer.json(get(result).body());
    Assert.assertEquals(text(document, "resultId"), resultId);
    HttpResponse<byte[]> download = get(result + "/download");
    Assert.assertEquals(TestReviewer.json(TestRecords.gunzip(download.body())), document);
    Assert.assertEquals(
        TestServer.header(download, "Content-Disposition"),
        "attachment; filename=\"" + resultId + ".epsilon-reviewer.json.gz\"");

    HttpResponse<byte[]> visited = server.get(shared);
    Assert.assertEquals(TestReviewer.json(visited.body()), document);
    Assert.assertNull(TestServer.header(visited, "Set-Cookie"));
    Assert.assertEquals(TestServer.header(visited, "X-Robots-Tag"), "noindex");
    String edits = "{\"round\":0,\"eventIndex\":2,\"seat\":0,\"edits\":{\"honba\":3}}";
    Assert.assertEquals(
        ok(server.send("POST", shared + "/scenario", utf8(edits), "Content-Type", JSON)),
        ok(post(result + "/scenario", edits)));
    TestServer.assertError(
        server.get(result, "Cookie", cookie("B".repeat(43))), ErrorCode.RESULT_NOT_FOUND);

    String again = text(ok(send("POST", result + "/record", null, new byte[0])), "recordId");
    Assert.assertEquals(
        send("DELETE", "/api/records/" + again, null, new byte[0]).statusCode(), 204);
    Assert.assertEquals(send("DELETE", result, null, new byte[0]).statusCode(), 204);
    TestServer.assertError(get(result), ErrorCode.RESULT_NOT_FOUND);
    TestServer.assertError(server.get(shared), ErrorCode.SHARE_NOT_FOUND);
  }

  /** 文書は gzip のまま送り、同じ文書を持っている相手には送り直さない。 */
  @Test
  public void aDocumentIsSentOnce() {
    String key = "C".repeat(43);
    String path = "/api/results/" + analyzed(key);
    HttpResponse<byte[]> plain = server.get(path, "Cookie", cookie(key));
    HttpResponse<byte[]> gzip =
        server.get(path, "Cookie", cookie(key), "Accept-Encoding", "br, gzip");
    Assert.assertNull(TestServer.header(plain, "Content-Encoding"));
    Assert.assertEquals(TestServer.header(gzip, "Content-Encoding"), "gzip");
    Assert.assertEquals(TestRecords.gunzip(gzip.body()), plain.body());
    String etag = TestServer.header(gzip, "ETag");
    HttpResponse<byte[]> held = server.get(path, "Cookie", cookie(key), "If-None-Match", etag);
    Assert.assertEquals(held.statusCode(), 304);
    Assert.assertEquals(held.body().length, 0);
  }

  @DataProvider
  public Object[][] refused() {
    byte[] analysis =
        utf8("{\"recordId\":\"x\",\"modelId\":\"four\",\"revision\":\"r1\",\"owner\":\"x\"}");
    byte[] scenario = utf8("{\"resultId\":\"x\",\"round\":0,\"eventIndex\":0,\"seat\":0}");
    String unknown = "/api/results/00000000-0000-4000-8000-000000000000";
    return new Object[][] {
      {"GET", "/api/nothing", null, new byte[0], ErrorCode.NOT_FOUND},
      {"GET", "/api/analyses", null, new byte[0], ErrorCode.NOT_FOUND},
      {"GET", unknown, null, new byte[0], ErrorCode.RESULT_NOT_FOUND},
      {"GET", "/api/results/%2e%2e%2fmeta", null, new byte[0], ErrorCode.RESULT_NOT_FOUND},
      {"GET", "/api/jobs/x", null, new byte[0], ErrorCode.JOB_NOT_FOUND},
      {"POST", "/api/records", BINARY, utf8("nothing"), ErrorCode.INVALID_RECORD},
      {"POST", "/api/records", JSON, utf8("{}"), ErrorCode.INVALID_REQUEST},
      {"POST", "/api/records/tenhou", JSON, utf8("{"), ErrorCode.INVALID_REQUEST},
      {"POST", "/api/records/tenhou", BINARY, utf8("{}"), ErrorCode.INVALID_REQUEST},
      {"POST", "/api/analyses", JSON, analysis, ErrorCode.INVALID_REQUEST},
      {"POST", unknown + "/scenario", JSON, scenario, ErrorCode.INVALID_REQUEST},
      {"POST", "/api/analyses", JSON, utf8(" ".repeat(16 * 1024) + "{}"), ErrorCode.INVALID_REQUEST}
    };
  }

  @Test(dataProvider = "refused")
  public void aRefusalHasItsCode(
      String method, String path, String type, byte[] body, ErrorCode code) {
    HttpResponse<byte[]> response = send(method, path, type, body);
    TestServer.assertError(response, code);
    Assert.assertEquals(TestServer.header(response, "Cache-Control"), "no-store");
    Assert.assertEquals(
        TestServer.header(response, "Content-Security-Policy"),
        RequestGuard.CONTENT_SECURITY_POLICY);
    Assert.assertEquals(TestServer.header(response, "X-Content-Type-Options"), "nosniff");
  }

  /** 予期しない失敗は、中身を伝えずに server_error で返す。 */
  @Test
  public void anUnexpectedFailureIsHidden() {
    String key = "D".repeat(43);
    String resultId = analyzed(key);
    server.reviewer.folder.write("data/results/" + resultId + "/record.gz", "not gzip");
    HttpResponse<byte[]> response =
        server.send(
            "POST", "/api/results/" + resultId + "/record", new byte[0], "Cookie", cookie(key));
    TestServer.assertError(response, ErrorCode.SERVER_ERROR);
    Assert.assertFalse(
        new String(response.body(), StandardCharsets.UTF_8).toLowerCase().contains("gzip"));
  }

  /** 正しい Cookie の無い相手には、新しいオーナーの Cookie を渡す。 */
  @Test
  public void anOwnerIsRememberedByACookie() {
    Assert.assertNull(TestServer.header(get("/api/history"), "Set-Cookie"));
    for (String broken : List.of("other=1", OwnerCookie.NAME + "=short")) {
      String issued = TestServer.header(server.get("/api/history", "Cookie", broken), "Set-Cookie");
      Assert.assertTrue(
          issued.matches(
              OwnerCookie.NAME
                  + "=[A-Za-z0-9_-]{43}; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000"),
          issued);
    }
    Assert.assertNull(TestServer.header(server.get("/api/models"), "Set-Cookie"));
  }

  /** 解析した結果の id。 */
  private String analyzed(String key) {
    return server.reviewer.analyze(
        OwnerId.fromCookieKey(key), TestRecords.played(Variant.TENHOU_4P, 0), TestReviewer.FOUR);
  }

  private static String cookie(String key) {
    return OwnerCookie.NAME + "=" + key;
  }

  private HttpResponse<byte[]> get(String path) {
    return server.get(path, "Cookie", COOKIE);
  }

  private HttpResponse<byte[]> post(String path, String json) {
    return send("POST", path, JSON, utf8(json));
  }

  private HttpResponse<byte[]> send(String method, String path, String type, byte[] body) {
    return type == null
        ? server.send(method, path, body, "Cookie", COOKIE)
        : server.send(method, path, body, "Cookie", COOKIE, "Content-Type", type);
  }

  private static JsonObject ok(HttpResponse<byte[]> response) {
    JsonObject json = TestReviewer.json(response.body());
    Assert.assertEquals(response.statusCode(), 200, json.toString());
    return json;
  }

  private static String text(JsonObject json, String name) {
    return json.get(name).getAsString();
  }

  private static byte[] utf8(String text) {
    return text.getBytes(StandardCharsets.UTF_8);
  }
}
