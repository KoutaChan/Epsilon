package com.epsilon.reviewer.http;

import com.epsilon.reviewer.error.ErrorCode;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class StaticFilesTest {
  private TestServer server;

  @BeforeClass
  public void start() {
    server =
        new TestServer(
            folder -> {
              folder.write("web/index.html", "index");
              folder.write("web/assets/app.js", "script");
              folder.write("web/assets/app.js.br", "brotli");
              folder.write("web/assets/app.js.gz", "gzip");
              folder.write("web/tiles/1m.png", "tile");
              folder.write("web/stale.css", "style");
              Path stale = folder.write("web/stale.css.gz", "old style");
              Assert.assertTrue(stale.toFile().setLastModified(0));
              folder.write("secret.txt", "secret");
            });
  }

  @AfterClass(alwaysRun = true)
  public void stop() {
    server.close();
  }

  @DataProvider
  public Object[][] files() {
    return new Object[][] {
      {"/", "", "index", null, "no-cache", "text/html; charset=utf-8"},
      {"/history", "", "index", null, "no-cache", "text/html; charset=utf-8"},
      {
        "/assets/app.js",
        "gzip, br",
        "brotli",
        "br",
        "public, max-age=31536000, immutable",
        "text/javascript; charset=utf-8"
      },
      {
        "/assets/app.js",
        "br;q=0, *",
        "gzip",
        "gzip",
        "public, max-age=31536000, immutable",
        "text/javascript; charset=utf-8"
      },
      {
        "/assets/app.js",
        "identity",
        "script",
        null,
        "public, max-age=31536000, immutable",
        "text/javascript; charset=utf-8"
      },
      {"/tiles/1m.png", "", "tile", null, "public, max-age=604800", "image/png"},
      {"/stale.css", "gzip", "style", null, "no-cache", "text/css; charset=utf-8"}
    };
  }

  /** 拡張子の無いパスは画面の URL なので、index.html を返す。前のビルドの圧縮は使わない。 */
  @Test(dataProvider = "files")
  public void theBestFormOfAFileIsServed(
      String path, String accepted, String body, String encoding, String cache, String type) {
    HttpResponse<byte[]> response = server.get(path, "Accept-Encoding", accepted);
    Assert.assertEquals(response.statusCode(), 200);
    Assert.assertEquals(new String(response.body(), StandardCharsets.UTF_8), body);
    Assert.assertEquals(TestServer.header(response, "Content-Encoding"), encoding);
    Assert.assertEquals(TestServer.header(response, "Cache-Control"), cache);
    Assert.assertEquals(TestServer.header(response, "Content-Type"), type);
    String etag = TestServer.header(response, "ETag");
    HttpResponse<byte[]> held =
        server.get(path, "Accept-Encoding", accepted, "If-None-Match", "\"other\", " + etag);
    Assert.assertEquals(held.statusCode(), 304);
    HttpResponse<byte[]> head = server.send("HEAD", path, new byte[0], "Accept-Encoding", accepted);
    Assert.assertEquals(head.body().length, 0);
    Assert.assertEquals(TestServer.header(head, "Content-Length"), Integer.toString(body.length()));
  }

  @Test
  public void onlyFilesOfTheUiAreServed() {
    for (String path : List.of("/missing.js", "/assets/app.js.br", "/%2e%2e/secret.txt"))
      TestServer.assertError(server.get(path), ErrorCode.NOT_FOUND);
    TestServer.assertError(server.send("POST", "/", new byte[] {1}), ErrorCode.NOT_FOUND);
  }
}
