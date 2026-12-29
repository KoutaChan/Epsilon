package com.epsilon.reviewer.http;

import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import com.sun.net.httpserver.Headers;
import java.io.IOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** ほかのサイトからの要求と、公開していない名前への要求を断る。 */
public class RequestGuardTest {
  private static final String HOST = "reviewer.test";
  private static final String ORIGIN = "https://" + HOST;
  private static final RequestGuard GUARD = new RequestGuard(URI.create(ORIGIN), 8080);

  @DataProvider
  public Object[][] requests() {
    String shared = "/?share=00000000-0000-4000-8000-000000000000";
    Map<String, String> link =
        Map.of(
            "Host", HOST,
            "Sec-Fetch-Site", "cross-site",
            "Sec-Fetch-Mode", "navigate",
            "Sec-Fetch-Dest", "document");
    return new Object[][] {
      {"GET", "/", Map.of("Host", HOST), false, null},
      {"POST", "/api/analyses", Map.of("Host", HOST, "Origin", ORIGIN), false, null},
      {"GET", "/", Map.of("Host", HOST, "Sec-Fetch-Site", "same-origin"), false, null},
      {"GET", "/", Map.of("Host", HOST, "Sec-Fetch-Site", "none"), false, null},
      {"GET", "/", Map.of(), false, ErrorCode.HOST_NOT_ALLOWED},
      {"GET", "/", Map.of("Host", "other.test"), true, ErrorCode.HOST_NOT_ALLOWED},
      {"GET", "/", Map.of("Host", "localhost:8080"), true, null},
      {"GET", "/", Map.of("Host", "[::1]:8080"), true, null},
      {"GET", "/", Map.of("Host", "localhost:8080"), false, ErrorCode.HOST_NOT_ALLOWED},
      {"GET", "/", Map.of("Host", "localhost:9090"), true, ErrorCode.HOST_NOT_ALLOWED},
      {
        "POST",
        "/api/analyses",
        Map.of("Host", HOST, "Origin", "http://" + HOST),
        false,
        ErrorCode.ORIGIN_NOT_ALLOWED
      },
      {
        "GET",
        "/api/history",
        Map.of("Host", HOST, "Sec-Fetch-Site", "same-site"),
        false,
        ErrorCode.ORIGIN_NOT_ALLOWED
      },
      {"GET", shared, link, false, null},
      {"GET", "/?a=1&%73hare=", link, false, null},
      {"POST", shared, link, false, ErrorCode.ORIGIN_NOT_ALLOWED},
      {"GET", "/", link, false, ErrorCode.ORIGIN_NOT_ALLOWED},
      {"GET", "/?a=1%26share=2", link, false, ErrorCode.ORIGIN_NOT_ALLOWED},
      {
        "GET",
        shared,
        Map.of("Host", HOST, "Sec-Fetch-Site", "cross-site", "Sec-Fetch-Mode", "no-cors"),
        false,
        ErrorCode.ORIGIN_NOT_ALLOWED
      }
    };
  }

  /**
   * @param loopback 同じ PC からの要求か
   * @param code 断るときのエラーコード。通すなら null
   */
  @Test(dataProvider = "requests")
  public void onlyRequestsFromTheSiteItselfPass(
      String method, String uri, Map<String, String> headers, boolean loopback, ErrorCode code) {
    var request = new Headers();
    headers.forEach(request::set);
    if (code == null) GUARD.check(method, URI.create(uri), request, loopback);
    else TestReviewer.refused(code, () -> GUARD.check(method, URI.create(uri), request, loopback));
  }

  /** 画面の開発用のサーバーも、frame-ancestors のほかは同じ方針で配る。 */
  @Test
  public void theDevelopmentServerSendsTheSamePolicy() throws IOException {
    String config = Files.readString(Path.of("../web/vite.config.ts"));
    for (String directive : RequestGuard.CONTENT_SECURITY_POLICY.split("; "))
      if (!directive.startsWith("frame-ancestors"))
        Assert.assertTrue(config.contains(directive), directive);
  }
}
