package com.epsilon.reviewer.http;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.sun.net.httpserver.Headers;
import java.net.URI;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

/** 全ての応答にセキュリティのヘッダーを付け、ほかのサイトからの要求と、公開していない名前への要求を断る。 */
final class RequestGuard {
  static final String CONTENT_SECURITY_POLICY =
      "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'"
          + " data: blob:; font-src 'self'; connect-src 'self'; worker-src 'self' blob:;"
          + " object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'";

  private final String scheme;
  private final Set<String> publicHosts;

  /** 同じ PC からの要求にだけ認める Host も足したもの。 */
  private final Set<String> loopbackHosts;

  /**
   * @param origin 画面を公開している origin
   * @param port バインドしたポート
   */
  RequestGuard(URI origin, int port) {
    scheme = origin.getScheme();
    publicHosts = Set.of(origin.getRawAuthority());
    loopbackHosts = new HashSet<>(publicHosts);
    for (String host : List.of("localhost", "127.0.0.1", "[::1]"))
      loopbackHosts.add(host + ":" + port);
  }

  /** @throws ReviewerException host_not_allowed・origin_not_allowed */
  void protect(Exchange exchange) {
    Headers response = exchange.response();
    response.set("X-Content-Type-Options", "nosniff");
    response.set("Referrer-Policy", "no-referrer");
    response.set("Content-Security-Policy", CONTENT_SECURITY_POLICY);
    if (sharedPage(exchange.uri()) || sharedApi(exchange.uri().getPath()))
      response.set("X-Robots-Tag", "noindex");
    check(exchange.method(), exchange.uri(), exchange.request(), exchange.loopback());
  }

  /** @param loopback 同じ PC からの要求か */
  void check(String method, URI uri, Headers request, boolean loopback) {
    String host = request.getFirst("Host");
    if (host == null || !(loopback ? loopbackHosts : publicHosts).contains(host))
      throw new ReviewerException(ErrorCode.HOST_NOT_ALLOWED);
    String origin = request.getFirst("Origin");
    if (origin != null && !origin.equals(scheme + "://" + host))
      throw new ReviewerException(ErrorCode.ORIGIN_NOT_ALLOWED);
    String site = request.getFirst("Sec-Fetch-Site");
    boolean sameSite = site == null || site.equals("same-origin") || site.equals("none");
    if (!sameSite && !(method.equals("GET") && sharedPage(uri) && navigation(request)))
      throw new ReviewerException(ErrorCode.ORIGIN_NOT_ALLOWED);
  }

  /** ほかのサイトのリンクから、ページを開こうとしているか。 */
  private static boolean navigation(Headers request) {
    return "navigate".equals(request.getFirst("Sec-Fetch-Mode"))
        && "document".equals(request.getFirst("Sec-Fetch-Dest"));
  }

  static boolean sharedApi(String path) {
    return path.startsWith("/api/shares/");
  }

  /** 共有リンク（/?share=&lt;id&gt;）のページか。画面の URLSearchParams と同じように、項目に分けてから名前を戻す。 */
  private static boolean sharedPage(URI uri) {
    String query = uri.getRawQuery();
    return uri.getPath().equals("/")
        && query != null
        && Stream.of(query.split("&"))
            .map(field -> URLDecoder.decode(field.split("=", 2)[0], StandardCharsets.UTF_8))
            .anyMatch("share"::equals);
  }
}
