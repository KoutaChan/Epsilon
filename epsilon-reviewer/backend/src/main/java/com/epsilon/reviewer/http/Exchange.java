package com.epsilon.reviewer.http;

import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.json.Json;
import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** HTTP の 1 往復。要求を読み、応答を 1 回だけ書く。 */
final class Exchange implements AutoCloseable {
  static final String JSON_TYPE = "application/json; charset=utf-8";

  private final HttpExchange http;
  private final Headers request;
  private final Headers response;
  private boolean started;

  Exchange(HttpExchange http) {
    this.http = http;
    request = http.getRequestHeaders();
    response = http.getResponseHeaders();
  }

  String method() {
    return http.getRequestMethod();
  }

  URI uri() {
    return http.getRequestURI();
  }

  Headers request() {
    return request;
  }

  Headers response() {
    return response;
  }

  boolean loopback() {
    return http.getRemoteAddress().getAddress().isLoopbackAddress();
  }

  /** ステータス行を送り始めたか。送り始めた後は、別の応答を書けない。 */
  boolean started() {
    return started;
  }

  /**
   * 本文を上限まで読む。
   *
   * @param type 求める Content-Type
   * @param limit 受け付ける最大のバイト数
   * @param tooLarge 上限を超えたときのエラーコード
   * @throws ReviewerException {@code tooLarge}・invalid_request（Content-Type が違うか、本文が Content-Length より短い）
   */
  byte[] body(String type, int limit, ErrorCode tooLarge) throws IOException {
    String actual = request.getFirst("Content-Type");
    if (actual == null || !actual.toLowerCase(Locale.ROOT).startsWith(type))
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, "Expected " + type + " content.");
    long declared = declaredLength();
    if (declared > limit) throw new ReviewerException(tooLarge);
    try (InputStream in = http.getRequestBody()) {
      byte[] body = in.readNBytes(limit + 1);
      if (body.length > limit) throw new ReviewerException(tooLarge);
      if (body.length < declared)
        throw new ReviewerException(ErrorCode.INVALID_REQUEST, "The request body ended early.");
      return body;
    }
  }

  /** Content-Length の値。無ければ 0。 */
  private long declaredLength() {
    String text = request.getFirst("Content-Length");
    try {
      return text == null ? 0 : Long.parseLong(text.trim());
    } catch (NumberFormatException failure) {
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, "Invalid Content-Length.");
    }
  }

  /** 相手が圧縮形式 {@code coding} を受け付けるか。その形式の指定が無ければ、* の指定に従う。 */
  boolean accepts(String coding) {
    Map<String, Double> qualities = new HashMap<>();
    for (String header : request.getOrDefault("Accept-Encoding", List.of()))
      for (String entry : header.split(",")) {
        String[] parts = entry.split(";");
        qualities.put(parts[0].trim().toLowerCase(Locale.ROOT), quality(parts));
      }
    return qualities.getOrDefault(coding, qualities.getOrDefault("*", 0.0)) > 0;
  }

  /** Accept-Encoding の 1 項目の q。無ければ 1、数でなければ 0。 */
  private static double quality(String[] parts) {
    for (int i = 1; i < parts.length; i++) {
      String parameter = parts[i].trim();
      if (!parameter.startsWith("q=")) continue;
      try {
        return Double.parseDouble(parameter.substring(2));
      } catch (NumberFormatException malformed) {
        return 0;
      }
    }
    return 1;
  }

  /** 相手が、この ETag の中身を持っているか（If-None-Match の弱い比較）。 */
  boolean has(String etag) {
    String opaque = withoutWeakness(etag);
    for (String header : request.getOrDefault("If-None-Match", List.of()))
      for (String candidate : header.split(",")) {
        String held = candidate.trim();
        if (held.equals("*") || withoutWeakness(held).equals(opaque)) return true;
      }
    return false;
  }

  private static String withoutWeakness(String etag) {
    return etag.startsWith("W/") ? etag.substring(2) : etag;
  }

  /** 本文の無い応答を送る。 */
  void send(int status) throws IOException {
    start(status, -1);
  }

  /** 本文のある応答を送る。HEAD には、本文の代わりに長さだけを返す。 */
  void send(int status, byte[] body) throws IOException {
    if (method().equals("HEAD") || body.length == 0) {
      response.set("Content-Length", Integer.toString(body.length));
      start(status, -1);
      return;
    }
    start(status, body.length);
    try (OutputStream out = http.getResponseBody()) {
      out.write(body);
    }
  }

  /** 長さの分からない本文を、終わりまで送る。 */
  void stream(int status, InputStream body) throws IOException {
    start(status, 0);
    try (OutputStream out = http.getResponseBody()) {
      body.transferTo(out);
    }
  }

  /** キャッシュさせない JSON の応答を送る。 */
  void json(int status, Object value) throws IOException {
    response.set("Content-Type", JSON_TYPE);
    response.set("Cache-Control", "no-store");
    send(status, Json.write(value));
  }

  /** エラーの本文 {"error": {code, message}} を送る。 */
  void error(ErrorCode code, String message) throws IOException {
    json(code.status(), new Failure(ErrorBody.of(code, message)));
  }

  /** @param length 本文の長さ。0 なら長さを決めずに送り、-1 なら本文なし */
  private void start(int status, long length) throws IOException {
    started = true;
    http.sendResponseHeaders(status, length);
  }

  @Override
  public void close() {
    http.close();
  }

  private record Failure(ErrorBody error) {}
}
